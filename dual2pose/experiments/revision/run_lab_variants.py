"""Leave-one-participant-out training on the five-participant laboratory recording (R1-3, R2-M6).

Folds: the held-out participant is the test set (both motions, non-overlapping 30-frame
windows); the next participant in the order P01..P05 (cyclic) is the validation set used to
select the checkpoint; the remaining three participants provide the training windows (stride 5).
No frame of the test participant enters training or model selection.

Variants share one network and training recipe and differ only in their inputs:

    dual         both Pocket streams (the proposed model)
    left_only    both inputs are the left stream   (matched single-view refiner)
    right_only   both inputs are the right stream  (matched single-view refiner)

A trained ``dual`` model is also scored with duplicated inputs (left, left) and (right, right).
Initialization: ``random`` (learning rate 1e-3) or ``unity``: the revision Unity fold-0 model
of the same variant and seed (learning rate 1e-4).  Recipe otherwise as in the benchmark
controls: AdamW (weight decay 0.01), cosine annealing over optimizer steps, 100 epochs,
batch 16, minimum validation common-13 MPJPE selects the checkpoint.  The supervised L1 term
uses reliable reference joints only; the other terms are those of the benchmark objective.

With ``--neck shoulder_midpoint`` the reference neck follows the convention of the earlier
recording (chen_4), and every selected model is also scored on that recording (17-window full
recording and 7-window held-out cohort).  ``--trivial`` fits per-joint offset and affine
corrections on the training windows of each fold instead of training networks.

    source pegasus/runtime/env.sh
    "$DUAL2POSE_PYTHON" -m dual2pose.experiments.revision.run_lab_variants \
        --output "$DUAL2POSE_RUNTIME/runs/revision_20261201/lab1204/loso" --neck mhr --init random \
        --variants dual left_only right_only --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dual2pose.eval.main_baseline_data import ROOT, batch_slices, write_json
from dual2pose.eval.pose_metrics import EVALUATION_PROTOCOL
from dual2pose.experiments.revision import lab_common as lc
from dual2pose.experiments.revision.common import finished_run
from dual2pose.experiments.revision.trivial_baselines import apply_affine
from dual2pose.models.crossview_fusion import CrossViewCanonicalFusion
from dual2pose.pocket3 import lab_multisubject as lm
from dual2pose.trainer.canonicalize import canonicalize_pose_torch

RUNTIME = Path(os.environ.get("DUAL2POSE_RUNTIME", "/nonexistent"))
UNITY_RUNS = RUNTIME / "runs" / "revision_20261201" / "unity_fold0"
FEEDS = {"dual": "dual", "left_only": "left", "right_only": "right"}
LR = {"random": 1e-3, "unity": 1e-4}
SOURCES = ("dual2pose/experiments/revision/run_lab_variants.py", "dual2pose/experiments/revision/lab_common.py",
           "dual2pose/pocket3/lab_multisubject.py", "dual2pose/models/crossview_fusion.py",
           "dual2pose/models/sim3.py", "dual2pose/trainer/canonicalize.py")


def fold_roles(test: str) -> dict:
    order = list(lm.SUBJECTS)
    val = order[(order.index(test) + 1) % len(order)]
    return {"test": test, "val": val, "train": [s for s in order if s not in (test, val)]}


def canonical_inputs(left, right, target, reliable):
    """Per-frame body coordinates (Unity 15-joint layout) as float32 tensors, and the reliability mask."""
    kw = dict(lc.LAYOUTS["unity15"], mode="per_frame")
    clean = np.where(reliable[..., None], target, 0.0).astype(np.float32)
    out = [canonicalize_pose_torch(torch.as_tensor(x, dtype=torch.float32), **kw)[0]
           for x in (left, right, clean)]
    return (*out, torch.as_tensor(reliable, dtype=torch.bool))


def gather(trials, subjects, stride):
    parts = [t.gather(t.windows(30, stride)) + (t.name,) for t in trials.values() if t.subject in subjects]
    arrays = [np.concatenate([p[i] for p in parts]) for i in range(5)]
    names = sum(([p[5]] * len(p[0]) for p in parts), [])
    return arrays, names


def feed(mode, left, right):
    return {"dual": (left, right), "left": (left, left), "right": (right, right)}[mode]


def masked_objective(prediction, alpha, left, right, target, mask):
    """The benchmark objective with the supervised L1 term restricted to reliable reference joints."""
    delta = left - right
    view = .5 * (F.l1_loss(prediction + (1 - alpha) * delta, left) + F.l1_loss(prediction - alpha * delta, right))
    balance = (alpha.mean() - .5).abs()
    entropy = -(alpha * torch.log(alpha.clamp(min=1e-6)) +
                (1 - alpha) * torch.log((1 - alpha).clamp(min=1e-6))).mean()
    acceleration = prediction[:, 2:] - 2 * prediction[:, 1:-1] + prediction[:, :-2]
    supervised = (prediction - target).abs()[mask].mean()
    return (supervised + .05 * view + .02 * balance - .005 * entropy +
            .01 * torch.linalg.vector_norm(acceleration, dim=-1).mean())


@torch.no_grad()
def masked_mpjpe(model, mode, arrays, device, batch=64):
    left, right, target, mask = arrays
    total, count = 0.0, 0
    for s in range(0, len(left), batch):
        a, b = feed(mode, left[s:s + batch].to(device), right[s:s + batch].to(device))
        err = torch.linalg.vector_norm(model(a, b)[0] - target[s:s + batch].to(device), dim=-1)[..., 2:15]
        m = mask[s:s + batch].to(device)[..., 2:15]
        total += err[m].double().sum().item()
        count += int(m.sum())
    return 1000 * total / count


def score_sets(fusion, sets, feeds, device):
    """Per-window sums on every evaluation set for each feed."""
    out = {}
    for set_name, data in sets.items():
        gt, rel = lc.reference(data["target"], data["reliable"])
        fil = data["filled"][..., 2:15] if data.get("filled") is not None else None
        for feed_name, mode in feeds.items():
            p = lc.predict(fusion, data["left"], data["right"], mode, device)
            out[f"{set_name}|{feed_name}"] = lc.window_sums(p["model"], gt, rel, fil)
            out[f"{set_name}|{feed_name}"]["alpha_mean"] = p["alpha"].mean(axis=(1, 2, 3))
    return out


def evaluation_sets(trials, test_subject, neck):
    sets = {}
    for t in trials.values():
        if t.subject == test_subject:
            left, right, target, rel, filled = t.gather(t.windows(30, 30))
            sets[t.name] = dict(left=left, right=right, target=target, reliable=rel, filled=filled)
    if neck == "shoulder_midpoint":
        for name, c in lc.chen4_cohorts().items():
            sets[name] = dict(left=c["left"], right=c["right"], target=c["target"], reliable=c["reliable"], filled=None)
    return sets


def summarize_scores(scores):
    return {k: {m: v for m, v in lc.pooled(s).items()} | {"windows": int(len(s["accel_n"]))} for k, s in scores.items()}


def run(args, variant, seed, fold, trials, sets):
    roles = fold_roles(fold)
    output = args.output / f"neck_{args.neck}" / args.init / variant / f"fold_{fold}" / f"seed{seed}"
    mode = FEEDS[variant]
    init_path = UNITY_RUNS / variant / f"seed{seed}" / "best.pt" if args.init == "unity" else None
    config = dict(dataset="lab", variant=variant, seed=seed, fold=roles, neck=args.neck, init=args.init,
                  init_checkpoint=str(init_path) if init_path else None,
                  init_checkpoint_sha256=lc.sha256(init_path) if init_path else None,
                  epochs=1 if args.smoke_steps else args.epochs, batch_size=args.batch, lr=LR[args.init],
                  optimizer="AdamW weight_decay=0.01; cosine annealing over optimizer steps",
                  objective="benchmark objective; supervised L1 on reliable reference joints only",
                  selection="minimum validation common13 MPJPE (validation participant)",
                  input_mode=mode, gate_mode="dynamic", disable_output_residual=False, canonical_mode="per_frame",
                  windows={"train_stride": 5, "eval_stride": 30, "length": 30, "fps": 60000 / 1001 / 2, "pairing": "v5"},
                  evaluation_protocol=dict(EVALUATION_PROTOCOL), smoke_steps=args.smoke_steps,
                  dtype="float32; TF32 disabled",
                  source_sha256={p: lc.sha256(ROOT / p) for p in SOURCES},
                  data_sha256={t.name: t.sources for t in trials.values()})
    if finished_run(output, config):
        print(f"skip finished {output}", flush=True)
        return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    train_np, train_names = gather(trials, roles["train"], 5)
    val_np, _ = gather(trials, [roles["val"]], 30)
    train = canonical_inputs(*train_np[:4]); val = canonical_inputs(*val_np[:4])
    train = tuple(x.to(device) for x in train)
    net = CrossViewCanonicalFusion(num_heads=4, gate_mode="dynamic", disable_output_residual=False)
    if init_path is not None:
        payload = torch.load(init_path, map_location="cpu", weights_only=False)
        if payload["config"]["variant"] != variant or payload["config"]["dataset"] != "unity":
            raise ValueError(f"{init_path} is not a Unity {variant} run")
        net.load_state_dict(payload["state_dict"], strict=True)
    net = net.to(device)
    steps_per_epoch = len(train[0]) // args.batch
    epochs = config["epochs"]
    total = (min(args.smoke_steps, steps_per_epoch) if args.smoke_steps else steps_per_epoch) * epochs
    opt = torch.optim.AdamW(net.parameters(), lr=LR[args.init], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total, 1))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    (output / "history.jsonl").write_text("")
    started, best, best_epoch, best_state = time.monotonic(), masked_mpjpe(net, mode, val, device), -1, None
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    initial_val = best
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(seed * 100003 + epoch)).to(device)
        loss_sum, seen = 0.0, 0
        for step, (s, e) in enumerate(batch_slices(len(order), args.batch, drop_last=True)):
            idx = order[s:e]
            a, b = feed(mode, train[0][idx], train[1][idx])
            opt.zero_grad(set_to_none=True)
            pred, aux = net(a, b)
            loss = masked_objective(pred, aux["alpha"], a, b, train[2][idx], train[3][idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss {output} epoch {epoch} step {step}")
            loss.backward(); opt.step(); sched.step()
            loss_sum += loss.item() * (e - s); seen += e - s
            if args.smoke_steps and step + 1 >= args.smoke_steps:
                break
        val_mm = masked_mpjpe(net, mode, val, device)
        if val_mm < best:
            best, best_epoch = val_mm, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        with (output / "history.jsonl").open("a") as h:
            h.write(json.dumps(dict(epoch=epoch, loss=loss_sum / seen, validation_mpjpe_mm=val_mm,
                                    elapsed_seconds=time.monotonic() - started)) + "\n")
    net.load_state_dict(best_state)
    torch.save({"canonical_mode": "per_frame", "evaluation_protocol": dict(EVALUATION_PROTOCOL),
                "state_dict": net.state_dict(), "epoch": best_epoch, "best_validation_mpjpe": best,
                "config": config}, output / "best.pt")
    fusion = lc.Fusion(net, "unity15", str(output / "best.pt"), {})
    feeds = {"matched": mode}
    if variant == "dual":
        feeds.update(duplicated_left="left", duplicated_right="right")
    scores = score_sets(fusion, sets, feeds, device)
    np.savez_compressed(output / "scores.npz", **{f"{k}|{m}": v for k, s in scores.items() for m, v in s.items()})
    write_json(output / "metrics.json", dict(
        status="smoke_not_admissible" if args.smoke_steps else "complete", variant=variant, seed=seed,
        fold=roles, selected_epoch=best_epoch, best_validation_mpjpe_mm=best,
        initial_validation_mpjpe_mm=initial_val, train_windows=len(train_names),
        validation_windows=int(len(val[0])), results=summarize_scores(scores), configuration=config,
        elapsed_seconds=time.monotonic() - started))
    print(json.dumps(dict(done=str(output.relative_to(args.output)), best_epoch=best_epoch, val=round(best, 2),
                          seconds=round(time.monotonic() - started, 1))), flush=True)


def masked_fit(source, target, mask, rtol=1e-10):
    """Per-joint offset and minimum-norm affine map over reliable joints (cf. trivial_baselines.fit_corrections)."""
    J = source.shape[-2]
    x = source.double().reshape(-1, J, 3); y = target.double().reshape(-1, J, 3)
    w = mask.reshape(-1, J).double()[..., None]
    xh = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
    xtx = torch.einsum("nja,njb->jab", xh * w, xh)
    xty = torch.einsum("nja,njb->jab", xh * w, y)
    offset = (((y - x) * w).sum(0) / w.sum(0).clamp_min(1)).float()
    affine = (torch.linalg.pinv(xtx, rtol=rtol, hermitian=True) @ xty).float()
    return offset, affine


def run_trivial(args, fold, trials, sets):
    roles = fold_roles(fold)
    output = args.output / f"neck_{args.neck}" / "trivial" / f"fold_{fold}"
    train_np, _ = gather(trials, roles["train"], 5)
    left, right, target, mask = canonical_inputs(*train_np[:4])
    combine = {"left": lambda l, r: l, "right": lambda l, r: r, "average": lambda l, r: 0.5 * (l + r)}
    fits = {name: masked_fit(f(left, right), target, mask) for name, f in combine.items()}
    out = {}
    for set_name, data in sets.items():
        gt, rel = lc.reference(data["target"], data["reliable"])
        fil = data["filled"][..., 2:15] if data.get("filled") is not None else None
        lcan, rcan, _, _ = canonical_inputs(data["left"], data["right"], data["target"], data["reliable"])
        for name, f in combine.items():
            offset, affine = fits[name]
            base = f(lcan, rcan)
            for kind, pred in (("none", base), ("offset", base + offset), ("affine", apply_affine(base, affine))):
                out[f"{set_name}|{name}+{kind}"] = lc.window_sums(pred[..., 2:15, :].numpy(), gt, rel, fil)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "scores.npz", **{f"{k}|{m}": v for k, s in out.items() for m, v in s.items()})
    write_json(output / "metrics.json", dict(status="complete", fold=roles, neck=args.neck,
                                             fit="training windows of the fold; reliable reference joints only",
                                             results=summarize_scores(out)))
    print(f"trivial {fold} done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=lm.DEFAULT_ROOT)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--neck", choices=lm.NECK_CONVENTIONS, default="mhr")
    ap.add_argument("--init", choices=list(LR), default="random")
    ap.add_argument("--variants", nargs="+", choices=list(FEEDS), default=["dual"])
    ap.add_argument("--folds", nargs="+", choices=lm.SUBJECTS, default=list(lm.SUBJECTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--trivial", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    trials = lm.load_all(args.root, neck=args.neck)
    for fold in args.folds:
        sets = evaluation_sets(trials, fold, args.neck)
        if args.trivial:
            run_trivial(args, fold, trials, sets)
            continue
        for variant in args.variants:
            for seed in args.seeds:
                run(args, variant, seed, fold, trials, sets)


if __name__ == "__main__":
    main()
