"""Train and evaluate fusion-network variants for the revision controls.

Variants share one network, objective, optimizer, budget and selection rule; they
differ only in what the network is fed or in which output path is enabled:

    dual              both streams (the proposed model)
    left_only         both inputs are the left stream  (matched single-view refiner)
    right_only        both inputs are the right stream (matched single-view refiner)
    dual_fixed_gate   both streams, gate fixed at 0.5
    dual_no_residual  both streams, no output residual

A trained ``dual*`` model is additionally evaluated with duplicated inputs
(left, left) and (right, right): the duplicated-stream control.

Splits
    unity fold0                   the manuscript's 12/8/4 sequence split
    unity avatar:<female|male>    train and validate on one avatar; test on held-out
                                  actions of the other avatar (unseen body and action),
                                  plus two partial-generalization test sets
    ski                           the dataset's split (skiers 0-4 train, skier 5 test);
                                  --ski-val-subject holds one training skier out

Protocol: AdamW (lr 1e-3, weight decay 0.01), cosine annealing over optimizer
steps, 100 epochs. Unity: batch 4096, checkpoint with minimum validation
common-13 MPJPE. Ski: batch 4, final checkpoint (plus the validation-selected
checkpoint when a validation skier is held out). Float32, TF32 disabled.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from dual2pose.eval.main_baseline_data import ROOT, batch_slices, sha256, write_json
from dual2pose.eval.pose_metrics import EVALUATION_PROTOCOL, common13_point_errors
from dual2pose.experiments.revision.common import (
    evaluate_function, finished_run, load_split, select, summarize, unity_action)
from dual2pose.experiments.run_gate_ablation import fusion_objective
from dual2pose.experiments.run_main_baselines import _save_checkpoint
from dual2pose.models.crossview_fusion import CrossViewCanonicalFusion

VARIANTS = {
    "dual": dict(input_mode="dual", gate_mode="dynamic", disable_output_residual=False),
    "left_only": dict(input_mode="left", gate_mode="dynamic", disable_output_residual=False),
    "right_only": dict(input_mode="right", gate_mode="dynamic", disable_output_residual=False),
    "dual_fixed_gate": dict(input_mode="dual", gate_mode="mean", disable_output_residual=False),
    "dual_no_residual": dict(input_mode="dual", gate_mode="dynamic", disable_output_residual=True),
}
BATCH_SIZE = {"unity": 4096, "ski": 4}


def feed(mode, left, right):
    if mode == "dual":
        return left, right
    return (left, left) if mode == "left" else (right, right)


def avatar_action_roles(groups):
    """Deterministic action roles shared by both avatars: 6 train, 2 validation, 4 test."""
    actions = sorted({unity_action(g) for g in groups})
    if len(actions) != 12:
        raise ValueError(f"Expected 12 Unity actions, found {len(actions)}")
    roles = {a: ("test" if i % 3 == 0 else "val" if i % 6 == 1 else "train") for i, a in enumerate(actions)}
    return roles


def load_data(args):
    """Return train, val (or None), {name: test arrays}, {name: groups} and a provenance record."""
    device = args.device
    if args.dataset == "ski":
        train, train_groups, train_manifest = load_split(args.cache_root, "ski", "train", device)
        test, test_groups, test_manifest = load_split(args.cache_root, "ski", "test", device)
        val = None
        record = {"split": "dataset split: skiers 0-4 train, skier 5 test",
                  "train_manifest": train_manifest, "test_manifest": test_manifest}
        if args.ski_val_subject is not None:
            held = [g.startswith(f"subj{args.ski_val_subject}/") for g in train_groups]
            if not any(held):
                raise ValueError("Validation skier has no training entries")
            val, _ = select(train, train_groups, held)
            train, train_groups = select(train, train_groups, [not h for h in held])
            record["validation_subject"] = args.ski_val_subject
        record["train_groups"] = sorted(set(train_groups))
        return train, val, {"test": test}, {"test": test_groups}, record

    parts = [load_split(args.cache_root, "unity", s, device) for s in ("train", "val", "test")]
    if args.split == "fold0":
        (train, _, m0), (val, _, m1), (test, test_groups, m2) = parts
        record = {"split": "fold0", "manifests": [m0, m1, m2]}
        return train, val, {"test": test}, {"test": test_groups}, record

    seen = args.split.split(":", 1)[1]
    if seen not in ("female", "male"):
        raise ValueError("--split avatar:<female|male>")
    unseen = "male" if seen == "female" else "female"
    arrays = tuple(torch.cat([p[0][i] for p in parts]) for i in range(3))
    groups = [g for p in parts for g in p[1]]
    del parts
    roles = avatar_action_roles(groups)
    person = [g.split("/", 1)[0] for g in groups]
    role = [roles[unity_action(g)] for g in groups]

    def subset(who, which):
        return select(arrays, groups, [p == who and r == which for p, r in zip(person, role)])

    train, train_groups = subset(seen, "train")
    val, val_groups = subset(seen, "val")
    tests, test_groups = {}, {}
    for name, (who, which) in {"unseen_body_unseen_action": (unseen, "test"),
                               "unseen_body_seen_action": (unseen, "train"),
                               "seen_body_unseen_action": (seen, "test")}.items():
        tests[name], test_groups[name] = subset(who, which)
    record = {"split": args.split, "action_roles": roles, "train_avatar": seen, "test_avatar": unseen,
              "train_groups": sorted(set(train_groups)), "val_groups": sorted(set(val_groups)),
              "manifests": "all three fold0 caches re-partitioned by avatar and action"}
    return train, val, tests, test_groups, record


@torch.no_grad()
def validation_mpjpe(model, mode, arrays, batch_size):
    model.eval()
    total, count = 0.0, 0
    for start, stop in batch_slices(len(arrays[0]), batch_size):
        left, right = feed(mode, arrays[0][start:stop], arrays[1][start:stop])
        errors = common13_point_errors(model(left, right)[0], arrays[2][start:stop])
        total += errors.double().sum().item()
        count += errors.numel()
    return total / count


@torch.no_grad()
def test_model(model, variant, tests, test_groups):
    """Evaluate on every test set with the training feed and, for dual models, duplicated feeds."""
    model.eval()
    mode = VARIANTS[variant]["input_mode"]
    feeds = {"matched": mode}
    if mode == "dual":
        feeds.update(duplicated_left="left", duplicated_right="right")
    summary, samples = {}, {}
    for test_name, arrays in tests.items():
        for feed_name, feed_mode in feeds.items():
            values = evaluate_function(lambda l, r, m=feed_mode: model(*feed(m, l, r))[0], arrays)
            summary.setdefault(test_name, {})[feed_name] = summarize(values, test_groups[test_name])
            samples[f"{test_name}__{feed_name}__mpjpe"] = values["mpjpe"].astype(np.float32)
    return summary, samples


def run(args, variant, seed, data):
    train, val, tests, test_groups, record = data
    output = args.output / variant / f"seed{seed}"
    spec = VARIANTS[variant]
    mode = spec["input_mode"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = CrossViewCanonicalFusion(num_heads=4, gate_mode=spec["gate_mode"],
                                     disable_output_residual=spec["disable_output_residual"]).to(args.device)
    batch = BATCH_SIZE[args.dataset]
    steps_per_epoch = len(train[0]) // batch
    epochs = 1 if args.smoke_steps else args.epochs
    total_steps = (min(args.smoke_steps, steps_per_epoch) if args.smoke_steps else steps_per_epoch) * epochs
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
    select_by_validation = val is not None
    config = dict(
        dataset=args.dataset, variant=variant, seed=seed, epochs=epochs, batch_size=batch,
        input_mode=mode, gate_mode=spec["gate_mode"], disable_output_residual=spec["disable_output_residual"],
        optimizer="AdamW lr=1e-3 weight_decay=0.01; cosine annealing over optimizer steps",
        selection=("minimum validation common13 MPJPE" if select_by_validation else "final epoch"),
        train_samples=len(train[0]), train_drop_last=True, evaluation_batch_size=256,
        canonical_mode="per_frame", evaluation_protocol=dict(EVALUATION_PROTOCOL),
        dtype="float32; TF32 disabled", smoke_steps=args.smoke_steps, data=record,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()),
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in (
            Path(__file__).resolve(), ROOT / "dual2pose/models/crossview_fusion.py",
            ROOT / "dual2pose/models/sim3.py", ROOT / "dual2pose/trainer/canonicalize.py",
            ROOT / "dual2pose/experiments/revision/common.py")},
    )
    if finished_run(output, config):
        print(f"skip finished {output}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    (output / "history.jsonl").write_text("")  # a restarted run begins a new history
    started, best, best_epoch = time.monotonic(), float("inf"), -1
    for epoch in range(epochs):
        model.train()
        generator = torch.Generator().manual_seed(seed * 100003 + epoch)
        order = torch.randperm(len(train[0]), generator=generator).to(args.device)
        loss_sum, trained = 0.0, 0
        for step, (start, stop) in enumerate(batch_slices(len(order), batch, drop_last=True)):
            index = order[start:stop]
            left, right = feed(mode, train[0][index], train[1][index])
            optimizer.zero_grad(set_to_none=True)
            prediction, aux = model(left, right)
            loss = fusion_objective(prediction, aux["alpha"], left, right, train[2][index])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {variant}/seed{seed}/epoch{epoch}/step{step}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            trained += stop - start
            loss_sum += loss.item() * (stop - start)
            if args.smoke_steps and step + 1 >= args.smoke_steps:
                break
        entry = dict(epoch=epoch, loss=loss_sum / trained, elapsed_seconds=time.monotonic() - started)
        if select_by_validation:
            entry["validation_mpjpe_mm"] = 1000 * validation_mpjpe(model, mode, val, batch)
            if entry["validation_mpjpe_mm"] < best:
                best, best_epoch = entry["validation_mpjpe_mm"], epoch
                _save_checkpoint(output / "best.pt", model, optimizer, epoch, best, config)
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(json.dumps(dict(variant=variant, seed=seed, **entry)), flush=True)
    _save_checkpoint(output / "last.pt", model, optimizer, epochs - 1, best, config)

    results, samples = {}, {}
    final_summary, final_samples = test_model(model, variant, tests, test_groups)
    results["final_epoch"] = final_summary
    samples.update({f"final__{k}": v for k, v in final_samples.items()})
    if select_by_validation:
        saved = torch.load(output / "best.pt", map_location=args.device, weights_only=False)
        model.load_state_dict(saved["state_dict"], strict=True)
        best_summary, best_samples = test_model(model, variant, tests, test_groups)
        results["validation_selected"] = best_summary
        samples.update({f"selected__{k}": v for k, v in best_samples.items()})
    np.savez_compressed(output / "per_sample_mpjpe_m.npz", **samples)
    write_json(output / "test_groups.json", test_groups)
    write_json(output / "metrics.json", dict(
        status="smoke_not_admissible" if args.smoke_steps else "complete",
        variant=variant, seed=seed, reported=("validation_selected" if select_by_validation else "final_epoch"),
        selected_epoch=best_epoch if select_by_validation else epochs - 1,
        best_validation_mpjpe_mm=best if select_by_validation else None,
        results=results, configuration=config, elapsed_seconds=time.monotonic() - started))
    reported = results["validation_selected" if select_by_validation else "final_epoch"]
    first = next(iter(reported))
    print(json.dumps(dict(done=f"{variant}/seed{seed}", test_set=first,
                          **{k: round(v["mpjpe"], 3) for k, v in reported[first].items()})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["unity", "ski"], required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="fold0", help="unity only: fold0 or avatar:<female|male>")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["dual"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--ski-val-subject", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args)
    for variant in args.variants:
        for seed in args.seeds:
            run(args, variant, seed, data)


if __name__ == "__main__":
    main()
