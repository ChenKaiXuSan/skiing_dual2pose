"""Repeat the learned pose-only baselines over seeds with the revision metrics and splits.

Methods (dual2pose.models.main_baselines): ``tcn`` (temporal convolution fusion) and
``smoothnet`` (SmoothNet on the canonical average). The training recipe is the one used for these baselines in
the original experiments (dual2pose.experiments.run_main_baselines): AdamW, lr 1e-3,
weight decay 0.01, no scheduler, 100 epochs; L1 position loss plus 0.01 x predicted
acceleration norm (SmoothNet: plus 0.1 x L1 acceleration error, gradients accumulated
over microbatches of 2048 on Unity). Unity selects the minimum-validation checkpoint;
Ski uses the final epoch. Only the data access, seeds, splits and reported metrics
come from the revision framework.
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
from dual2pose.experiments.revision.common import evaluate_function, finished_run, summarize
from dual2pose.experiments.revision.run_fusion_variants import BATCH_SIZE, feed, load_data
from dual2pose.experiments.run_main_baselines import _save_checkpoint
from dual2pose.models.main_baselines import build_baseline

METHODS = ("tcn", "smoothnet")
INPUT_MODES = {"dual": "dual", "left_only": "left", "right_only": "right"}


def loss_function(method, prediction, target):
    loss = torch.nn.functional.l1_loss(prediction, target)
    accel = prediction[:, 2:] - 2 * prediction[:, 1:-1] + prediction[:, :-2]
    if method == "smoothnet":
        target_accel = target[:, 2:] - 2 * target[:, 1:-1] + target[:, :-2]
        return loss + 0.1 * torch.nn.functional.l1_loss(accel, target_accel)
    return loss + 0.01 * torch.linalg.vector_norm(accel, dim=-1).mean()


@torch.no_grad()
def validation_mpjpe(model, mode, arrays, batch_size):
    model.eval()
    total, count = 0.0, 0
    for start, stop in batch_slices(len(arrays[0]), batch_size):
        left, right = feed(mode, arrays[0][start:stop], arrays[1][start:stop])
        errors = common13_point_errors(model(left, right), arrays[2][start:stop])
        total += errors.double().sum().item()
        count += errors.numel()
    return total / count


@torch.no_grad()
def test_model(model, mode, tests, test_groups):
    model.eval()
    summary, samples = {}, {}
    for name, arrays in tests.items():
        values = evaluate_function(lambda l, r: model(*feed(mode, l, r)), arrays)
        summary[name] = {"matched": summarize(values, test_groups[name])}
        samples[f"{name}__matched__mpjpe"] = values["mpjpe"].astype(np.float32)
    return summary, samples


def run(args, method, input_name, seed, data):
    train, val, tests, test_groups, record = data
    mode = INPUT_MODES[input_name]
    label = method if input_name == "dual" else f"{method}_{input_name}"
    output = args.output / label / f"seed{seed}"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_baseline(method, num_joints=train[0].shape[2], time_window=30).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    batch = BATCH_SIZE[args.dataset]
    micro = 2048 if (method == "smoothnet" and args.dataset == "unity") else batch
    select_by_validation = val is not None
    config = dict(
        dataset=args.dataset, method=method, input_mode=mode, seed=seed, epochs=args.epochs,
        batch_size=batch, microbatch_size=micro, optimizer="AdamW lr=1e-3 weight_decay=0.01; no scheduler",
        selection=("minimum validation common13 MPJPE" if select_by_validation else "final epoch"),
        train_samples=len(train[0]), canonical_mode="per_frame", evaluation_protocol=dict(EVALUATION_PROTOCOL),
        dtype="float32; TF32 disabled", data=record, parameters=sum(p.numel() for p in model.parameters()),
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in (
            Path(__file__).resolve(), ROOT / "dual2pose/models/main_baselines.py",
            ROOT / "dual2pose/experiments/revision/common.py")},
    )
    if finished_run(output, config):
        print(f"skip finished {output}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    (output / "history.jsonl").write_text("")  # a restarted run begins a new history
    started, best, best_epoch = time.monotonic(), float("inf"), -1
    for epoch in range(args.epochs):
        model.train()
        generator = torch.Generator().manual_seed(seed * 100003 + epoch)
        order = torch.randperm(len(train[0]), generator=generator).to(args.device)
        loss_sum, trained = 0.0, 0
        for start, stop in batch_slices(len(order), batch, drop_last=True):
            index = order[start:stop]
            left, right = feed(mode, train[0][index], train[1][index])
            target = train[2][index]
            optimizer.zero_grad(set_to_none=True)
            for a, b in batch_slices(len(left), micro):
                loss = loss_function(method, model(left[a:b], right[a:b]), target[a:b])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {label}/seed{seed}/epoch{epoch}")
                (loss * ((b - a) / len(left))).backward()
                loss_sum += loss.item() * (b - a)
            optimizer.step()
            trained += len(left)
        entry = dict(epoch=epoch, loss=loss_sum / trained, elapsed_seconds=time.monotonic() - started)
        if select_by_validation:
            entry["validation_mpjpe_mm"] = 1000 * validation_mpjpe(model, mode, val, batch)
            if entry["validation_mpjpe_mm"] < best:
                best, best_epoch = entry["validation_mpjpe_mm"], epoch
                _save_checkpoint(output / "best.pt", model, optimizer, epoch, best, config)
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(json.dumps(dict(method=label, seed=seed, **entry)), flush=True)
    _save_checkpoint(output / "last.pt", model, optimizer, args.epochs - 1, best, config)

    results, samples = {}, {}
    results["final_epoch"], final_samples = test_model(model, mode, tests, test_groups)
    samples.update({f"final__{k}": v for k, v in final_samples.items()})
    if select_by_validation:
        saved = torch.load(output / "best.pt", map_location=args.device, weights_only=False)
        model.load_state_dict(saved["state_dict"], strict=True)
        results["validation_selected"], best_samples = test_model(model, mode, tests, test_groups)
        samples.update({f"selected__{k}": v for k, v in best_samples.items()})
    np.savez_compressed(output / "per_sample_mpjpe_m.npz", **samples)
    write_json(output / "test_groups.json", test_groups)
    reported_key = "validation_selected" if select_by_validation else "final_epoch"
    write_json(output / "metrics.json", dict(
        status="complete", variant=label, seed=seed, reported=reported_key,
        selected_epoch=best_epoch if select_by_validation else args.epochs - 1,
        best_validation_mpjpe_mm=best if select_by_validation else None,
        results=results, configuration=config, elapsed_seconds=time.monotonic() - started))
    first = next(iter(results[reported_key]))
    print(json.dumps(dict(done=f"{label}/seed{seed}", test_set=first,
                          mpjpe=round(results[reported_key][first]["matched"]["mpjpe"], 3))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["unity", "ski"], required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="fold0")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--inputs", nargs="+", choices=list(INPUT_MODES), default=["dual"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--ski-val-subject", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args)
    for method in args.methods:
        for input_name in args.inputs:
            for seed in args.seeds:
                run(args, method, input_name, seed, data)


if __name__ == "__main__":
    main()
