"""Complete-stream loss with and without an input-validity check and single-view fallback.

Conditions (raw poses are zeroed before canonicalization, as in the original experiment):
    clean          both streams intact
    left_missing   the left stream is zero on all 30 frames
    right_missing  the right stream is zero on all 30 frames
    switch_l_to_r  left zero on frames 0-14, right zero on frames 15-29
    switch_r_to_l  right zero on frames 0-14, left zero on frames 15-29

Methods:
    average        mean of the two canonical streams (what the original comparison used)
    fusion         the dual-view model applied to whatever it is given (no validity check)
    intact_view    per frame, the canonical pose of the stream that is valid (no learning)
    fallback       validity check: a frame of a stream is invalid when its body frame is
                   degenerate or non-finite, which is decided from the input alone. Windows
                   in which both streams are valid on every frame go to the fusion model.
                   Any other window is rebuilt frame by frame from the valid stream and
                   passed to the matched single-view refiner of the same seed (the left
                   refiner when the left stream supplies the first frame, otherwise the
                   right one). No model is retrained.

For each seed the dual, left_only and right_only checkpoints of run_fusion_variants are used;
each of these runs must have finished (metrics.json with status "complete", no smoke steps).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dual2pose.eval.main_baseline_data import load_cache, write_json
from dual2pose.experiments.revision.common import (
    CANONICAL_KWARGS, canonicalize_arrays, per_sample_metrics, read_groups, require_finished_run, summarize, METRICS)
from dual2pose.models.crossview_fusion import CrossViewCanonicalFusion
from dual2pose.trainer.canonicalize import canonicalize_pose_torch

CONDITIONS = ("clean", "left_missing", "right_missing", "switch_l_to_r", "switch_r_to_l")


def load_model(path: Path, device):
    saved = torch.load(path, map_location=device, weights_only=False)
    config = saved["config"]
    model = CrossViewCanonicalFusion(num_heads=4, gate_mode=config["gate_mode"],
                                     disable_output_residual=config["disable_output_residual"]).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval()


def corrupt(left, right, condition):
    left, right = left.clone(), right.clone()
    if condition == "left_missing":
        left.zero_()
    elif condition == "right_missing":
        right.zero_()
    elif condition == "switch_l_to_r":
        left[:, :15] = 0
        right[:, 15:] = 0
    elif condition == "switch_r_to_l":
        right[:, :15] = 0
        left[:, 15:] = 0
    return left, right


def canonical_with_validity(pose, dataset):
    canon, transform = canonicalize_pose_torch(pose, **CANONICAL_KWARGS[dataset], mode="per_frame")
    valid = ~transform["degenerate"].reshape(pose.shape[0], pose.shape[1]) & torch.isfinite(pose).all(dim=(-1, -2))
    return canon, valid


@torch.no_grad()
def evaluate(models, raw, target, dataset, condition, batch_size=256):
    dual, left_refiner, right_refiner = models
    parts = {m: {name: [] for name in METRICS} for m in ("average", "fusion", "intact_view", "fallback")}
    routed = 0
    for start in range(0, len(target), batch_size):
        stop = start + batch_size
        raw_left, raw_right = corrupt(raw[0][start:stop], raw[1][start:stop], condition)
        left, valid_left = canonical_with_validity(raw_left, dataset)
        right, valid_right = canonical_with_validity(raw_right, dataset)
        fused = dual(left, right)[0]
        composite = torch.where(valid_left[..., None, None], left, right)
        window_ok = (valid_left & valid_right).all(dim=1)
        first_from_left = valid_left[:, 0]
        refined = torch.where(first_from_left[:, None, None, None],
                              left_refiner(composite, composite)[0], right_refiner(composite, composite)[0])
        outputs = {"average": 0.5 * (left + right), "fusion": fused, "intact_view": composite,
                   "fallback": torch.where(window_ok[:, None, None, None], fused, refined)}
        routed += int((~window_ok).sum())
        for method, prediction in outputs.items():
            values = per_sample_metrics(prediction, target[start:stop])
            for name in METRICS:
                parts[method][name].append(values[name])
    return {m: {name: np.concatenate(v) for name, v in d.items()} for m, d in parts.items()}, routed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["unity", "ski"], required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True, help="run_fusion_variants output with dual/left_only/right_only")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    # Refuse partial or smoke runs: best.pt is rewritten during training.
    for seed in args.seeds:
        for variant in ("dual", "left_only", "right_only"):
            require_finished_run(args.runs / variant / f"seed{seed}", dataset=args.dataset, variant=variant, seed=seed)
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.cache_root / args.dataset / "test"
    raw, manifest = load_cache(cache, args.device)
    groups = read_groups(cache, args.dataset)
    target = canonicalize_arrays((raw[2],), args.dataset)[0]
    checkpoint = "best.pt" if args.dataset == "unity" else "last.pt"
    results = {}
    for seed in args.seeds:
        models = tuple(load_model(args.runs / v / f"seed{seed}" / checkpoint, args.device)
                       for v in ("dual", "left_only", "right_only"))
        for condition in CONDITIONS:
            values, routed = evaluate(models, raw, target, args.dataset, condition)
            for method, per_sample in values.items():
                summary = summarize(per_sample, groups)
                summary["windows_routed_to_fallback"] = routed
                results.setdefault(condition, {}).setdefault(method, {})[f"seed{seed}"] = summary
            print(f"seed{seed} {condition:14s} routed {routed:6d} | " + "  ".join(
                f"{m} {results[condition][m][f'seed{seed}']['mpjpe']:.2f}" for m in values), flush=True)
    table = {}
    for condition, methods in results.items():
        for method, by_seed in methods.items():
            mpjpe = np.asarray([s["mpjpe"] for s in by_seed.values()])
            table[f"{condition}/{method}"] = {"mpjpe_mean": float(mpjpe.mean()),
                                              "mpjpe_sd": float(mpjpe.std(ddof=1)) if len(mpjpe) > 1 else None}
    write_json(args.output / "metrics.json", dict(status="complete", dataset=args.dataset, checkpoint=checkpoint,
                                                  seeds=args.seeds, test_manifest=manifest,
                                                  summary=table, results=results))
    for key, value in table.items():
        sd = "" if value["mpjpe_sd"] is None else f" ± {value['mpjpe_sd']:.2f}"
        print(f"{key:32s} {value['mpjpe_mean']:8.2f}{sd}")


if __name__ == "__main__":
    main()
