"""Calibrated-DLT references and the DLT-residual MLP over seeds, with the revision metrics.

Inputs are the triangulations exported by dual2pose.eval.main_baseline_geometry for the
same cached frames (``<geometry>/<dataset>/<split>/dlt.npy`` and companions): DLT of the
estimated 2D joints with the supplied calibration. As in the original experiments, Ski
triangulations are first centred at their own hip midpoint, every prediction is expressed
in its own per-frame body frame, and the residual MLP (two 256-unit hidden layers) corrects
the canonical DLT pose from the pose, log-scaled reprojection residuals and validity flags.
Training: AdamW, lr 1e-3, weight decay 0.01, 100 epochs; Unity batch 4096 with the
minimum-validation checkpoint, Ski batch 4 with the final epoch.

Non-learned rows (dlt, filtered dlt) go to ``<output>/../trivial/<name>_dlt`` so that the
summary lists them with the other parameter-free methods.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from dual2pose.eval.main_baseline_data import batch_slices, load_cache, write_json
from dual2pose.eval.pose_metrics import EVALUATION_PROTOCOL, common13_point_errors
from dual2pose.experiments.revision.common import (
    METRICS, canonicalize_arrays, finished_run, per_sample_metrics, read_groups, summarize)
from dual2pose.experiments.run_main_baselines import _save_checkpoint
from dual2pose.models.dlt_residual_baseline import (
    DLTResidualMLP, dlt_residual_loss, ski_predicted_pelvis_relative)

BATCH_SIZE = {"unity": 4096, "ski": 4}


def load_split(cache_root, geometry_root, dataset, split, device):
    cache = Path(cache_root) / dataset / split
    geometry = Path(geometry_root) / dataset / split
    raw, _ = load_cache(cache, device)
    target = canonicalize_arrays((raw[2],), dataset)[0]
    data = {"target": target, "groups": read_groups(cache, dataset)}
    for name in ("dlt", "robust_dlt"):
        values = torch.from_numpy(np.load(geometry / f"{name}.npy")).to(device)
        if values.shape != raw[2].shape or not torch.isfinite(values).all():
            raise RuntimeError(f"{name} does not match the cache or is not finite: {geometry}")
        if dataset == "ski":
            values = ski_predicted_pelvis_relative(values)
        data[name] = canonicalize_arrays((values,), dataset)[0]
    data["reprojection"] = torch.from_numpy(np.load(geometry / "reprojection_error_px.npy")).float().to(device)
    data["valid"] = torch.from_numpy(np.load(geometry / "dlt_valid.npy")).bool().to(device)
    return data


@torch.no_grad()
def evaluate(predict, data, batch_size=256):
    parts = {name: [] for name in METRICS}
    for start in range(0, len(data["target"]), batch_size):
        chunk = slice(start, start + batch_size)
        values = per_sample_metrics(predict(chunk), data["target"][chunk])
        for name in METRICS:
            parts[name].append(values[name])
    return {name: np.concatenate(v) for name, v in parts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["unity", "ski"], required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset, device = args.dataset, args.device
    train = load_split(args.cache_root, args.geometry_root, dataset, "train", device)
    val = load_split(args.cache_root, args.geometry_root, dataset, "val", device) if dataset == "unity" else None
    test = load_split(args.cache_root, args.geometry_root, dataset, "test", device)

    trivial = args.output.parent / "trivial" / f"{args.output.name}"
    trivial.mkdir(parents=True, exist_ok=True)
    results, samples = {"test": {}}, {}
    for label, name in (("calibrated DLT", "dlt"), ("filtered calibrated DLT", "robust_dlt")):
        values = evaluate(lambda c, n=name: test[n][c], test)
        results["test"][label] = summarize(values, test["groups"])
        samples[f"test__{label}__mpjpe"] = values["mpjpe"].astype(np.float32)
        print(f"{label:26s} MPJPE {results['test'][label]['mpjpe']:.3f} mm", flush=True)
    np.savez_compressed(trivial / "per_sample_mpjpe_m.npz", **samples)
    write_json(trivial / "metrics.json", dict(status="complete", dataset=dataset, results=results,
                                              geometry_root=str(args.geometry_root)))

    batch = BATCH_SIZE[dataset]
    for seed in args.seeds:
        output = args.output / "dlt_mlp" / f"seed{seed}"
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = DLTResidualMLP(num_joints=train["target"].shape[2]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        config = dict(dataset=dataset, method="dlt_mlp", seed=seed, epochs=args.epochs, batch_size=batch,
                      optimizer="AdamW lr=1e-3 weight_decay=0.01; no scheduler",
                      selection="minimum validation common13 MPJPE" if val else "final epoch",
                      train_samples=len(train["target"]), canonical_mode="per_frame",
                      evaluation_protocol=dict(EVALUATION_PROTOCOL), geometry_root=str(args.geometry_root),
                      parameters=sum(p.numel() for p in model.parameters()))
        if finished_run(output, config):
            print(f"skip finished {output}", flush=True)
            continue
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "config.json", config)
        (output / "history.jsonl").write_text("")  # a restarted run begins a new history
        started, best, best_epoch = time.monotonic(), float("inf"), -1

        def predict(data, chunk):
            return model(data["dlt"][chunk], data["reprojection"][chunk], data["valid"][chunk])

        for epoch in range(args.epochs):
            model.train()
            generator = torch.Generator().manual_seed(seed * 100003 + epoch)
            order = torch.randperm(len(train["target"]), generator=generator).to(device)
            loss_sum, trained = 0.0, 0
            for start, stop in batch_slices(len(order), batch, drop_last=True):
                index = order[start:stop]
                optimizer.zero_grad(set_to_none=True)
                loss = dlt_residual_loss(predict(train, index), train["target"][index])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at seed {seed}, epoch {epoch}")
                loss.backward()
                optimizer.step()
                trained += stop - start
                loss_sum += loss.item() * (stop - start)
            entry = dict(epoch=epoch, loss=loss_sum / trained, elapsed_seconds=time.monotonic() - started)
            if val is not None:
                model.eval()
                with torch.no_grad():
                    total, count = 0.0, 0
                    for a, b in batch_slices(len(val["target"]), batch):
                        errors = common13_point_errors(predict(val, slice(a, b)), val["target"][a:b])
                        total += errors.double().sum().item()
                        count += errors.numel()
                entry["validation_mpjpe_mm"] = 1000 * total / count
                if entry["validation_mpjpe_mm"] < best:
                    best, best_epoch = entry["validation_mpjpe_mm"], epoch
                    _save_checkpoint(output / "best.pt", model, optimizer, epoch, best, config)
            with (output / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(entry, allow_nan=False) + "\n")
        _save_checkpoint(output / "last.pt", model, optimizer, args.epochs - 1, best, config)
        if val is not None:
            model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=False)["state_dict"])
        model.eval()
        values = evaluate(lambda c: predict(test, c), test)
        reported = "validation_selected" if val is not None else "final_epoch"
        np.savez_compressed(output / "per_sample_mpjpe_m.npz", **{
            ("selected" if val is not None else "final") + "__test__matched__mpjpe": values["mpjpe"].astype(np.float32)})
        write_json(output / "metrics.json", dict(
            status="complete", variant="dlt_mlp", seed=seed, reported=reported,
            selected_epoch=best_epoch if val is not None else args.epochs - 1,
            results={reported: {"test": {"matched": summarize(values, test["groups"])}}},
            configuration=config, elapsed_seconds=time.monotonic() - started))
        print(json.dumps(dict(done=f"dlt_mlp/seed{seed}", mpjpe=round(float(1000 * values["mpjpe"].mean()), 3))), flush=True)


if __name__ == "__main__":
    main()
