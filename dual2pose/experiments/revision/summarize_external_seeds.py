"""Mean and sample standard deviation over seeds for the published-method adaptations.

Expected layout below ``--root`` (written by the revision external-seed jobs):

    <dataset>/deciwatch/seed_<k>/            config.json (seed), metrics.json ["deciwatch"]
    ski/stride/seed_<k>/                     report.json (seed), metrics.json ["stride_adapted"]
    unity/stride/seed_<k>/merged/            report.json (model.seed), metrics.json ["stride_adapted"]
    <dataset>/metapose/seed_<k>/train/       config.json (seed)
    <dataset>/metapose/seed_<k>/evaluation/  metrics.json ["metapose"], scored with gauge "own"

Every method must have exactly the requested seeds, each with complete test coverage,
before anything is written. Writes ``summary.json`` and ``summary.md`` in ``--root``.
Values are reported in mm (acceleration in mm per sampled frame squared); the standard
deviation uses n - 1, as for the other benchmark models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dual2pose.split_counts import EXPECTED

METRICS = ("mpjpe", "pa_mpjpe", "acceleration_error")
DATASETS = ("unity", "ski")
METHODS = ("stride", "deciwatch", "metapose")


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def run_files(root: Path, dataset: str, method: str, seed: int):
    """Return (metrics file, key in it, seed recorded by the run) for one run."""
    run = root / dataset / method / f"seed_{seed}"
    if method == "deciwatch":
        return run / "metrics.json", "deciwatch", _read(run / "config.json")["seed"]
    if method == "stride":
        if dataset == "unity":
            merged = run / "merged"
            return merged / "metrics.json", "stride_adapted", _read(merged / "report.json")["model"]["seed"]
        return run / "metrics.json", "stride_adapted", _read(run / "report.json")["seed"]
    if method == "metapose":
        return run / "evaluation" / "metrics.json", "metapose", _read(run / "train" / "config.json")["seed"]
    raise ValueError(f"Unknown method {method!r}")


def load_run(root: Path, dataset: str, method: str, seed: int) -> dict:
    path, key, recorded_seed = run_files(root, dataset, method, seed)
    if recorded_seed != seed:
        raise ValueError(f"{path}: directory says seed {seed}, run recorded seed {recorded_seed}")
    metrics = _read(path)
    if method == "metapose" and metrics.get("gauge") != "own":
        raise ValueError(f"{path}: MetaPose must be scored in its own body coordinates")
    score = metrics[key]
    if score["sample_count"] != EXPECTED[dataset]["test"]:
        raise ValueError(f"{path}: incomplete test coverage ({score['sample_count']} entries)")
    values = {m: float(score[m]) * 1000.0 for m in METRICS}
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError(f"{path}: nonfinite metric")
    return dict(seed=seed, path=str(path), **values)


def aggregate(runs: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        values = np.array([r[m] for r in runs])
        out[m] = dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                      min=float(values.min()), max=float(values.max()), n=len(values))
    return out


def summarize(root: Path, seeds: list[int], datasets=DATASETS, methods=METHODS) -> dict:
    result = dict(seeds=seeds, units="mm; acceleration in mm per sampled frame squared", sd="sample (n - 1)",
                  methods={})
    for dataset in datasets:
        for method in methods:
            runs = [load_run(root, dataset, method, seed) for seed in seeds]
            result["methods"][f"{dataset}/{method}"] = dict(runs=runs, aggregate=aggregate(runs))
    return result


def markdown(summary: dict) -> str:
    lines = [f"# Published-method adaptations over seeds {summary['seeds']}", "",
             "Mean ± sample standard deviation; MPJPE and PA-MPJPE in mm, acceleration in mm per sampled frame squared.", "",
             "| Dataset | Method | MPJPE | PA-MPJPE | Accel. | per-seed MPJPE |",
             "|---|---|---|---|---|---|"]
    for name, entry in summary["methods"].items():
        dataset, method = name.split("/")
        agg = entry["aggregate"]
        cells = [f"{agg[m]['mean']:.2f} ± {agg[m]['sd']:.2f}" if agg[m]["sd"] is not None else f"{agg[m]['mean']:.2f}"
                 for m in METRICS]
        per_seed = ", ".join(f"{r['mpjpe']:.2f}" for r in entry["runs"])
        lines.append(f"| {dataset} | {method} | " + " | ".join(cells) + f" | {per_seed} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    a = p.parse_args()
    summary = summarize(a.root, a.seeds, a.datasets, a.methods)
    (a.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (a.root / "summary.md").write_text(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
