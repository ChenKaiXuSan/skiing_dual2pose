"""Collect the revision control experiments into seed-level tables.

Reads every ``metrics.json`` below a run directory and writes

    summary.json   all numbers (per run, per seed aggregate, per independent group)
    summary.md     readable tables: mean and sample standard deviation over seeds,
                   per-sequence means, and bootstrap intervals over test entries

Seeds: mean and sample standard deviation (n - 1). Bootstrap: 10,000 resamples of
test entries with replacement (seed 0), applied to per-entry errors averaged over
seeds; paired differences resample the same entries for both methods. Entries are
camera pairs, which share sequences and cameras, so these intervals describe the
evaluated entries, not independent recordings; per-sequence values are listed for
that reason.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("mpjpe", "pa_mpjpe", "bone_scaled_mpjpe", "n_mpjpe", "acceleration_error")
LABELS = {"mpjpe": "MPJPE", "pa_mpjpe": "PA-MPJPE", "bone_scaled_mpjpe": "Bone-scaled",
          "n_mpjpe": "N-MPJPE", "acceleration_error": "Accel."}

# Run directories the authors decided not to report (2026-12-01): the framewise residual
# MLP baseline and its single-view versions. Their outputs stay on disk and are listed
# only with --include-unreported.
UNREPORTED_VARIANTS = ("mlp", "mlp_left_only", "mlp_right_only")


def collect(root: Path, include_unreported: bool = False):
    """rows[(experiment, test_set, method)] -> list of (seed, summary, per-sample mpjpe or None)."""
    rows = defaultdict(list)
    for path in sorted(root.rglob("metrics.json")):
        metrics = json.loads(path.read_text())
        if metrics.get("status") != "complete":
            continue
        relative = path.parent.relative_to(root)
        if not include_unreported and len(relative.parts) >= 2 and relative.parts[1] in UNREPORTED_VARIANTS:
            continue
        samples_path = path.parent / "per_sample_mpjpe_m.npz"
        samples = np.load(samples_path) if samples_path.exists() else {}
        if relative.parts[0] == "trivial":
            experiment = relative.parts[1]
            for test_set, methods in metrics["results"].items():
                for method, summary in methods.items():
                    key = f"{test_set}__{method}__mpjpe"
                    rows[(experiment, test_set, method)].append(
                        (None, summary, samples[key] if key in samples else None))
            continue
        if "reported" not in metrics or len(relative.parts) < 3:
            continue  # other result types (stream-loss tables, external runners) have their own format
        experiment, variant = relative.parts[0], relative.parts[1]
        reported = metrics["reported"]
        prefix = "selected" if reported == "validation_selected" else "final"
        for test_set, feeds in metrics["results"][reported].items():
            for feed, summary in feeds.items():
                method = variant if feed == "matched" else f"{variant} [{feed}]"
                key = f"{prefix}__{test_set}__{feed}__mpjpe"
                rows[(experiment, test_set, method)].append(
                    (metrics["seed"], summary, samples[key] if key in samples else None))
        if reported == "validation_selected" and "final_epoch" in metrics["results"]:
            for test_set, feeds in metrics["results"]["final_epoch"].items():
                summary = feeds["matched"]
                rows[(experiment, test_set, f"{variant} (final epoch)")].append((metrics["seed"], summary, None))
    return rows


def aggregate(entries):
    out = {"seeds": sorted(s for s, _, _ in entries if s is not None), "runs": len(entries)}
    for name in METRICS:
        values = np.asarray([summary[name] for _, summary, _ in entries if name in summary], dtype=np.float64)
        if len(values) == 0:
            continue
        out[name] = {"mean": float(values.mean()),
                     "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                     "min": float(values.min()), "max": float(values.max())}
    groups = sorted(entries[0][1]["per_group"])
    out["per_group_mpjpe"] = {g: float(np.mean([s["per_group"][g]["mpjpe"] for _, s, _ in entries])) for g in groups}
    samples = [x for _, _, x in entries if x is not None]
    out["per_sample_mm"] = (1000.0 * np.mean(np.stack(samples), axis=0)) if len(samples) == len(entries) else None
    return out


def bootstrap(values, other=None, resamples=10000, seed=0):
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(resamples, len(values)))
    data = values if other is None else values - other
    means = data[index].mean(axis=1)
    return float(data.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(stat):
    if stat is None:
        return "–"
    return f"{stat['mean']:.2f}" if stat["sd"] is None else f"{stat['mean']:.2f} ± {stat['sd']:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bootstrap-max-entries", type=int, default=1000,
                        help="bootstrap only test sets with at most this many entries")
    parser.add_argument("--include-unreported", action="store_true",
                        help="also list the run directories named in UNREPORTED_VARIANTS")
    args = parser.parse_args()
    rows = collect(args.root, args.include_unreported)
    table = {key: aggregate(entries) for key, entries in rows.items()}

    # Trivial baselines belong next to the learned results of the same data.
    alias = {"unity_fold0": ["unity_fold0", "unity_fold0_baselines", "unity_fold0_dlt"],
             "unity_avatar_female": ["unity_avatar_female", "unity_avatar_female_baselines"],
             "unity_avatar_male": ["unity_avatar_male", "unity_avatar_male_baselines"],
             "ski_native": ["ski_native", "ski_native_baselines", "ski_native_dlt"],
             "ski_aligned": ["ski_aligned", "ski_aligned_baselines", "ski_aligned_dlt"],
             "ski_aligned_val_subject4": ["ski_aligned_val_subject4", "ski_aligned_val_subject4_baselines"],
             "ski_native_val_subject4": ["ski_native_val_subject4"],
             "ski_constructed_reference": ["ski_constructed_reference"]}
    lines, export = ["# Revision control experiments", ""], {}
    for title, members in alias.items():
        keys = [k for k in table if k[0] in members]
        for test_set in sorted({k[1] for k in keys}):
            selected = sorted((k for k in keys if k[1] == test_set), key=lambda k: table[k]["mpjpe"]["mean"])
            if not selected:
                continue
            lines += [f"## {title} / {test_set}", "",
                      "| Method | Runs | " + " | ".join(LABELS[m] for m in METRICS) + " |",
                      "|---|---|" + "---|" * len(METRICS)]
            for key in selected:
                stat = table[key]
                lines.append(f"| {key[2]} | {stat['runs']} | " + " | ".join(fmt(stat.get(m)) for m in METRICS) + " |")
                export[" / ".join(key)] = {k: v for k, v in stat.items() if k != "per_sample_mm"}
            groups = sorted(table[selected[0]]["per_group_mpjpe"])
            lines += ["", "Per-sequence MPJPE (mm, mean over seeds):", "",
                      "| Method | " + " | ".join(g.split("/")[-1].replace("Anim_Female_Skier_", "F:").replace("Anim_Male_Skier_", "M:") for g in groups) + " |",
                      "|---|" + "---|" * len(groups)]
            for key in selected:
                lines.append(f"| {key[2]} | " + " | ".join(f"{table[key]['per_group_mpjpe'][g]:.2f}" for g in groups) + " |")
            with_samples = [k for k in selected if table[k]["per_sample_mm"] is not None]
            if with_samples and len(table[with_samples[0]]["per_sample_mm"]) <= args.bootstrap_max_entries:
                reference = next((k for k in with_samples if k[2] == "dual"), None)
                lines += ["", f"Bootstrap over the {len(table[with_samples[0]]['per_sample_mm'])} test entries "
                              "(95% interval; difference = method minus dual):", "",
                          "| Method | MPJPE [95% CI] | Difference to dual [95% CI] |", "|---|---|---|"]
                for key in with_samples:
                    mean, low, high = bootstrap(table[key]["per_sample_mm"])
                    cell = "–"
                    if reference is not None and key != reference:
                        d, dl, dh = bootstrap(table[key]["per_sample_mm"], table[reference]["per_sample_mm"])
                        cell = f"{d:+.2f} [{dl:+.2f}, {dh:+.2f}]"
                    lines.append(f"| {key[2]} | {mean:.2f} [{low:.2f}, {high:.2f}] | {cell} |")
                    export[" / ".join(key)]["bootstrap_mpjpe"] = [mean, low, high]
            lines.append("")
    (args.root / "summary.md").write_text("\n".join(lines) + "\n")
    (args.root / "summary.json").write_text(json.dumps(export, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
