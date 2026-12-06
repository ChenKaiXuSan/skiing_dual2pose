"""Frozen fusion models on the five-participant laboratory recording (revision, R1-3 and R2-M6).

Models: the submitted Unity checkpoint, the five Unity fold-0 models of the revision
(validation-selected) and the five Ski-PTZ-Pose models trained on correctly paired frames
(final epoch).  Each is applied unchanged to every take of ``skiing_lab_20261204`` and
compared with the single views, canonical averaging and the sequence-aligned average.

Before anything else the script scores the earlier recording (chen_4) through the new code
path and requires the published values (submitted Unity checkpoint, single views, averages)
and the five corrected Ski models' values of the earlier check
(``runs/revision_20261201/lab_frozen_ski_aligned``) to be reproduced within 0.01 mm.

Configurations: reference neck ``mhr`` (primary) or ``shoulder_midpoint``; Pocket pairing
``v5`` (primary) or ``v3`` (QR-code clock only).  Outputs per configuration under
``--output``: ``scores.npz`` (per-window sums), ``windows.json`` and ``summary.json``.

    source pegasus/runtime/env.sh
    "$DUAL2POSE_PYTHON" -m dual2pose.experiments.revision.evaluate_lab_frozen \
        --output "$DUAL2POSE_RUNTIME/runs/revision_20261201/lab1204/frozen"
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from dual2pose.eval.main_baseline_data import write_json
from dual2pose.experiments.revision import lab_common as lc
from dual2pose.pocket3 import lab_multisubject as lm

RUNTIME = Path(os.environ.get("DUAL2POSE_RUNTIME", "/nonexistent"))
REVISION = RUNTIME / "runs" / "revision_20261201"
PAPER = Path(os.environ.get("DUAL2POSE_PROJECT_BASE", "/nonexistent")) / "paper/ieee_access_major_revision_20261201"
CHECKPOINTS = {
    "unity_submitted": RUNTIME / "plans/recovery_20261031_v2/main/unity/checkpoints/66-0.0287-0.0639.ckpt",
    **{f"unity_s{k}": REVISION / f"unity_fold0/dual/seed{k}/best.pt" for k in range(5)},
    **{f"ski_s{k}": REVISION / f"ski_aligned/dual/seed{k}/last.pt" for k in range(5)},
}
TOL_MM = 0.01


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def reproduction_gate(models, device) -> dict:
    cohorts = lc.chen4_cohorts()
    full = cohorts["chen4_full17"]
    scores = lc.evaluate_cohort(models, full["left"], full["right"], full["target"], full["reliable"], device=device)
    published = {r["method"]: float(r["mpjpe_mm"]) for r in read_csv(
        PAPER / "evidence/final_results_20261103/pocket_frozen_full_diagnostics_mm.csv")}
    expected = {m: published[m] for m in ("left", "right", "canonical_average", "aligned_average")}
    expected["model[unity_submitted]"] = published["canonfuse3d[unity]"]
    expected["gate_only[unity_submitted]"] = published["canonfuse3d_gate_only[unity]"]
    for r in read_csv(REVISION / "lab_frozen_ski_aligned/results_17window_mm.csv"):
        if r["checkpoint"] == "ski_aligned" and r["seed"].isdigit():
            kind = "model" if r["method"] == "canonfuse3d[ski]" else "gate_only"
            expected[f"{kind}[ski_s{r['seed']}]"] = float(r["mpjpe_mm"])
    held = cohorts["chen4_heldout7"]
    scores7 = lc.evaluate_cohort({k: v for k, v in models.items() if k.startswith("ski")},
                                 held["left"], held["right"], held["target"], held["reliable"], device=device)
    expected7 = {}
    for r in read_csv(REVISION / "lab_frozen_ski_aligned/results_7window_mm.csv"):
        if r["checkpoint"] == "ski_aligned" and r["seed"].isdigit():
            expected7[f"{r['method']}[ski_s{r['seed']}]"] = float(r["MPJPE_mm"])
    report = {"tolerance_mm": TOL_MM, "full17": {}, "heldout7": {}, "failures": []}
    for name, (got_scores, wanted) in {"full17": (scores, expected), "heldout7": (scores7, expected7)}.items():
        for method, value in wanted.items():
            got = lc.pooled(got_scores[method])["mpjpe_common13"]
            report[name][method] = {"published": value, "reproduced": got, "difference": got - value}
            if not abs(got - value) <= TOL_MM:
                report["failures"].append(f"{name}/{method}: {got:.4f} vs {value:.4f}")
    report["windows"] = {"full17": int(len(full["left"])), "heldout7": int(len(held["left"]))}
    return report


def evaluate_config(models, root, neck, pairing, device):
    trials = lm.load_all(root, neck=neck, pairing=pairing)
    per_take, windows = {}, {}
    for name, trial in trials.items():
        starts = trial.windows(30, 30)
        left, right, target, rel, filled = trial.gather(starts)
        per_take[name] = lc.evaluate_cohort(models, left, right, target, rel, filled, device=device)
        windows[name] = {"starts": [int(s) for s in starts], "cam1_rows": [int(trial.rows[s]) for s in starts]}
    return trials, per_take, windows


def summarize(per_take: dict) -> dict:
    """Pooled values per take, per participant, per motion and overall; seed statistics per family."""
    names = sorted(per_take)
    methods = list(per_take[names[0]])
    groups = {"all": names}
    for s in lm.SUBJECTS:
        groups[s] = [n for n in names if n.startswith(s + "__")]
    for a in lm.ACTIONS:
        groups[a] = [n for n in names if f"__{a}__" in n]
    groups.update({n: [n] for n in names})
    out = {}
    for group, members in groups.items():
        out[group] = {}
        for m in methods:
            cat = {k: np.concatenate([per_take[n][m][k] for n in members]) for k in per_take[members[0]][m]}
            out[group][m] = lc.pooled(cat)
            if "alpha_mean" in cat:
                out[group][m]["alpha_mean"] = float(cat["alpha_mean"].mean())
        for family in ("unity_s", "ski_s"):
            for kind in ("model", "gate_only"):
                vals = [out[group][f"{kind}[{family}{k}]"]["mpjpe_common13"] for k in range(5)
                        if f"{kind}[{family}{k}]" in out[group]]
                if vals:
                    out[group][f"{kind}[{family}*]"] = {"mpjpe_common13_mean": float(np.mean(vals)),
                                                         "mpjpe_common13_sd": float(np.std(vals, ddof=1)),
                                                         "per_seed": vals}
        single = [out[group][v]["mpjpe_common13"] for v in ("left", "right")]
        out[group]["better_single_view"] = {"mpjpe_common13": float(min(single)),
                                            "view": ("left", "right")[int(np.argmin(single))]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=lm.DEFAULT_ROOT)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    models = {label: lc.load_fusion(path, device) for label, path in CHECKPOINTS.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    gate = reproduction_gate(models, device)
    write_json(args.output / "reproduction_check.json", gate)
    if gate["failures"]:
        raise SystemExit("reproduction gate failed:\n" + "\n".join(gate["failures"]))
    print(f"reproduction gate passed ({len(gate['full17'])} + {len(gate['heldout7'])} values within {TOL_MM} mm)")
    for neck, pairing in (("mhr", "v5"), ("shoulder_midpoint", "v5"), ("mhr", "v3")):
        trials, per_take, windows = evaluate_config(models, args.root, neck, pairing, device)
        out = args.output / f"neck_{neck}__pairing_{pairing}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "scores.npz", **{f"{t}|{m}|{k}": v for t, d in per_take.items()
                                                   for m, s in d.items() for k, v in s.items()})
        write_json(out / "windows.json", windows)
        summary = summarize(per_take)
        write_json(out / "summary.json", {
            "configuration": {"neck": neck, "pairing": pairing, "window": 30, "stride": 30, "fps": 60000 / 1001 / 2},
            "checkpoints": {k: v.meta for k, v in models.items()},
            "sources": {t: tr.sources for t, tr in trials.items()},
            "results": summary})
        a = summary["all"]
        print(f"[{neck}/{pairing}] windows {sum(len(w['starts']) for w in windows.values())}: "
              f"left {a['left']['mpjpe_common13']:.2f} right {a['right']['mpjpe_common13']:.2f} "
              f"avg {a['canonical_average']['mpjpe_common13']:.2f} "
              f"unity_sub {a['model[unity_submitted]']['mpjpe_common13']:.2f} "
              f"unity {a['model[unity_s*]']['mpjpe_common13_mean']:.2f}±{a['model[unity_s*]']['mpjpe_common13_sd']:.2f} "
              f"ski {a['model[ski_s*]']['mpjpe_common13_mean']:.2f}±{a['model[ski_s*]']['mpjpe_common13_sd']:.2f}", flush=True)


if __name__ == "__main__":
    main()
