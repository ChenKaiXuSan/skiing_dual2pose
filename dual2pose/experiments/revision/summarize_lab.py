"""Summarize the five-participant laboratory experiments (frozen models and leave-one-participant-out).

Reads ``<root>/frozen`` (evaluate_lab_frozen) and ``<root>/loso`` (run_lab_variants) and writes
``<root>/summary.json`` and ``<root>/summary.md``.

Aggregation.  Every number is a point-weighted mean of per-window sums (common-13 MPJPE over
reliable reference joints, no output alignment).  For a trained configuration, the test
windows of the five folds together cover every participant exactly once; for each seed the
five folds are pooled, and the table reports the mean and sample SD over the five seeds.
Per-participant values are pooled over that participant's two motions and averaged over seeds.
Paired differences are formed per participant (seed-averaged), so their spread describes
participants, the independent unit of this recording.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dual2pose.eval.main_baseline_data import write_json
from dual2pose.pocket3 import lab_multisubject as lm

SEEDS = range(5)
METRICS = ("mpjpe_common13", "pa_mpjpe", "accel", "mpjpe_no_neck", "mpjpe_observed")


def load_npz(path: Path) -> dict:
    """{(set, method): {metric: array}} from keys 'set|method|metric'."""
    out = defaultdict(dict)
    with np.load(path) as z:
        for key in z.files:
            a, b, c = key.split("|")
            out[(a, b)][c] = z[key]
    return out


def pool(entries) -> dict:
    """Point-weighted means (mm) over a list of per-window sum dicts."""
    out = {}
    for m in METRICS:
        s = sum(float(e[m + "_sum"].sum()) for e in entries if m + "_sum" in e)
        n = sum(float(e[m + "_n"].sum()) for e in entries if m + "_n" in e)
        out[m] = 1000.0 * s / n if n else float("nan")
    return out


def take_names(subject):
    return [lm.trial_name(subject, a) for a in lm.ACTIONS]


class Collector:
    """method -> seed -> participant -> list of per-window sum dicts (12-04 recording)."""

    def __init__(self):
        self.data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    def add(self, method, seed, subject, entry):
        self.data[method][seed][subject].append(entry)

    def table(self):
        out = {}
        for method, seeds in self.data.items():
            per_seed = {k: pool([e for subj in v.values() for e in subj]) for k, v in seeds.items()}
            subjects = sorted({s for v in seeds.values() for s in v})
            per_subject = {s: {m: float(np.mean([pool(seeds[k][s])[m] for k in seeds if s in seeds[k]]))
                               for m in METRICS} for s in subjects}
            row = {"seeds": len(per_seed), "per_subject": per_subject}
            for m in METRICS:
                vals = [per_seed[k][m] for k in sorted(per_seed)]
                row[m] = float(np.mean(vals))
                row[m + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[m + "_per_seed"] = vals
            out[method] = row
        return out


def collect(root: Path, neck: str):
    """Frozen baselines/models and trained configurations on the 12-04 test windows, and chen_4 cohorts."""
    col = Collector()
    frozen = load_npz(root / "frozen" / f"neck_{neck}__pairing_v5" / "scores.npz")
    for (take, method), entry in frozen.items():
        subject = take.split("__")[0]
        if method in ("left", "right", "canonical_average", "aligned_average"):
            for k in SEEDS:
                col.add(method, k, subject, entry)
        elif method in ("model[unity_submitted]", "gate_only[unity_submitted]"):
            for k in SEEDS:
                col.add(f"frozen {method}", k, subject, entry)
        elif method.startswith(("model[unity_s", "model[ski_s", "gate_only[unity_s", "gate_only[ski_s")):
            family, k = method.rsplit("_s", 1)
            col.add(f"frozen {family}]", int(k[:-1]), subject, entry)
    chen = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # cohort -> method -> fold -> entries
    loso = root / "loso" / f"neck_{neck}"
    missing = []
    for init in ("random", "unity"):
        for variant in ("dual", "left_only", "right_only"):
            for subject in lm.SUBJECTS:
                for k in SEEDS:
                    run = loso / init / variant / f"fold_{subject}" / f"seed{k}"
                    metrics = run / "metrics.json"
                    if not metrics.exists() or json.loads(metrics.read_text()).get("status") != "complete":
                        missing.append(str(run.relative_to(root)))
                        continue
                    for (set_name, feed), entry in load_npz(run / "scores.npz").items():
                        label = f"{init}:{variant}" + ("" if feed == "matched" else f" [{feed}]")
                        if set_name.startswith("chen4"):
                            chen[set_name][label][subject].append((k, entry))
                        else:
                            col.add(label, k, subject, entry)
        for subject in lm.SUBJECTS:
            path = loso / "trivial" / f"fold_{subject}" / "scores.npz"
            if init == "random" and path.exists():
                for (set_name, method), entry in load_npz(path).items():
                    if set_name.startswith("chen4"):
                        chen[set_name][f"trivial:{method}"][subject].append((0, entry))
                    else:
                        for k in SEEDS:
                            col.add(f"trivial:{method}", k, subject, entry)
            elif init == "random":
                missing.append(str(path.relative_to(root)))
    return col, chen, missing


def paired(table: dict, a: str, b: str) -> dict:
    """Per-participant difference a - b (seed-averaged MPJPE), with the count of participants where a < b."""
    if a not in table or b not in table:
        return {}
    diffs = {s: table[a]["per_subject"][s]["mpjpe_common13"] - table[b]["per_subject"][s]["mpjpe_common13"]
             for s in table[a]["per_subject"] if s in table[b]["per_subject"]}
    vals = np.array(list(diffs.values()))
    return {"per_subject": diffs, "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "a_better": int((vals < 0).sum()), "participants": int(len(vals))}


def oracle_min(table: dict, a: str, b: str, name: str) -> None:
    """Per participant the better of two methods (chosen on the test data: an optimistic reference)."""
    if a not in table or b not in table:
        return
    per = {s: min(table[a]["per_subject"][s], table[b]["per_subject"][s], key=lambda r: r["mpjpe_common13"])
           for s in table[a]["per_subject"]}
    table[name] = {"per_subject": per, "note": f"per participant the better of {a} and {b}, chosen on test data"}


def chen_table(chen: dict) -> dict:
    groups = {"P01_held_out (unseen subject and session)": ["P01"],
              "P01_in_training (same subject, new session)": ["P02", "P03", "P04"]}
    out = {}
    for cohort, methods in chen.items():
        out[cohort] = {}
        for method, folds in methods.items():
            out[cohort][method] = {}
            for gname, members in groups.items():
                per_seed = defaultdict(list)
                for s in members:
                    for k, entry in folds.get(s, []):
                        per_seed[k].append(pool([entry])["mpjpe_common13"])
                vals = [float(np.mean(v)) for v in per_seed.values()]
                if vals:
                    out[cohort][method][gname] = {"mpjpe_common13": float(np.mean(vals)),
                                                  "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                                  "seeds": len(vals)}
    return out


def fmt(row, m="mpjpe_common13"):
    if "seeds" not in row:
        return "—"
    return f"{row[m]:.2f} ± {row[m + '_sd']:.2f}" if row.get(m + "_sd", 0) > 1e-6 else f"{row[m]:.2f}"


def markdown(results: dict) -> str:
    lines = ["# Five-participant laboratory recording: summary", ""]
    for neck, res in results.items():
        t = res["table"]
        lines += [f"## Reference neck: {neck}", "",
                  "Pooled over the five held-out participants (177 windows); mean ± SD over five seeds where trained.", "",
                  "| Method | MPJPE | PA-MPJPE | Accel. | no neck | observed only | " +
                  " | ".join(lm.SUBJECTS) + " |", "|---|" + "---|" * (5 + len(lm.SUBJECTS))]
        for method in sorted(t):
            r = t[method]
            subj = " | ".join(f"{r['per_subject'][s]['mpjpe_common13']:.2f}" if s in r["per_subject"] else "—"
                              for s in lm.SUBJECTS)
            if "seeds" in r:
                lines.append(f"| {method} | {fmt(r)} | {fmt(r, 'pa_mpjpe')} | {fmt(r, 'accel')} | "
                             f"{fmt(r, 'mpjpe_no_neck')} | {fmt(r, 'mpjpe_observed')} | {subj} |")
            else:
                lines.append(f"| {method} | | | | | | {subj} |")
        lines += ["", "Paired per-participant differences (mm, a − b; negative favours a):", ""]
        for name, d in res["paired"].items():
            if d:
                lines.append(f"- {name}: {d['mean']:+.2f} ± {d['sd']:.2f}; a better for {d['a_better']}/{d['participants']} "
                             f"({', '.join(f'{s} {v:+.2f}' for s, v in d['per_subject'].items())})")
        if res["chen4"]:
            lines += ["", "Earlier recording (chen_4 = P01), models trained on the 12-04 recording:", ""]
            for cohort, methods in res["chen4"].items():
                lines.append(f"### {cohort}")
                for method in sorted(methods):
                    parts = [f"{g.split(' ')[0]}: {v['mpjpe_common13']:.2f} ± {v['sd']:.2f} (n={v['seeds']})"
                             for g, v in methods[method].items()]
                    lines.append(f"- {method}: " + "; ".join(parts))
                lines.append("")
        if res["missing"]:
            lines += ["", f"Missing runs ({len(res['missing'])}): " + ", ".join(res["missing"][:10])]
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="runs/revision_20261201/lab1204")
    args = ap.parse_args()
    results = {}
    for neck in lm.NECK_CONVENTIONS:
        col, chen, missing = collect(args.root, neck)
        table = col.table()
        oracle_min(table, "left", "right", "better single view (oracle)")
        for init in ("random", "unity"):
            oracle_min(table, f"{init}:left_only", f"{init}:right_only", f"{init}: better single-view refiner (oracle)")
        pairs = {}
        for init in ("random", "unity"):
            d = f"{init}:dual"
            pairs[f"{d} − canonical_average"] = paired(table, d, "canonical_average")
            pairs[f"{d} − better single view (oracle)"] = paired(table, d, "better single view (oracle)")
            pairs[f"{d} − {init}: better single-view refiner (oracle)"] = paired(
                table, d, f"{init}: better single-view refiner (oracle)")
            pairs[f"{d} − trivial:average+affine"] = paired(table, d, "trivial:average+affine")
            pairs[f"{d} − trivial:average+offset"] = paired(table, d, "trivial:average+offset")
        pairs["unity:dual − random:dual"] = paired(table, "unity:dual", "random:dual")
        results[neck] = {"table": table, "paired": pairs, "chen4": chen_table(chen), "missing": missing}
    write_json(args.root / "summary.json", results)
    (args.root / "summary.md").write_text(markdown(results))
    print(markdown(results))


if __name__ == "__main__":
    main()
