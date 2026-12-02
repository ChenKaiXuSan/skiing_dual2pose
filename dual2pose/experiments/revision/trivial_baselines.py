"""Non-learned references and trivial per-joint corrections for the revision controls.

For each input (left view, right view, canonical average) the script reports the
uncorrected error and two corrections fitted on the training split only, in the
same per-frame body coordinates used for scoring:

    offset   per-joint constant: mean(reference - input), 3 parameters per joint
    affine   per-joint least-squares 3x4 map from the input joint position to the
             reference, 12 parameters per joint

Nothing is fitted on validation or test data. The two non-learned fusion rules of the original comparison (sequence-aligned
average, quality-weighted average) are scored alongside. With --verify-checkpoint, an existing
fusion checkpoint is scored through the same metric code, which checks this
evaluation path against previously reported numbers.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dual2pose.eval.main_baseline_data import write_json
from dual2pose.experiments.revision.common import evaluate_function, summarize
from dual2pose.experiments.revision.run_fusion_variants import load_data
from dual2pose.models.main_baselines import aligned_average, quality_weighted_fusion

INPUTS = {
    "left": lambda l, r: l,
    "right": lambda l, r: r,
    "average": lambda l, r: 0.5 * (l + r),
}


@torch.no_grad()
def fit_corrections(source, target, chunk=8192, rtol=1e-10):
    """Per-joint offset (J,3) and affine map (J,4,3) by accumulated normal equations in float64.

    In per-frame body coordinates some input coordinates are zero up to float rounding (both
    hips have y = z = 0 and the neck has z = 0), so the normal equations of those joints are
    singular. They are solved by the pseudo-inverse, with eigenvalues below ``rtol`` times the
    largest one treated as zero: the minimum-norm least-squares solution, which is the ordinary
    fit for the informative coordinates and ignores the degenerate ones instead of fitting
    coefficients to rounding noise.
    """
    joints = source.shape[-2]
    device = source.device
    xtx = torch.zeros(joints, 4, 4, dtype=torch.float64, device=device)
    xty = torch.zeros(joints, 4, 3, dtype=torch.float64, device=device)
    diff = torch.zeros(joints, 3, dtype=torch.float64, device=device)
    count = 0
    for start in range(0, len(source), chunk):
        x = source[start:start + chunk].double().reshape(-1, joints, 3)
        y = target[start:start + chunk].double().reshape(-1, joints, 3)
        xh = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
        xtx += torch.einsum("nja,njb->jab", xh, xh)
        xty += torch.einsum("nja,njb->jab", xh, y)
        diff += (y - x).sum(dim=0)
        count += len(x)
    offset = (diff / count).float()
    affine = (torch.linalg.pinv(xtx, rtol=rtol, hermitian=True) @ xty).float()
    return offset, affine


def apply_affine(pose, affine):
    homogeneous = torch.cat([pose, torch.ones_like(pose[..., :1])], dim=-1)
    return torch.einsum("btja,jac->btjc", homogeneous, affine)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["unity", "ski"], required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="fold0")
    parser.add_argument("--ski-val-subject", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-checkpoint", type=Path,
                        help="existing fusion checkpoint to score through this evaluation path")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, _, tests, test_groups, record = load_data(args)

    methods = {}
    for name, combine in INPUTS.items():
        offset, affine = fit_corrections(combine(train[0], train[1]), train[2])
        methods[name] = combine
        methods[f"{name}+offset"] = lambda l, r, c=combine, o=offset: c(l, r) + o
        methods[f"{name}+affine"] = lambda l, r, c=combine, a=affine: apply_affine(c(l, r), a)
    # Non-learned fusion rules of the original comparison (no fitted parameters).
    methods["aligned_average"] = aligned_average
    methods["quality_weighted"] = quality_weighted_fusion
    if args.verify_checkpoint is not None:
        from dual2pose.experiments.run_main_baselines import ReferenceModel
        reference = ReferenceModel(args.verify_checkpoint).to(args.device).eval()
        methods["checkpoint"] = lambda l, r: reference(l, r)

    results, samples = {}, {}
    for test_name, arrays in tests.items():
        for method, function in methods.items():
            values = evaluate_function(function, arrays)
            results.setdefault(test_name, {})[method] = summarize(values, test_groups[test_name])
            samples[f"{test_name}__{method}__mpjpe"] = values["mpjpe"].astype(np.float32)
            print(f"{test_name:28s} {method:16s} MPJPE {results[test_name][method]['mpjpe']:9.4f} mm  "
                  f"PA {results[test_name][method]['pa_mpjpe']:8.4f}  "
                  f"N {results[test_name][method]['n_mpjpe']:8.4f}  "
                  f"acc {results[test_name][method]['acceleration_error']:8.4f}", flush=True)
    np.savez_compressed(args.output / "per_sample_mpjpe_m.npz", **samples)
    write_json(args.output / "test_groups.json", test_groups)
    write_json(args.output / "metrics.json", dict(
        status="complete", dataset=args.dataset,
        fit="training split only; per-joint offset and affine (minimum-norm least squares)",
        verify_checkpoint=str(args.verify_checkpoint) if args.verify_checkpoint else None,
        train_samples=len(train[0]), data=record, results=results))


if __name__ == "__main__":
    main()
