"""Model loading, prediction and scoring for the laboratory experiments of the revision.

Scoring follows the laboratory protocol of the manuscript (``dual2pose/pocket3/evaluate.py``):
every pose is expressed in its own per-frame body frame built from the hips, the neck and the
eyes (Pocket15 comparison frame, face-sign rule on), the model output is scored directly
against the canonical reference on the common 13 joints, over reliable reference joints only,
with no output alignment.  Models with the Ski-PTZ-Pose 13-joint layout are mapped into the
comparison frame with the input-left transform (``evaluate.to_comparison_frame``); models with
the Unity 15-joint layout already predict in it.

Every score is kept as per-window sums and counts, so that results can be pooled by take,
by participant or over a cohort (pooled by valid points, as in the manuscript).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import torch

from dual2pose.eval.pa_mpjpe import pa_joint_errors
from dual2pose.eval.pose_metrics import common13_pose
from dual2pose.models.crossview_fusion import CrossViewCanonicalFusion
from dual2pose.models.main_baselines import aligned_average
from dual2pose.trainer.canonicalize import canonicalize_pose_torch

LAYOUTS = {
    "unity15": dict(left_hip=6, right_hip=7, neck=14, enforce_face_z_positive=True),
    "ski13": dict(left_hip=4, right_hip=5, neck=12, enforce_face_z_positive=False),
}
# common-13 order: shoulders 0/1, elbows 2/3, hips 4/5, knees 6/7, feet 8/9, hands 10/11, neck 12
SUBSETS = {
    "common13": list(range(13)),
    "no_neck": list(range(12)),
    "no_hips": [j for j in range(13) if j not in (4, 5)],
}
GATE_MODES = {"dual": "dynamic", "dual_fixed_gate": "mean"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class Fusion:
    """A fusion network with the joint layout and body frame it was trained in."""

    def __init__(self, net: CrossViewCanonicalFusion, layout: str, source: str, meta: dict):
        if layout not in LAYOUTS:
            raise ValueError(layout)
        self.net, self.layout, self.source, self.meta = net.eval(), layout, source, meta

    def canonical(self, raw15: torch.Tensor):
        pose = raw15 if self.layout == "unity15" else common13_pose(raw15)
        return canonicalize_pose_torch(pose, **LAYOUTS[self.layout], mode="per_frame")


def load_fusion(path: Path, device="cpu") -> Fusion:
    """Lightning checkpoints of the original runs, or revision checkpoints (bare state dict + config)."""
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    meta = {"checkpoint": str(path.resolve()), "checkpoint_sha256": sha256(path)}
    if "hyper_parameters" in payload:
        from dual2pose.training_protocol import load_fusion_checkpoint
        trainer = load_fusion_checkpoint(path, device=device)
        layout = {(6, 7, 14, True): "unity15", (4, 5, 12, False): "ski13"}[
            (trainer.left_hip_idx, trainer.right_hip_idx, trainer.neck_idx, bool(trainer.face_sign))]
        if trainer.canonical_mode != "per_frame":
            raise ValueError(f"{path}: canonical mode {trainer.canonical_mode}")
        meta["format"] = "lightning"
        return Fusion(trainer.models.to(device), layout, str(path), meta)
    config = payload["config"]
    if config.get("canonical_mode") != "per_frame":
        raise ValueError(f"{path}: canonical mode {config.get('canonical_mode')}")
    layout = {"unity": "unity15", "ski": "ski13", "lab": "unity15"}[config["dataset"]]
    net = CrossViewCanonicalFusion(num_heads=4, gate_mode=config["gate_mode"],
                                   disable_output_residual=config["disable_output_residual"])
    result = net.load_state_dict(payload["state_dict"], strict=True)
    meta.update(format="revision", epoch=int(payload["epoch"]), seed=int(config["seed"]),
                variant=config["variant"], strict_load=str(result))
    return Fusion(net.to(device), layout, str(path), meta)


# --------------------------------------------------------------------------- #
# prediction in the comparison frame (common 13 joints)
# --------------------------------------------------------------------------- #
def comparison(raw15: torch.Tensor) -> torch.Tensor:
    return canonicalize_pose_torch(raw15, **LAYOUTS["unity15"], mode="per_frame")[0]


def _to_comparison(model: Fusion, output, transform, first_raw):
    if model.layout == "unity15":
        return common13_pose(output)
    from dual2pose.pocket3.evaluate import to_comparison_frame
    return to_comparison_frame(output, transform, first_raw)


@torch.no_grad()
def predict(model: Fusion, left: np.ndarray, right: np.ndarray, feed: str = "dual", device="cpu",
            batch: int = 64) -> Dict[str, np.ndarray]:
    """Full output, gate-only output (residual removed) and gate of ``model`` for (W,T,15,3) raw streams."""
    outs = {"model": [], "gate_only": [], "alpha": []}
    for s in range(0, len(left), batch):
        lr = torch.as_tensor(left[s:s + batch], device=device, dtype=torch.float32)
        rr = torch.as_tensor(right[s:s + batch], device=device, dtype=torch.float32)
        first, second = {"dual": (lr, rr), "left": (lr, lr), "right": (rr, rr)}[feed]
        a, transform = model.canonical(first)
        b = model.canonical(second)[0]
        fused, aux = model.net(a, b, return_components=True)
        outs["model"].append(_to_comparison(model, fused, transform, first).cpu().numpy())
        outs["gate_only"].append(_to_comparison(model, fused - aux["output_residual"], transform, first).cpu().numpy())
        outs["alpha"].append(aux["alpha"].cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


@torch.no_grad()
def baselines(left: np.ndarray, right: np.ndarray) -> Dict[str, np.ndarray]:
    lc = common13_pose(comparison(torch.as_tensor(left, dtype=torch.float32)))
    rc = common13_pose(comparison(torch.as_tensor(right, dtype=torch.float32)))
    return {"left": lc.numpy(), "right": rc.numpy(), "canonical_average": (0.5 * (lc + rc)).numpy(),
            "aligned_average": aligned_average(lc, rc).numpy()}


@torch.no_grad()
def reference(target: np.ndarray, reliable: np.ndarray):
    """Canonical common-13 reference and reliability; unreliable joints are zeroed before canonicalization."""
    clean = np.where(reliable[..., None], target, 0.0).astype(np.float32)
    if not reliable[..., [0, 1, 6, 7, 14]].all():
        raise ValueError("Every scored frame needs reliable eyes, hips and neck")
    c, transform = canonicalize_pose_torch(torch.as_tensor(clean), **LAYOUTS["unity15"], mode="per_frame")
    if transform["degenerate"].any():
        raise ValueError("Reference anchors define a degenerate body frame")
    return common13_pose(c).numpy(), reliable[..., 2:15]


# --------------------------------------------------------------------------- #
# scores as per-window sums
# --------------------------------------------------------------------------- #
def window_sums(pred: np.ndarray, gt: np.ndarray, rel: np.ndarray, filled: np.ndarray | None = None) -> Dict[str, np.ndarray]:
    """Per-window error sums (metres) and counts for every reported variant; pred/gt (W,T,13,3)."""
    pred = pred.astype(np.float64); gt = gt.astype(np.float64)
    err = np.linalg.norm(pred - gt, axis=-1)                                   # (W,T,13)
    out = {}
    for name, joints in SUBSETS.items():
        m = rel[..., joints]
        out[f"mpjpe_{name}_sum"] = np.where(m, err[..., joints], 0).sum(axis=(1, 2))
        out[f"mpjpe_{name}_n"] = m.sum(axis=(1, 2))
    if filled is not None:
        m = rel & ~filled
        out["mpjpe_observed_sum"] = np.where(m, err, 0).sum(axis=(1, 2))
        out["mpjpe_observed_n"] = m.sum(axis=(1, 2))
    full = rel.all(axis=-1)                                                    # (W,T)
    pa = np.zeros(full.shape)
    if full.any():
        e, _ = pa_joint_errors(pred[full], gt[full])
        pa[full] = e.mean(axis=-1)
    out["pa_mpjpe_sum"] = pa.sum(axis=1)
    out["pa_mpjpe_n"] = full.sum(axis=1)
    ap = pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]
    ag = gt[:, 2:] - 2 * gt[:, 1:-1] + gt[:, :-2]
    m3 = rel[:, 2:] & rel[:, 1:-1] & rel[:, :-2]
    out["accel_sum"] = np.where(m3, np.linalg.norm(ap - ag, axis=-1), 0).sum(axis=(1, 2))
    out["accel_n"] = m3.sum(axis=(1, 2))
    return out


def pooled(sums: Dict[str, np.ndarray], keep: np.ndarray | None = None) -> Dict[str, float]:
    """Point-weighted means in millimetres over the selected windows."""
    keep = slice(None) if keep is None else keep
    out = {}
    for key in sums:
        if key.endswith("_sum"):
            base = key[:-4]
            n = float(np.asarray(sums[base + "_n"])[keep].sum())
            out[base] = 1000.0 * float(np.asarray(sums[key])[keep].sum()) / n if n else float("nan")
            out[base + "_points"] = int(n)
    return out


def score_methods(outputs: Dict[str, np.ndarray], gt: np.ndarray, rel: np.ndarray,
                  filled: np.ndarray | None = None) -> Dict[str, Dict[str, np.ndarray]]:
    return {name: window_sums(pred, gt, rel, filled) for name, pred in outputs.items()}


# --------------------------------------------------------------------------- #
# the earlier recording (chen_4, 2026-10-12)
# --------------------------------------------------------------------------- #
def chen4_cohorts() -> Dict[str, dict]:
    """The 17-window full recording and the 7-window held-out cohort of the manuscript.

    Built with the unchanged repository functions (``workflow_training._pocket_data`` and
    ``_pocket_blocks``/``_pocket_sets``; ``evaluate.build_windows`` with stride 30), so the
    windows, pairing and reliability masks are those of the published laboratory analysis.
    """
    from dual2pose.experiments import workflow_training as wt
    from dual2pose.pocket3 import evaluate as ep
    data = wt._pocket_data()
    L, R, j, gt, usable, anchor = data
    starts = ep.build_windows(usable, 30, 30, anchor)
    li = np.stack([np.arange(s, s + 30) for s in starts])
    cohorts = {"chen4_full17": dict(left=L[li], right=R[j[li]], target=gt["joints"][li], reliable=gt["reliable"][li],
                                    blocks=np.zeros(len(starts), dtype=int))}
    parts = []
    for k, direction in enumerate(("forward", "reverse")):
        blocks = wt._pocket_blocks(data, direction)
        _, sets = wt._pocket_sets(data, {"test": blocks["test"]})
        parts.append((k, sets["test"]))
    cohorts["chen4_heldout7"] = dict(
        left=np.concatenate([p[1][0] for p in parts]), right=np.concatenate([p[1][1] for p in parts]),
        target=np.concatenate([p[1][2] for p in parts]), reliable=np.concatenate([p[1][3] for p in parts]),
        blocks=np.concatenate([np.full(len(p[1][0]), p[0]) for p in parts]))
    return cohorts


def evaluate_cohort(models: Dict[str, Fusion], left, right, target, reliable, filled=None, device="cpu",
                    feeds: Dict[str, Callable] | None = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Per-window sums for the four baselines and, per model, the full and gate-only outputs."""
    gt, rel = reference(target, reliable)
    fil = None if filled is None else filled[..., 2:15]
    outputs = baselines(left, right)
    alphas = {}
    for label, model in models.items():
        p = predict(model, left, right, "dual", device)
        outputs[f"model[{label}]"] = p["model"]
        outputs[f"gate_only[{label}]"] = p["gate_only"]
        alphas[label] = float(p["alpha"].mean())
    scores = score_methods(outputs, gt, rel, fil)
    for label, a in alphas.items():
        scores[f"model[{label}]"]["alpha_mean"] = np.full(len(left), a)
    return scores
