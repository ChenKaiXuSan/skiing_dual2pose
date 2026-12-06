import numpy as np
import pytest
import torch

from dual2pose.experiments.revision import lab_common as lc
from dual2pose.experiments.revision.run_lab_variants import fold_roles, masked_fit, masked_objective
from dual2pose.pocket3 import lab_multisubject as lm


def test_model15_indices_match_sam3d_mapping():
    assert lm.MHR70_TO_MODEL15 == [1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 41, 62, 69]


def test_pair_nearest_picks_closest_true_time():
    t_left = np.array([0.0, 1.0, 2.0, 3.0])
    t_right = np.array([0.4, 1.45, 2.3, 3.1])
    j, resid = lm._pair_nearest(t_left, t_right)
    assert j.tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(resid, [0.4, 0.45, 0.3, 0.1])
    j, resid = lm._pair_nearest(np.array([2.0]), np.array([1.45, 2.6]))
    assert j.tolist() == [0] and resid[0] == pytest.approx(-0.55)
    j, _ = lm._pair_nearest(np.array([2.9]), t_right)
    assert j.tolist() == [3]


def test_interpolate_is_linear_and_needs_two_valid_nodes():
    t = np.array([0.0, 1.0, 2.0])
    pts = np.zeros((3, 2, 3)); pts[:, 0, 0] = [0.0, 10.0, 20.0]; pts[:, 1, 1] = [1.0, 2.0, 3.0]
    valid = np.ones((3, 2), bool); valid[2, 1] = False
    filled = np.zeros((3, 2), bool); filled[1, 0] = True
    out, rel, fil = lm._interpolate(np.array([0.25, 1.5, 2.5, -0.1]), t, pts, valid, filled)
    assert out[0, 0, 0] == pytest.approx(2.5) and out[1, 0, 0] == pytest.approx(15.0)
    assert rel[:, 0].tolist() == [True, True, False, False]
    assert rel[:, 1].tolist() == [True, False, False, False]
    assert fil[:, 0].tolist() == [True, True, False, False]
    assert (out[~rel] == 0).all()


def test_folds_are_disjoint_and_cover_everyone():
    for s in lm.SUBJECTS:
        roles = fold_roles(s)
        members = [roles["test"], roles["val"], *roles["train"]]
        assert sorted(members) == sorted(lm.SUBJECTS) and len(set(members)) == 5
    assert fold_roles("P05")["val"] == "P01"


def test_masked_objective_equals_benchmark_objective_when_all_reliable():
    from dual2pose.experiments.run_gate_ablation import fusion_objective
    g = torch.Generator().manual_seed(0)
    p, l, r, t = (torch.randn(2, 30, 15, 3, generator=g) for _ in range(4))
    a = torch.rand(2, 30, 15, 1, generator=g)
    mask = torch.ones(2, 30, 15, dtype=torch.bool)
    assert masked_objective(p, a, l, r, t, mask).item() == pytest.approx(fusion_objective(p, a, l, r, t).item(), rel=1e-6)


def test_masked_fit_ignores_unreliable_joints():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, 30, 15, 3, generator=g)
    y = x + torch.tensor([0.1, -0.2, 0.3])
    mask = torch.ones(4, 30, 15, dtype=torch.bool)
    y_bad = y.clone(); y_bad[0, :, 3] += 100.0; mask[0, :, 3] = False
    offset, affine = masked_fit(x, y_bad, mask)
    torch.testing.assert_close(offset[3], torch.tensor([0.1, -0.2, 0.3]), atol=1e-5, rtol=0)


def test_window_sums_pool_to_point_weighted_mean():
    gt = np.zeros((2, 3, 13, 3)); pred = gt.copy(); pred[0, ..., 0] = 0.01; pred[1, ..., 0] = 0.03
    rel = np.ones((2, 3, 13), bool); rel[1, :, :6] = False
    pooled = lc.pooled(lc.window_sums(pred, gt, rel))
    expected = (39 * 10 + 21 * 30) / 60
    assert pooled["mpjpe_common13"] == pytest.approx(expected)
    assert pooled["mpjpe_common13_points"] == 60
