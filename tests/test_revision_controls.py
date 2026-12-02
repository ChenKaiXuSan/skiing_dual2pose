"""Safeguards of the revision control experiments."""
import json
import warnings

import pytest
import torch

from dual2pose.experiments.revision.common import finished_run, require_finished_run
from dual2pose.experiments.revision.trivial_baselines import apply_affine, fit_corrections
from dual2pose.ski_pairing import LEGACY_ENV, require_frame_id_naming
from dual2pose.split_counts import accepted_counts


def _write_metrics(directory, status="complete", **config):
    directory.mkdir(parents=True, exist_ok=True)
    configuration = {**dict(dataset="ski", variant="dual", seed=0, epochs=100, smoke_steps=0,
                            source_sha256={"a.py": "old"}), **config}
    (directory / "metrics.json").write_text(json.dumps(dict(status=status, configuration=configuration)))
    return configuration


def test_finished_run_reuses_only_a_complete_run_with_the_same_settings(tmp_path):
    assert finished_run(tmp_path / "missing", {"epochs": 100}) is False
    config = _write_metrics(tmp_path / "done")
    assert finished_run(tmp_path / "done", dict(config, source_sha256={"a.py": "edited"})) is True
    with pytest.raises(RuntimeError, match="other settings"):
        finished_run(tmp_path / "done", dict(config, epochs=2))
    smoke = _write_metrics(tmp_path / "smoke", status="smoke_not_admissible", epochs=1)
    with pytest.raises(RuntimeError, match="smoke_not_admissible"):
        finished_run(tmp_path / "smoke", dict(smoke, epochs=100))


def test_stream_loss_inputs_must_be_finished_runs(tmp_path):
    with pytest.raises(RuntimeError, match="not finished"):
        require_finished_run(tmp_path / "running", dataset="ski")
    _write_metrics(tmp_path / "done")
    assert require_finished_run(tmp_path / "done", dataset="ski", variant="dual", seed=0)["status"] == "complete"
    with pytest.raises(RuntimeError):
        require_finished_run(tmp_path / "done", dataset="unity")
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke" / "metrics.json").write_text(json.dumps(
        dict(status="complete", configuration=dict(dataset="ski", smoke_steps=5))))
    with pytest.raises(RuntimeError, match="smoke_steps 5"):
        require_finished_run(tmp_path / "smoke", dataset="ski")


def _degenerate_poses(generator, count=4000):
    """Body-frame-like poses: joint 0 has y = z = 0 up to rounding, joint 1 is fully informative."""
    pose = torch.randn(count, 1, 2, 3, generator=generator, dtype=torch.float64) * 0.05
    pose[..., 0, 1:] = torch.randn(count, 1, 2, generator=generator, dtype=torch.float64) * 1e-9
    return pose.float()


def test_affine_fit_ignores_coordinates_that_are_zero_up_to_rounding():
    generator = torch.Generator().manual_seed(0)
    source = _degenerate_poses(generator)
    true_map = torch.tensor([[1.1, 0.2, -0.1], [0.0, 0.9, 0.3], [0.1, -0.2, 1.05], [0.01, 0.02, -0.03]])
    target = apply_affine(source, true_map.expand(2, 4, 3))
    offset, affine = fit_corrections(source, target)
    # The informative joint recovers the map; the degenerate joint gets no noise-driven coefficients.
    assert torch.allclose(affine[1], true_map, atol=1e-4)
    assert affine[0, 1:3].abs().max() < 1e-3
    assert torch.allclose(apply_affine(source, affine), target, atol=1e-5)
    # Exactly zero columns no longer make the solve fail.
    source[..., 0, 1:] = 0
    fit_corrections(source, apply_affine(source, true_map.expand(2, 4, 3)))


def _camera(root, first_id, names_by_position):
    detector = root / "sam3d_body_results/inference/train/seq_1/cam_00"
    images = root / "data/train/seq_1/cam_00"
    detector.mkdir(parents=True)
    images.mkdir(parents=True)
    for position in range(5):
        (images / f"image_{first_id + position:06d}.png").touch()
        number = position if names_by_position else first_id + position
        (detector / f"{number:06d}_sam3d_body.npz").touch()
    return detector


def test_position_named_ski_detector_outputs_are_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(LEGACY_ENV, raising=False)
    require_frame_id_naming(_camera(tmp_path / "aligned", 16, names_by_position=False))
    positional = _camera(tmp_path / "original", 16, names_by_position=True)
    with pytest.raises(RuntimeError, match="named by position"):
        require_frame_id_naming(positional)
    monkeypatch.setenv(LEGACY_ENV, "1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        require_frame_id_naming(positional)
    assert any("named by position" in str(w.message) for w in caught)


def test_ski_training_counts_are_shared():
    from dual2pose.eval.main_baseline_data import accepted_counts as reexported
    from dual2pose.experiments.run_metapose_stable import SKI_TRAIN_FRAMES

    assert accepted_counts("ski", "train") == (150, 145) == reexported("ski", "train")
    assert accepted_counts("ski", "test") == (30,)
    assert accepted_counts("unity", "test") == (64440,)
    assert SKI_TRAIN_FRAMES == (4500, 4350)
