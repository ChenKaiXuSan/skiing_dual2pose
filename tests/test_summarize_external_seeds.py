import json

import pytest

from dual2pose.experiments.revision.summarize_external_seeds import summarize


def score(mpjpe, count=30):
    return dict(mpjpe=mpjpe, pa_mpjpe=mpjpe / 2, acceleration_error=mpjpe / 4, sample_count=count)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_tree(root, seeds=(0, 1), gauge="own", count=30, recorded=None):
    for seed in seeds:
        rec = seed if recorded is None else recorded
        base = root / "ski"
        write(base / "deciwatch" / f"seed_{seed}" / "config.json", dict(seed=rec))
        write(base / "deciwatch" / f"seed_{seed}" / "metrics.json", dict(deciwatch=score(.1 + seed / 1000, count)))
        write(base / "stride" / f"seed_{seed}" / "report.json", dict(seed=rec))
        write(base / "stride" / f"seed_{seed}" / "metrics.json", dict(stride_adapted=score(.2, count)))
        write(base / "metapose" / f"seed_{seed}" / "train" / "config.json", dict(seed=rec))
        write(base / "metapose" / f"seed_{seed}" / "evaluation" / "metrics.json",
              dict(metapose=score(.3, count), gauge=gauge))


def test_mean_and_sample_sd_in_mm(tmp_path):
    make_tree(tmp_path)
    out = summarize(tmp_path, [0, 1], datasets=("ski",))
    agg = out["methods"]["ski/deciwatch"]["aggregate"]["mpjpe"]
    assert agg["mean"] == pytest.approx(100.5)
    assert agg["sd"] == pytest.approx(0.7071, abs=1e-4)
    assert out["methods"]["ski/stride"]["aggregate"]["mpjpe"]["sd"] == pytest.approx(0)


def test_mislabelled_seed_incomplete_coverage_or_old_gauge_rejected(tmp_path):
    make_tree(tmp_path / "a", recorded=42)
    with pytest.raises(ValueError):
        summarize(tmp_path / "a", [0, 1], datasets=("ski",))
    make_tree(tmp_path / "b", count=29)
    with pytest.raises(ValueError):
        summarize(tmp_path / "b", [0, 1], datasets=("ski",))
    make_tree(tmp_path / "c", gauge="input_left")
    with pytest.raises(ValueError):
        summarize(tmp_path / "c", [0, 1], datasets=("ski",))


def test_missing_seed_rejected(tmp_path):
    make_tree(tmp_path, seeds=(0,))
    with pytest.raises(FileNotFoundError):
        summarize(tmp_path, [0, 1], datasets=("ski",))
