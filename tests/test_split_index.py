"""The fixed split indices in splits/ and their expansion to loader index files."""
import importlib.util
import json
from itertools import combinations
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("split_index", ROOT / "tools/split_index.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(name):
    return json.loads((ROOT / "splits" / name).read_text(encoding="utf-8"))


def _action(sequence):
    return sequence.split("Skier_", 1)[1]


def test_unity_main_split_partitions_the_24_sequences():
    split = _load("unity_folds.json")
    cameras = split["cameras"]
    assert len(cameras) == 180 == len(set(cameras)) and cameras == sorted(cameras)
    pairs = len(list(combinations(cameras, 2)))
    assert pairs == 16110
    for fold in split["folds"].values():
        parts = [fold[name] for name in ("train", "val", "test")]
        assert [len(p) for p in parts] == [12, 8, 4]
        assert sorted(sum(parts, [])) == sorted(split["frames"])
        assert fold["entries"] == {"train": 12 * pairs, "val": 8 * pairs, "test": 4 * pairs}
    main = split["folds"]["0"]
    assert main["entries"] == {"train": 193320, "val": 128880, "test": 64440}
    assert [sum(s.startswith("female/") for s in main[n]) for n in ("train", "val", "test")] == [5, 6, 1]
    assert [split["frames"][s] for s in main["test"]] == [22, 33, 20, 20]
    assert (min(split["frames"].values()), max(split["frames"].values())) == (20, 65)


def test_unity_main_split_shares_action_names_across_avatars():
    main = _load("unity_folds.json")["folds"]["0"]
    names = {name: {_action(s) for s in main[name]} for name in ("train", "val", "test")}
    assert names["test"] & names["train"] == {"From_Skiing_To_Straight", "From_Losing_To_Idle"}
    assert names["test"] & names["val"] == {"Braking", "Braking_Loop"}


def test_avatar_disjoint_split_matches_the_training_code():
    pytest.importorskip("torch")
    from dual2pose.experiments.revision.common import unity_action
    from dual2pose.experiments.revision.run_fusion_variants import avatar_action_roles

    main = _load("unity_folds.json")["folds"]["0"]
    order = main["train"] + main["val"] + main["test"]  # the caches are concatenated in this order
    split = _load("unity_avatar_disjoint.json")
    roles = avatar_action_roles(order)
    assert roles == split["action_roles"]

    def subset(avatar, role):
        return [s for s in order if s.startswith(avatar + "/") and roles[unity_action(s)] == role]

    for seen, unseen in (("female", "male"), ("male", "female")):
        part = split["splits"][f"train_{seen}"]
        assert part["train"] == subset(seen, "train") and part["val"] == subset(seen, "val")
        assert part["test"] == {"unseen_body_unseen_action": subset(unseen, "test"),
                                "unseen_body_seen_action": subset(unseen, "train"),
                                "seen_body_unseen_action": subset(seen, "test")}
        fitted = {_action(s) for s in part["train"] + part["val"]}
        assert not fitted & {_action(s) for s in part["test"]["unseen_body_unseen_action"]}
        assert part["entries"] == {"train": 6 * 16110, "val": 2 * 16110, "unseen_body_unseen_action": 4 * 16110,
                                   "unseen_body_seen_action": 6 * 16110, "seen_body_unseen_action": 4 * 16110}


def test_ski_split_follows_the_dataset_partition():
    tool, split = _tool(), _load("ski_ptz_pose.json")
    train, test = (list(tool.ski_entries(split, name)) for name in ("train", "test"))
    assert (len(train), len(test)) == (150, 30) == (split["entries"]["train"], split["entries"]["test"])
    assert {e[0] for e in train} == {0, 1, 2, 3, 4} and {e[0] for e in test} == {5}
    assert not {e[1] for e in train} & {e[1] for e in test}
    for run in split["train"] + split["test"]:
        assert run["camera_pairs"] == [list(pair) for pair in combinations(range(6), 2)]
    protocol = split["validation_skier_protocol"]
    counts = {name: sum(e[0] in protocol[f"{name}_subjects"] for e in train + test)
              for name in ("train", "val", "test")}
    assert counts == protocol["entries"] == {"train": 120, "val": 30, "test": 30}


def test_ski_frames_follow_the_split_order():
    tool, split, frames = _tool(), _load("ski_ptz_pose.json"), _load("ski_ptz_pose_frames.json")
    for name, usable_range in (("train", (59, 151)), ("test", (117, 147))):
        rows = frames[name]
        assert [tuple(row[:4]) for row in rows] == list(tool.ski_entries(split, name))
        assert (min(row[4] for row in rows), max(row[4] for row in rows)) == usable_range
        for *_, usable, sampled in rows:
            assert len(sampled) == 30 and all(b > a for a, b in zip(sampled, sampled[1:]))
            assert sampled[-1] - sampled[0] + 1 >= usable


def test_ski_expansion_reproduces_the_recorded_index():
    tool = _tool()
    assert tool.emit(tool.ski_index_text()) == _load("ski_ptz_pose.json")["index_sha256"]
    index = json.loads("".join(tool.ski_index_text("/data/ski")))
    assert (len(index["train"]), index["val"], len(index["test"])) == (150, [], 30)
    assert index["test"][0]["cam2_frames_dir"] == "/data/ski/data/test/seq_405/cam_01"


def test_unity_expansion_has_the_layout_of_the_index_writer(monkeypatch):
    # The full fold-0 file is 1.4 GB; `python tools/split_index.py check` verifies its hash.
    tool = _tool()
    small = {"cameras": ["capture_L0_A000", "capture_L0_A010", "capture_L1_A000"],
             "folds": {"0": {"train": ["female/A", "male/B"], "val": ["female/C"], "test": ["male/D"]}}}
    monkeypatch.setattr(tool, "load", lambda name: small)
    text = "".join(tool.unity_index_text(0, "/data/unity"))
    index = json.loads(text)
    assert text == json.dumps(index, ensure_ascii=False, indent=2)  # as written by cross_validation/main.py
    assert [len(index[name]) for name in ("train", "val", "test")] == [6, 3, 3]
    assert index["_metadata"] == {"strategy": "by_action", "fold_idx": 0, "num_train": 6, "num_val": 3,
                                  "num_test": 3, "total": 12}
    assert (index["val_actions"], index["test_actions"]) == (["C"], ["D"])
    first = index["train"][0]
    assert (first["cam1_id"], first["cam2_id"]) == ("capture_L0_A000", "capture_L0_A010")
    assert first["cam2_kpt2d_dirs"]["pole"] == "/data/unity/data_pole_ski/female/A/kpt2d/L0_A010/pole"
    assert first["sam3d_cam1_kpt3d_dir"] == (
        "/data/unity/sam3d_body_results/modalities_from_sam3d/female/A/kpt3d/capture_L0_A000")


def test_recorded_unity_index_hash_is_the_one_in_the_cache_manifests():
    recorded = _tool().recorded_hashes()
    assert set(recorded) == {"unity fold 0", "ski"}
    assert recorded["unity fold 0"] == ("6a9cdbdcdb9b9d61516b573d0e1236c7d46d33d7cceb9c63c65ba11a6d5cfde7", 0)
