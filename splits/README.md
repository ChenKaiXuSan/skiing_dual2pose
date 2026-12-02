# Fixed split indices

These files fix the training, validation and test partitions used in the paper. They list
sequences, runs and camera pairs only; they contain no file paths.

| File | Content | Entries (camera pairs) |
| --- | --- | --- |
| `unity_folds.json` | Unity main split (fold 0): 12 / 8 / 4 avatar-action sequences | 193,320 / 128,880 / 64,440 |
| `unity_avatar_disjoint.json` | Unity avatar-disjoint split, both training directions | see `entries` in the file |
| `ski_ptz_pose.json` | Ski-PTZ-Pose split predefined by the dataset, and the validation-skier control | 150 / 30, and 120 / 30 / 30 |
| `ski_ptz_pose_frames.json` | Frames used for every Ski-PTZ-Pose entry | 180 entries, 30 frames each |

## Unity

A sequence is one avatar performing one action, written `avatar/action`. Every sequence
contributes all 16,110 unordered pairs of its 180 cameras, in the order of
`itertools.combinations(cameras, 2)`; `cam1` is the left stream and `cam2` the right stream.

- **Main split.** `folds["0"]` of `unity_folds.json`. The partitions share no sequence. Both
  avatars appear in every partition, and two of the four test actions are performed by the
  other avatar in the training partition, so the split is neither avatar-disjoint nor strictly
  action-disjoint. `folds["1"]` is the second fold of the same generator and is not used in
  the paper.
- **Avatar-disjoint split.** `unity_avatar_disjoint.json` re-partitions the same 24 sequences
  by avatar and action. `train_female` trains and validates on the female avatar; its test
  sets are `unseen_body_unseen_action` (male avatar, test actions), `unseen_body_seen_action`
  (male avatar, training actions) and `seen_body_unseen_action` (female avatar, test actions).
  `train_male` is the mirror image. The roles are computed by `avatar_action_roles` in
  `dual2pose/experiments/revision/run_fusion_variants.py`.

Each entry is resampled to 30 frames at positions `round(linspace(0, frames - 1, 30))`;
`frames` in `unity_folds.json` gives the length of every sequence.

## Ski-PTZ-Pose

`ski_ptz_pose.json` lists the runs of the dataset's own split with their 15 camera pairs:
ten runs of skiers 0-4 for training and the two runs of skier 5 for testing. The
validation-skier control trains on skiers 0-3, selects the epoch on skier 4 and tests on
skier 5; it re-partitions the same entries by subject.

`ski_ptz_pose_frames.json` gives, for every entry, the number of usable frames (annotated in
both cameras, with a detection of the monocular estimator in both views) and the 30 dataset
frame identifiers sampled from them. Detector outputs must be paired with the annotations by
frame identifier, not by position in the sequence
(`dual2pose/experiments/revision/build_ski_aligned_root.py`).

## Index files for the loaders

The loaders read index files in which every entry also names its input directories.
`tools/split_index.py` writes them from the files above and needs only the standard library:

```bash
python tools/split_index.py expand unity --fold 0 \
    --output "$DUAL2POSE_UNITY_ROOT/index_mapping/use_layer_camera_filter_disabled/camera_pairs_by_action_folds/fold_00.json"
python tools/split_index.py expand ski \
    --output "$DUAL2POSE_SKI_ROOT/index_mapping/ski_pose_ptz_index_mapping.json"
python tools/split_index.py check
```

The paths inside the index files start with the root named by `index_path_rewrite_from` in
`configs/dual2pose.yaml`; the loaders replace it with the configured data root, so it does
not have to exist. With this default root the Unity fold 0 and Ski-PTZ-Pose index files are
byte-identical to the ones used for the paper. `check` compares their SHA-256 with
`index_sha256` in the split files, which is also the value stored in the pose-cache
manifests. `--root` writes another root into the paths and therefore changes the hash.
