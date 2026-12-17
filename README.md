# Post-Estimation Fusion of Uncalibrated Dual-View 3D Pose Streams

Post-estimation fusion of uncalibrated dual-view 3D pose streams, with per-frame body coordinates, joint-wise gating between two aligned candidates, a residual correction, and an input-validity check with single-view fallback for lost streams.

This repository is the public source release. The default branch, `access-major-revision`, holds the code of the revised manuscript: the original model and baselines plus the controls, five-seed runs and laboratory experiments added in the revision. `master` keeps the code at the state of the original submission. Earlier development history is not part of this repository. Each experiment must record its exact frozen code and checkpoint hashes rather than relying on a moving branch name.

## Final experimental protocol

- Canonicalize each input stream and target independently for every frame. The orthonormal body frame preserves scale and bone lengths while removing global orientation and translation.
- Score the predicted output directly against the canonical target on the common 13 joints. Do not fit, recenter or recanonicalize predictions for the primary metric.
- Report position errors in **mm**. PA-MPJPE is an auxiliary alignment metric; acceleration is **mm per sampled-frame squared**.
- The benchmark comparisons and ablations of the revised manuscript use five training seeds on fixed partitions; the seed statistics do not capture variability across independent recordings. The laboratory experiment uses leave-one-participant-out training over five participants, also with five seeds.
- The controlled robustness, synchronization, matched-corruption, N-view and front-end experiments use one fixed Unity checkpoint (seed 42); the DLT-residual MLP of the matched-corruption experiment is also a single seed-42 run. Their clean scores therefore differ from the five-seed means.
- Independently trained ablations and adapted models retain their own checkpoint identities.
- Ski-PTZ-Pose is scored against the dataset's own 3D annotations.

The results are reported in the manuscript; this README does not repeat them. The final numerical and checkpoint registry is preserved separately from the public code checkout and is available upon reasonable request. It records full-precision results and provenance.

## Install and check

Python 3.11 is the tested release environment. Start in a new environment:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
# CPU checks; use a compatible torch/torchvision CUDA build for GPU training.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r tests/requirements.txt
python -m pytest -q
python -m build
```

The wheel and source distribution include the Hydra YAML and model configuration groups. Optional raw-image frontends and the TensorFlow MetaPose environment are installed separately.

## Data and training

The code consumes prepared 3D pose streams; it does not include private datasets or model weights. The Unity dataset, selected checkpoints, derived laboratory poses/reference/synchronization information and evaluation outputs are available from the corresponding author upon reasonable request. Ski-PTZ-Pose is available from its provider. The 3D pose streams estimated from the author-collected recordings, the videos of the laboratory and author-collected recordings with faces pixelated, and a description of the recording setup are available on request; unpixelated videos are not shared. Contact: chenkaixusan@gmail.com.

Set the dataset roots before running:

```bash
export DUAL2POSE_UNITY_ROOT=/your/data/skiing_unity_dataset
export DUAL2POSE_SKI_ROOT=/your/data/Ski-PosePTZ-CameraDataset-png
export DUAL2POSE_POCKET3_ROOT=/your/data/skiing_pocket3_20261012
export DUAL2POSE_RAW_ROOT=/your/data
python -m dual2pose.train_unity
python -m dual2pose.train_ski_poseptz --help
python -m dual2pose.pocket3.evaluate --help   # walking session of one participant
```

The experiments added in the revision are in `dual2pose/experiments/revision/`, and `pegasus/revision/` generates their cluster jobs. The five-participant laboratory experiment reads the laboratory recording from `DUAL2POSE_LAB1204_ROOT`:

```bash
export DUAL2POSE_LAB1204_ROOT=/your/data/skiing_lab_20261204
python -m dual2pose.pocket3.lab_multisubject --help                     # pairing, reference and usable frames
python -m dual2pose.experiments.revision.evaluate_lab_frozen --help     # frozen benchmark models
python -m dual2pose.experiments.revision.run_lab_variants --help        # leave-one-participant-out training and controls
python -m dual2pose.experiments.revision.summarize_lab --help           # tables of the manuscript
```

The fixed splits of the paper are in [`splits/`](splits/README.md): the main Unity split, the avatar-disjoint Unity split, the Ski-PTZ-Pose split with its validation-skier control, and the frames used for every Ski-PTZ-Pose entry. `python tools/split_index.py expand ...` writes the index files that the loaders read, and `python tools/split_index.py check` verifies them against the recorded hashes. Generating a different split does not reproduce the paper. Unity has two sequence-level folds, with the reported results using fold 0; its partitions share no avatar-action sequence, but both avatars appear in every partition. Preserve the recorded Unity evaluation batch size (256). Active loaders reject untagged and first-frame checkpoints instead of treating them as per-frame results.

Full reproduction also requires the separately preserved data contracts, external baseline revisions, final run manifests and immutable experiment archives. Request these materials together with the data and checkpoints. The Pegasus recipes in `pegasus/runtime/` prepare job plans for the base experiments without private log manifests, and `pegasus/revision/` generates the jobs of the revision experiments; neither replaces the recorded run manifests. Preparing a plan never submits GPU jobs.

## Repository layout

- `dual2pose/`: model, canonicalization, training, evaluation and baseline adapters.
- `dual2pose/experiments/revision/`: controls, five-seed runs, stream-loss evaluation with the input-validity check and single-view fallback, and laboratory experiments of the revised manuscript.
- `configs/`: packaged Hydra configuration and model groups.
- `cross_validation/`: index generation and split support.
- `splits/`: fixed split indices of the paper, without file paths.
- `pegasus/`: NQSV orchestration, run manifests and versioned base recipes; `pegasus/revision/` generates the jobs of the revision experiments.
- `tests/`: CPU regression and distribution tests.
- `tools/split_index.py`: expands `splits/` into the index files read by the loaders.
- `tools/export_source.py`: allowlisted, history-free core source exporter.

Manuscripts, supporting documentation, the Unity projects and the SAM 3D Body front end are maintained separately and are not part of this repository. Of the Unity projects, only the capture script written for this work is included (`unity/*/Assets/Scripts/OneCameraCaptureFrame.cs`).

## Release boundary

```bash
python tools/export_source.py --output /absolute/new/dual-view-pose-source.tar.gz
```

The exporter refuses existing output paths and includes a SHA-256 manifest. It excludes Git history, manuscripts, Unity assets, vendored SAM3D frontend code, private results, datasets and weights. This produces a core source archive, not a complete experiment archive.

This repository contains the project's own source only. Manuscripts, the Unity character and animation assets, the SAM 3D Body front end, results, datasets and weights are not included. The Unity assets are third-party material that the authors are not permitted to redistribute; the rendered Unity dataset is available from the corresponding author upon reasonable request.

No fresh full-GPU replication is implied by the CPU tests or packaging checks. Reproduce published numbers using the exact recorded inputs, selected checkpoints, configurations and frozen source hashes.

## License and citation

This project's core code uses [Apache-2.0](LICENSE). External software, model weights, datasets and Unity assets retain their own terms; see [third-party boundaries](THIRD_PARTY.md). The root license covers the code in this repository only.

The manuscript, *Post-Estimation Fusion of Uncalibrated Dual-View 3D Pose Streams*, has been submitted to IEEE Access. Publication identifiers will be added when available; submission does not imply acceptance or publication.
