# dual2pose.experiments

Experiment runners of the manuscript.

`revision/` holds the experiments added in the revision:

- non-learned references and trivial per-joint corrections;
- calibrated-DLT references and the DLT-residual MLP, and the fusion-network variants;
- the learned pose-only baselines over seeds;
- complete-stream loss with an input-validity check and single-view fallback;
- the frame-aligned Ski-PTZ-Pose dataset view and the cache scored against the dataset's own 3D annotations;
- the five-participant laboratory experiments;
- the seed summaries.

`pegasus/revision/` generates their cluster jobs.

The other modules include:

- the runners of the external methods (DeciWatch, STRIDE, MetaPose);
- the geometric DLT variants;
- the main-comparison training of the pose-only baselines;
- the gate/output-residual ablation;
- the front-end adaptation matrix and the 3-seed x 2-fold matrix;
- the dependency workflow (`run_dependency_workflow.py`, `workflow_*.py`) that runs these experiments into fresh output directories.

These runners use the batch-referenced first-frame construction through `dual2pose/eval/main_baseline_data.py` and are not part of the fixed training protocol. The training entry point of the proposed model is `dual2pose/train_unity.py`.

The STRIDE, DeciWatch and MetaPose runners take a seed; the revision runs them with seeds 0-4.
