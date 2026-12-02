# Third-party material boundaries

The root Apache-2.0 license covers the code in this repository. It does not extend to the external material that the experiments use, none of which is redistributed here.

- SAM 3D Body: the monocular front end is not included. The upstream source, gated model weights, MHR assets and detector dependencies have their own terms; obtain them from the upstream project. The scripts under `pegasus/` and `dual2pose/eval/` that call `SAM3Dbody` expect it as a local package.
- Unity projects: the character meshes, textures and animations are third-party assets that the authors are not permitted to redistribute, and they are not included. Only the capture script written for this work is included (`unity/*/Assets/Scripts/OneCameraCaptureFrame.cs`). The rendered Unity dataset is available from the corresponding author upon reasonable request.
- STRIDE, DeciWatch and MetaPose: externally downloaded repositories and weights are not included. Preserve their licenses and use the pinned revisions: STRIDE `84200692c8a445972b59afefee687c552aabe082`, DeciWatch `5afe2d67005441e2785a8d374d31a91f046a0da6`, google-research/MetaPose `08a8d6736475776f42ffac23b2c13111a28e5795`.
- Ski-PTZ-Pose and author-collected data: datasets are not redistributed with this code. Obtain Ski-PTZ-Pose from its provider and request the permitted derived research data and checkpoints from the corresponding author. Raw author-collected videos are not shared; a description of the recording setup is available on request.
