# Checkpoint-first Video V2 research

This builds on the original trained Crumb WaveField models, not a replacement
architecture. The new lab is separate from the frozen 0.1.1 engine.
Heretic's modular modifiers, independent scorers, search and reset contract
inspired this implementation. It is original MIT-project code; it does not
import Heretic, copy AGPL code, remove safeguards or modify language models.
The search is a bounded deterministic sweep, not Heretic's TPE implementation.

## Recover the original models

Historical artifacts (not present in this checkout) are recorded in
[XioAISolutions/crumb-format](https://github.com/XioAISolutions/crumb-format/tree/main/experiments/wavefield_video).
On the authorized GPU host, check /workspace/slava/exp/wavefield_video/
and inventory runs_latent2, runs_latent3, larger latent smoke/full runs and
runs_long_horizon. Do not delete or replace old checkpoints. Verify historical
MD5 where recorded, then independently compute SHA256 and preserve the matching
result JSON and original source/version. Prefer a final model_*.pt export
with embedded config; resume checkpoints with optimizer state are not supported.
Examples: model_wave_W_soft_s1.pt (MD5 70d6c0f3e52ce5da1d1aad69d9282848);
the V4 32.18M-param actual-video result used dim=512, 12 layers, 16 heads and
128-channel 8x14 LTX latents. Recover its actual matching export and hash;
the historical receipt does not establish the filename or present accessibility.

    sha256sum /authorized/path/model_wave.pt

## Candidate corpus

Use separately encoded, causally verified observed prefixes and future targets
from independently authorized sources. Prepare at least three distinct source
videos for calibration and three for holdout, none from training. Record actual
source SHA256, original training-source hashes, codec fingerprint, preparation
receipt, exact model context length and equal target horizon. Each case is a
local torch.save dictionary with exactly two finite float tensors:
context [T,C,H,W] and future [R,C,H,W]. They must share the model's representation
and shape. For LTX/Wan, supply normalized latents from the exact pinned VAE.
Verify temporal encoder causality using poisoned future-frame tests before
attesting the prefix; source independence and encoder checks are operator
attestations, not automatically established by this loader. For pixel models,
supply native model-grid RGB in [0,1]. A copy or crop of the same video does not
make a new source. Do not use the old two-video corpus as independent validation.
The example manifest is intentionally incomplete and cannot run as-is.

## Run

    python -m unittest discover -s tests -p test_checkpoint_lab.py -v
    python -m brainsnn_video.checkpoint_lab --checkpoint /authorized/path/model_wave.pt --sha256 ACTUAL_SHA256 --manifest /authorized/path/cases.json --horizon 32 --device cpu --out runs/checkpoint-lab-001

Optional --config points to the matching result JSON if embedded config is
unavailable. Conflicting embedded metadata, unknown architecture, wrong VAE,
wrong file hashes and duplicate source/tensor content are refused. The initial
implementation supports native causal residual dispersion WaveField only,
including rectangular latent grids and half-life/softplus poles. SSM and fused
architectures are not modified. Run --device cuda only through the owner's
existing GPU conductor with recorded preflight; no automatic dispatch.

## Search mechanics

Each trial changes an existing tensor, evaluates the same observed prefixes with
autoregressive self-feedback, then restores the original state in finally.
The original file SHA256 and model-state digest are verified. Search covers
residual head gain, early/middle/late mixing-output gain, temporal pole shifts,
and rank-1/up-to-rank-3 projection of the video output head. The projection basis
is fit from high- versus low-forecast-error head input activations on calibration
clips only; it is a hypothesis about video degradation, not causal proof and
not a reproduction of Heretic ARA. Each trial is individually logged; nonfinite
outputs are failures. Scores include integrated rollout error, late-horizon
error, error in frame-to-frame changes, and spatial gradient error. For latent
models these are latent scores, not decoded motion, detail or visual quality.

The preregistered selection requires >=2% aggregate calibration MSE improvement
and <=2% regression on other objectives. After selection is frozen, compare the
one selected configuration and unmodified checkpoint on held-out sources only;
require the same aggregate gates, beating frozen persistence and <=5% MSE
regression for every held-out source. A rejected/no-change result is valid.
No automatic weight export or promotion. The receipt contains the candidate
parameters, state digest and calibration basis, but byte-identical recreation
requires the original checkpoint and matched environment.

## Next evidence boundary

A forecast pass is not a video model win. Recreate the selected candidate on the
authorized host, decode full held-out trajectories with the pinned VAE (verify
decoder receptive field/seams), then use the existing v2_lab arena to compare
complete native clips independently. Report time, VRAM, first visual collapse,
identity, geometry, prompt adherence and motion. Still outstanding: actual
GPU checkpoint recovery, decoded evaluation, external generation backbones,
training a learned spatial memory adapter, and independent reviewer votes.

## Reproduce and render the selected model

After a completed search that selects a distinct candidate, use the same source,
checkpoint, configuration, manifest, PyTorch version and device:

    python -m brainsnn_video.checkpoint_replay --checkpoint /authorized/path/model_wave.pt --sha256 ACTUAL_SHA256 --manifest /authorized/path/cases.json --search-dir runs/checkpoint-lab-001 --vae-path /authorized/path/pinned-ltx-vae --fps 24 --device cpu --out runs/replay-001

Omit --vae-path for a pixel checkpoint. The replay verifies the selected recipe,
activation-basis hash and reconstructed candidate weight digest before prediction.
The VAE must exist locally and its fingerprint must match; streaming decoding
uses the measured temporal receptive field with history and lookahead. It
writes all held-out predicted future frames to baseline.mp4 and candidate.mp4,
plus a separately labeled reference.mp4 reconstructed from target latents.
This is a continuation/reconstruction task, not a text-conditioned generator.
It records exact frame counts, hashes, timings and allocated GPU memory if CUDA
is explicitly chosen. A rejected forecast candidate may be rendered for diagnosis,
not promoted. No distinct candidate means replay refuses rather than fabricating
an A/B comparison. No weights are exported or overwritten. Actual real VAE
replay, decoder equivalence/seam checks and independent quality review remain
unrun. Submit paired clips to v2_lab arena with accurate metadata and measured
resource values; do not present the reconstructed reference as the raw source.
