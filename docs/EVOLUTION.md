# Crumb Evolution Engine — checkpoint recovery and adapter training

This experimental layer continues training from an original WaveField final
model export. It is not a new foundation model. No controller is installed and
no GPU job is dispatched by this repository.

## 1. Recover and inventory

On the owner-authorized host, using its existing Python environment:

    python -m brainsnn_video.evolution inventory --root /workspace/slava/exp/wavefield_video --out /private/inventory.json

The inventory hashes local model_*.pt exports and their matching result JSON
without deserializing weights. It records the known historical W16 soft seed-1
MD5 when that filename is found. Presence does not prove compatibility or
visual quality. Prioritize the actual-video latent checkpoints and V4 if present;
never substitute synthetic W16 scores for real-video performance. The original
checkpoint, exact result metadata, VAE fingerprint and original training source
hashes must be recovered. No private weights or source media belong in Git.

## 2. Prepare independent data

Use the checkpoint lab case format, with **three distinct splits**: train,
calibration, holdout. At least three independent source videos per split,
none from original training. Each case must be separately verified and encoded
in the exact trained representation. Preserve causal-prefix/future-poison
receipts. Repeated crops, resizes and filenames are not independent sources.
The training manifest is an operator attestation; the loader validates file
and tensor hashes, split separation and shape, not visual independence.
The previous checkpoint lab documentation describes the precise tensor format.
For iterative rounds, all consumed source hashes of prior research exports
are excluded from every new split. Do not reuse a rejected round's holdout;
its scores have already been seen.

## 3. Fit

    python -m brainsnn_video.evolution fit --checkpoint /private/model_wave.pt --sha256 ACTUAL_SHA256 --manifest /private/three-split-cases.json --out /private/evolution-001 --steps 32 --rollout-steps 4 --horizon 32 --rank 2 --lr .001 --device cpu

Use --device cuda only via the owner's sole existing conductor and its
preflight. The training budget is bounded; actual VRAM and runtime remain
unmeasured on the original V4 GPU model. Do not assume the whole job fits.

Two arms, three initialization seeds each, matched optimizer-update counts:
a zero-initialized low-rank residual on the existing head, and the same
adapter plus trainable native temporal damping/half-life parameters.
All other base parameters stay frozen. Earlier observed context warms the
state with no gradient; the last observed frame and generated feedback are
differentiated for the bounded training rollout. Targets enter loss only.
The loss combines forecast, motion-difference, spatial-gradient and late
error in the original RGB or latent representation. Matched updates do not
imply matched compute. No decoded-video loss or preference training is claimed.

Selection requires all three completed seeds for an arm, >=2/3 seed passes,
and aggregate calibration improvement under the checkpoint lab's fixed
thresholds. A non-best passing seed is selected to reduce luck. Only that
candidate and the original are measured on holdout. It must improve forecast
MSE >=2%, avoid >2% regression in motion/late/detail error, beat frozen-frame
persistence and avoid >5% per-source MSE regression. Preserve all failures.
Private trial checkpoint files and receipts are written locally. A failing
result is valid and no candidate is promoted.

Add --export-passing to produce a separately named, strict-reload-verified
research-candidate.pt only after forecast gates pass. Its config includes
parent checkpoint SHA256, consumed sources and recipe receipts; old weights
are never overwritten. This is NOT production approval, human preference or
decoded quality. The original checkpoint lab can consume the exported
standard WaveField model on a fresh disjoint corpus. For actual visual
validation, generate paired clips with a pinned decoder and review whole
outputs blind; use the arena with measured resource values.

## Evidence scope

CPU tests use small randomly initialized WaveField fixtures and real gradient
updates; they do not certify the recovered checkpoints. Real weights,
causal video corpus, full decoder verification, GPU run and independent
human review remain required. No model weights, media, or blind keys are
included in this PR.

## 4. Build cases directly from original videos

Copy and complete examples/evolution_sources.json in private storage; include at
least three actual source videos in each split, full original source hashes,
authorization and an independence attestation. Hash every new source file
beforehand. The same source cannot be used twice even at different segments.

    python -m brainsnn_video.prepare_evolution --checkpoint /private/model_wave.pt --sha256 ACTUAL_SHA256 --sources /private/sources.json --vae-path /private/pinned-ltx-vae --fps 24 --horizon 32 --device cpu --out /private/cases-001

Omit --vae-path for RGB. This calls the incumbent timestamp sampling and
bilinear cover/center crop code, requires exact model-grid dimensions and
cadence, checks the local codec fingerprint, and uses independent prefix
encoding. For every latent case, it compares the observed prefix to a full
encode and two altered-future encodes. Failure blocks the completion manifest.
The fp16 storage roundtrip matches historical training shards. Finite-window
poisoning is not a general causality proof; source diversity is attested, not
established by hashes. The decoder, real VAE on actual video, GPU fit and
quality remain unverified until run on the authorized host. The prepared
cases.json feeds evolution fit directly. Keep all receipts and private media
outside Git.
