# Competitive benchmark — first executable lane

The December 6 research plan separates native continuation from common-backbone
video generation and long-story persistent-world evaluation. This implementation
does not call a 32M latent predictor a Wan replacement.

## CPU retrieval diagnostic

    python -m brainsnn_video.competitive fixture --out /private/retrieval-fixture

24 authored development stories, 3 deterministic fixture seeds, 12 shots each.
The memory stores bounded past generated references keyed by disclosed scene and
focus tags, uses the latest matching observation, and validates content hashes.
Compare no memory, previous keyframe, scene-only retrieval and scene+focus
retrieval. Erase and wrong-donor controls measure reference selection. This
task is constructed to require matching the disclosed tags; success establishes
the retrieval contract, not learned visual understanding or model superiority.
The cluster bootstrap resamples stories. No real video generator is invoked.

## Native proprietary checkpoint track

Recover the original V4 weights and matching codec/data via EVOLUTION.md.
Prepare a fresh independent three-split case manifest. Then:

    python -m brainsnn_video.native_competitive --checkpoint /private/model.pt --sha256 ACTUAL_SHA256 --manifest /private/cases.json --horizon 32 --device cpu --out /private/native-001

Uses actual WaveField recurrent autoregression, copy-last and latent linear
extrapolation on held-out sources. The latent error, temporal-difference and
gradient metrics are not text-to-video scores. SSM and parameter-matched
attention controls, decoder quality, and independent source validation remain
outstanding. Do not reuse a revealed holdout to tune the model.

## Same Wan2.2 TI2V-5B backbone

Official code: https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff
Model: https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B

The pinned upstream configuration supports 1280x704, 24fps, 50-step UniPC,
shift=5, guidance=5; prompt expansion disabled, CPU text encoder, offload,
dtype conversion, single visible CUDA device. This is a cold-process-per-shot
implementation, not a published throughput reproduction. First prove 49-frame
smoke: one four-shot story, one seed, four arms = 16 planned renders.
The full 121-frame profile (24 stories x 12 shots x 3 seeds x 4 arms = 3456)
is expensive and must not be started until explicitly budgeted. No GPU dispatch
is provided; execute only under the owner's existing conductor and preflight.

    python -m brainsnn_video.competitive plan --profile smoke --out /private/wan-smoke.json
    python -m brainsnn_video.competitive snapshot --root /private/wan-weights --revision ACTUAL_UPSTREAM_MODEL_REVISION --out /private/wan-weights.json
    python -m brainsnn_video.competitive wan --plan /private/wan-smoke.json --checkout /private/Wan2.2 --weights /private/wan-weights --weight-manifest /private/wan-weights.json --out /private/wan-run-001 --execute-on-authorized-conductor

The exact upstream source commit and local file hashes are checked; the operator
attests the model revision corresponds to the downloaded snapshot. The wrapper
runs only the local official CLI; no prompt rewriting, network model download,
or hidden future context. Each arm sees the same current prompt and seed.
Previous/scene/Crumb arms condition through the supported single-image interface
using a decoded last frame from a prior successful render. A scene+focus tag
does not prove the generated video actually contains that object. This is
retrieval conditioning, not trained WaveField injection, semantic vision,
or 3D conditioning. A skipped/failed shot remains in the denominator.
Resource receipts report torch peak allocated/reserved memory, not board-wide
peak, and cold process load+generation. Record the actual hardware and preflight.

Use the existing arena for matched complete outputs after generation, excluding
identical first-shot duplicates from paired review only while retaining all
generation outcomes. Compare actual state, identity, location/revisit, motion,
quality and prompt adherence with independent reviewers. Require three reviewers
per pair and a story-cluster bootstrap for research conclusions. Do not relabel
fixture retrieval rates as visual accuracy. The current implementation does
not implement a VBench scorer or automatic perception judge.

## LongLive lane (not yet connected)

Official source pinned for the later adapter work:
https://github.com/NVlabs/LongLive/tree/d8cef331ea9375b3ec6d1de30e9317b950418021
Compare LongLive 2.0 built-in memory vs the same generator with Crumb references,
then Agentic LongLive on supported larger hardware. Preserve its native online
prompt protocol, freeze its generator/config/weights, score official
LongStory-Online final-only and use identical generator settings. A Wan
keyframe-conditioning result is not a LongLive attention-sink result.
A direct LongLive backend, WaveField conditioning bridge, BrainSNN geometry
injection, official VBench and real video quality results are outstanding.

## Verification follow-up

The CPU native benchmark now loads a small actual WaveField checkpoint trained
for eight adapter updates, evaluates a separate held-out fixture and compares
copy-last and linear extrapolation. That synthetic linear-motion task is chosen
to verify control arithmetic and model invocation, not to claim learned video
quality. The last-frame extractor is tested on a real two-colour MP4. Native
benchmark rejects sources consumed in a prior export's lineage and logs rollout
resources. The repeated authored retrieval templates are not a population
sample: their bootstrap interval is descriptive only. Full development
execution also requires --allow-full-development-budget in addition to the
existing conductor execution flag; it is not intended as a smoke test.
