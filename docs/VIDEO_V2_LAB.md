# BrainSNN Video V2: benchmark-first research lane

Additive experiment. Frozen 0.1.1 sources and known failures remain intact.
Inspired by [Heretic](https://github.com/p-e-w/heretic)'s separation of model
modifiers, configurable scorers, multi-objective search and reproducibility.
Heretic itself is archived, AGPL-3.0, and language-model-oriented. No Heretic
code, refusal suppression, model safety changes or dependency are included.

## Run the current implementation

Use an existing authorized Python environment with torch, numpy and ffmpeg/ffprobe.
No downloads or jobs are started by import. No new GPU controller is included.

    python -m unittest discover -s tests -p test_v2_lab.py -v
    python -m brainsnn_video.v2_lab tune --out runs/v2-calibration-001

The optimizer runs a fixed 8-configuration sweep over the real incumbent
ObservationMemory reference/latch settings, with 3 calibration and 3 disjoint
held-out fixture seeds, a 256 raw-frame hidden gap, seven nuisance conditions
(including small-occluder false events), and two event families. All three
objectives are minimized separately. A candidate cannot be selected with worse
calibration recall/false-presence or >5% MSE degradation. The selected config
and unchanged baseline (plus frozen-last control) are evaluated on held-out
fixtures only after selection is saved. Failure is a result; do not retune on
the same holdout. This is a hand-built RGB memory parameter optimization,
not weights training, not learned memory, and not a video quality benchmark.
The existing registered three-seed learned gate and erase/donor protocol remain
required. A future training campaign must compare WaveField, generic SSM and
bounded attention at equal budget, including actual state interventions.

## Rendered-video comparison

Create an input manifest using the example. Use owned/authorized renders from
the same prompt, starting reference, intended duration, frame cadence, and seed
where supported; record actual hardware, generation settings, immutable model
revision, wall time and peak VRAM in the upstream run log. Model/seed equivalence
and resource values are operator attestations, not verified by the harness.

    python -m brainsnn_video.v2_lab arena --manifest my-pairs.json --out runs/arena-001

This validates native size, average cadence, decoded frame counts, distinct
content hashes and measured resource fields, then computes full-cadence
low-resolution luma-change and near-static diagnostics. These are not motion
accuracy, identity, spatial fidelity, or photographic quality scores.
The lab creates neutral A/B copies of the original clips, a ballot template
and a private key/receipts. Share ONLY the blind directory and ballot template.
Container metadata may reveal model identity: use identically muxed and
metadata-sanitized inputs for genuinely blind review. Reviewers watch complete
clips, vote A/B/tie for overall, visual, motion, identity, geometry and prompt.
Use distinct reviewers and independent scenes. Preserve failed renders in
upstream logs; this prepare step rejects invalid or incomplete pairs, and a
partial output directory is not a complete arena.

    python -m brainsnn_video.v2_lab tally --key runs/arena-001/role-key.private.json --ballots reviewer1.json reviewer2.json --out runs/arena-001/tally.json

The tally is local preference, not public Elo; it reports ties as half wins.
No automatic promotion or claim of superiority.

## World conditioning contract

WorldMemory in world_conditioning.py accepts upstream observed tracked IDs,
XYZ metres, frame, confidence and reference IDs. It preserves a bounded scene
state and distinguishes observed-now from historical-unverified objects.
It rejects cross-scene queries, backwards time and capacity overflow. This
does not infer tracks, solve camera geometry or condition an existing generator.
Next integration: connect authorized BrainSNN observations and visibility masks
to a pinned LongLive/Wan/LTX adapter. Export reference selection, camera pose,
depth/geometry controls and a per-shot plan; keep actual model weights and
generation inside the existing owner-controlled GPU conductor.

## Ordered GPU gates (not run by this PR)

1. Reproduce unchanged open backbone on same 10s/30s/3min/5min cases.
2. Connect explicit reference memory and spatial conditioning; compare at
   matched budget with memory disabled, then with the incumbent baseline.
3. Only then try learned WaveField residual memory, SSM, or bounded attention
   with equal completed updates and >=3 initialization seeds, rollout training,
   held-out sources, erase/donor controls and frozen quality gates.
4. Independently review whole native clips; report failures, latency, peak VRAM,
   motion/detail, physical consistency, re-entry recall and blind votes.
5. No model promotion without independent quality evidence. No automatic
   public upload, weight modification or GPU execution.

The goal is a model-independent research harness, not a claim of an implemented
Agentic LongLive or production video foundation model.
