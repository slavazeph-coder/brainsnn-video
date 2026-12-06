# End-to-end competitive benchmark runbook

No historical weights or GPU host access are included. Run only through the
owner's existing authorized conductor. Do not commit private weights, videos,
geometry, hashes of customer data or reviewer keys. A passing CPU workflow
does not imply a GPU quality win.

## Native checkpoint

Recover and inventory with EVOLUTION.md. Evaluate untouched original and
separately exported research candidate on disjoint authorized sources with
native_competitive, then decode and review. Match source windows and actual
representation. Do not compare latent MSE to Wan or LongLive leaderboard
scores. SSM/attention matched training and long-horizon native quality remain
research tasks, not measured results.

## Wan and LongLive

COMPETITIVE.md describes the pinned Wan runner. LongLive 2.0 uses its
official inference.py and local Wan base snapshot with a separately hashed
trusted merged LongLive checkpoint, pinned code d8cef331ea9375b3ec6d1de30e9317b950418021.
FP8 is default, eager (compile off); BF16 optional. Upstream published FPS
used larger accelerators and excludes decoding. Single 4090 feasibility must
be measured, not inferred. Use a dedicated environment with pinned upstream
dependencies. Upstream trusted checkpoints may be loaded by its own pickle
code: use verified vendor artifacts only.

    python -m brainsnn_video.longlive_backend --checkout /private/LongLive --wan-weights /private/wan --wan-manifest /private/wan.json --generator /private/longlive.pt --generator-sha ACTUAL_SHA256 --mode native --out /private/ll-native --execute-on-authorized-conductor

Native mode uses all four captions in one continuous 64-latent inference,
expected 253 raw frames. It is an offline native multi-shot baseline; the
prompt encoder can see all captions in advance. Do not pool its frame counts,
future context or resources with per-shot online arms.

For an actual verified merged I2V-compatible checkpoint, add
--mode online --verified-i2v-checkpoint and use a fresh output directory.
Same 16 planned per-shot calls as Wan smoke, each LongLive 61 frames. The
operator must verify both T2V and I2V support of that checkpoint; no claim that
a public T2V-only artifact supports I2V. Online generation restarts the official
pipeline and conditions from selected past frames; it does not patch native KV
memory. Compare only matched arms within one backend; cross-backbone quality
requires separately matched durations/settings and source-independent review.

## WaveField/geometry bridge

The proprietary predictor now supplies a candidate image through a real Wan
I2V call, without injecting incompatible LTX latents into Wan:

    python -m brainsnn_video.reference_bridge prepare --video /private/observed.mp4 --video-sha256 ACTUAL_SHA256 --checkpoint /private/model_wave.pt --sha256 ACTUAL_SHA256 --vae-path /private/pinned-ltx --out /private/refs
    python -m brainsnn_video.reference_bridge probe-wan --references /private/refs --checkout /private/Wan2.2 --weights /private/wan --weight-manifest /private/wan.json --prompt "Continue the same observed scene" --out /private/ref-probe --execute-on-authorized-conductor

The first command needs a complete, authorized previously observed clip at
24 fps with sufficient context (e.g. 121 raw frames for 16 LTX steps).
For RGB omit the VAE. It emits observed image, codec-persistence and actual
WaveField-predicted images, all resized identically. Codec arms decode the
same observed context plus either a copied or predicted final latent.
No future frame is used. The forecast is not a prompt-conditioned model;
it contributes a reference to the separate pretrained renderer.
All I2V arms use identical prompt, random seed and generation settings.
Use multiple independently sourced clips in a frozen final test; one probe
is a diagnostic, not a competitive quality win.

Optional --geometry SPEC.json accepts authorized same-scene observed
colored points, not target geometry. SPEC records points file SHA256,
query_frame, world_to_camera 4x4 rigid transform and intrinsics [fx,fy,cx,cy]
at 1280x704. NPZ has xyz in metres [N,3], rgb [N,3] in [0,1],
confidence [N], observed_at [N]. Reject future points, low confidence,
invalid pose and <15% raster coverage. Uses z-buffered nearest visible
points, unknown pixels black with separate mask/depth receipt. The actual
BrainSNN export adapter and camera calibration must be provided by the host;
this is a geometry-derived RGB conditioning bridge, not a native trained
geometry control network. Geometry adds information: disclose separately.

## Independent quality

    python -m brainsnn_video.story_quality stage --root /private/wan-run --out /private/review --baseline scene_only --candidate crumb

Share only blind directory and ballot, not private-key.json or original
logs; review metadata for model identity leaks. At least three independent
reviewers watch every shot in each complete story. Fill reviewer_id and each
dimension A/B/tie. Then tally --key /private/review/private-key.json
--ballots r1.json r2.json r3.json --out /private/review/result.json.
Report failure-penalized planned-story preference separately from conditional
complete-pair preference; both-failed pairs are not ties or wins. Bootstrap
is descriptive for authored development stories, not population inference.
Do not use a development score to claim public leaderboard rank.

    python -m brainsnn_video.story_quality stage-vbench --root /private/wan-run --out /private/vbench
    python -m brainsnn_video.story_quality vbench-plan --stage-root /private/vbench --checkout /private/VBench --out /private/vbench/commands.json

Use pinned VBench official custom-input evaluate.py and verified local
evaluation weights. Commands cover six supported visual dimensions. They
are not VBench standard prompt results; report failures excluded from
matched-success metrics. VBench 2.0 and official LongStory-Online scoring,
full production-scale evaluation, multi-seed real GPU comparisons and
learned cross-backbone latent injection still require separate qualification.

## Final host preflight and receipt audit

Run qualification preflight with original checkpoint SHA256, local VAE directory,
pinned Wan checkout and weight manifest, pinned LongLive checkout and generator
SHA256, output workdir and disk budget. This is read-only static validation, not
an assurance the models fit GPU memory. See python -m brainsnn_video.qualification
preflight --help. After each generation run:

    python -m brainsnn_video.qualification audit --root /private/wan-run --out /private/audit.json

This checks all planned receipts, counts, output hashes, native shapes, failure
rates, end-to-end timing and available per-process GPU memory measurements. It
never awards a quality win. Optional adaptive checkpoint search uses pinned
Optuna 4.2.1 and --adaptive-trials 8 (up to 64) to perform calibration-only
seeded multi-objective TPE over the existing reversible weight modifiers. The
same holdout and exact restoration gates apply; only calibration guides search.
Do not reuse a revealed holdout or an old replay recipe after changing lab code.
