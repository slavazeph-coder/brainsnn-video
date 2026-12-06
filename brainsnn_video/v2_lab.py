"""Additive, offline Video V2 lab; does not mutate frozen models or launch GPU jobs."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import time

CALIBRATION = (741101, 741102, 741103)
HOLDOUT = (742101, 742102, 742103)
CONDITIONS = ("clean", "brightness_step", "subpixel_half", "subpixel_write",
              "late_half_occlusion", "static_noevent", "small_occluder_static")
FAMILIES = ("chromatic", "achromatic")
DIMENSIONS = ("overall", "visual", "motion", "identity", "geometry", "prompt")
OBJECTIVES = ("recall_loss", "false_presence", "full_mse")


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fresh(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def mean(xs):
    xs = list(xs)
    if not xs or not all(math.isfinite(x) for x in xs):
        raise ValueError("missing/nonfinite scores")
    return sum(xs) / len(xs)


def pareto(rows):
    """All objectives minimized. No scalar hides a regression."""
    def dominates(a, b):
        return all(a[k] <= b[k] for k in OBJECTIVES) and any(
            a[k] < b[k] for k in OBJECTIVES)
    if any(not all(math.isfinite(r[k]) for k in OBJECTIVES) for r in rows):
        raise ValueError("nonfinite objective")
    return [b for b in rows if not any(dominates(a, b) for a in rows)]


def choose(rows, baseline):
    # Frozen calibration guardrails; no access to held-out rows.
    eligible = [r for r in rows if r["full_mse"] <= baseline["full_mse"] * 1.05
                and r["false_presence"] <= baseline["false_presence"]
                and r["recall_loss"] <= baseline["recall_loss"]]
    if not eligible:
        return baseline
    return min(pareto(eligible), key=lambda r: (
        r["recall_loss"], r["false_presence"], r["full_mse"],
        r["name"] != "baseline", r["name"]))


def summarize(rows):
    positive = [r for r in rows if r["event_scored"]]
    negative = [r for r in rows if not r["event_present"]]
    return {"recall_loss": 1 - mean(r["joint_hit"] for r in positive),
            "false_presence": mean(float(r["false_presence"]) for r in negative),
            "full_mse": mean(r["full_mse"] for r in rows),
            "n_cases": len(rows), "n_positive": len(positive),
            "n_negative": len(negative),
            "wall_seconds": sum(r["wall_seconds"] for r in rows)}


def configs():
    from .engine.observation_memory_v2.observation import ObservationConfig
    base = ObservationConfig(allow_vertical=False)
    yield "baseline", base
    for threshold, fraction in itertools.product((.035, .055, .08, .11), (.12, .25)):
        cfg = replace(base, innovation_threshold=threshold, max_change_fraction=fraction)
        if cfg != base:
            yield f"innovation-{threshold}-fraction-{fraction}", cfg


def cases(seeds):
    from .engine.observation_memory_v2.protocol import make_case
    for seed, condition, family in itertools.product(seeds, CONDITIONS, FAMILIES):
        yield seed, condition, family, make_case(seed, condition, family, gap=256)


def evaluate(cfg, seeds, arm):
    import torch
    from .engine.observation_memory_v2.observation import ObservationMemory
    from .engine.observation_memory_v2.protocol import score, score_memory
    rows = []
    with torch.no_grad():
        for seed, condition, family, case in cases(seeds):
            start = time.monotonic()
            frames = case["frames"]
            if arm == "frozen_last":
                pred = ref = frames[-1].clone()
            else:
                memory = ObservationMemory(cfg)
                for frame in frames:
                    memory.step(frame)
                pred = memory.forecast()["rgb"]
                ref = memory.forecast(use_latch=False)["rgb"]
            pixel = score(pred, case)
            component = score_memory(pred, ref, case)
            if not pixel["finite"] or not component["memory_delta_finite"]:
                raise ValueError(f"nonfinite prediction: {arm}/{seed}/{condition}/{family}")
            rows.append({"seed": seed, "condition": condition, "family": family,
                         "event_scored": component["event_scored"],
                         "event_present": component["event_present"],
                         "joint_hit": component["memory_delta_joint_hit"],
                         "false_presence": component["memory_delta_false_presence"],
                         "full_mse": pixel["full_mse"],
                         "full_joint_hit": pixel["joint_hit"],
                         "full_false_presence": pixel["false_presence"],
                         "wall_seconds": time.monotonic() - start})
    return rows


def tune(out):
    """Deterministic grid search inspired by modifier/scorer optimizers."""
    import torch
    torch.set_num_threads(1)
    out = fresh(out)
    candidates = list(configs())
    engine = Path(__file__).parent / "engine" / "observation_memory_v2"
    prereg = {"scope": "synthetic observed RGB recall; no learned or cinematic claim",
              "calibration_seeds": CALIBRATION, "holdout_seeds": HOLDOUT,
              "raw_gap": 256, "conditions": CONDITIONS, "families": FAMILIES,
              "objectives_minimize": OBJECTIVES,
              "selection": "calibration only; <=5% MSE regression, no recall or false-presence regression",
              "holdout_gate": "strict recall improvement, no increase in false presence, <=5% MSE regression",
              "configs": {n: asdict(c) for n, c in candidates},
              "source_hashes": {p.name: sha256(p) for p in
                                [Path(__file__), engine/"observation.py", engine/"protocol.py"]},
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "platform": platform.platform(), "device": "cpu", "threads": 1}}
    write_json(out/"preregistration.json", prereg)
    summaries = []
    for name, cfg in candidates:
        rows = evaluate(cfg, CALIBRATION, name)
        write_json(out/f"calibration-{name}.json", rows)
        summaries.append({"name": name, **summarize(rows)})
    baseline = summaries[0]
    selected = choose(summaries, baseline)
    write_json(out/"selection.json", {"selected": selected, "pareto": pareto(summaries),
                                     "all": summaries, "weights_modified": False})
    # Evaluate only the frozen selection and baseline on held-out data.
    cfgs = dict(candidates)
    hold = {}
    for name in dict.fromkeys(("baseline", selected["name"], "frozen_last")):
        rows = evaluate(cfgs.get(name, candidates[0][1]), HOLDOUT, name)
        write_json(out/f"holdout-{name}.json", rows)
        hold[name] = summarize(rows)
    a, b = hold[selected["name"]], hold["baseline"]
    passed = (selected["name"] != "baseline" and a["recall_loss"] < b["recall_loss"]
              and a["false_presence"] <= b["false_presence"]
              and a["full_mse"] <= b["full_mse"] * 1.05)
    result = {"selection": selected["name"], "holdout": hold,
              "synthetic_candidate_gate": passed, "weights_modified": False,
              "promotion": False, "scope": prereg["scope"]}
    write_json(out/"result.json", result)
    return result


def positive_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a measured positive finite number")
    return value


def inspect_clip(path):
    """Native metadata and full-cadence low-resolution diagnostics, not quality."""
    import numpy as np
    path = Path(path)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
         "-show_format", "-of", "json", str(path)], check=True, capture_output=True,
        text=True, timeout=30).stdout)
    if len(probe["streams"]) != 1:
        raise ValueError("missing video stream")
    stream = probe["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    fps = Fraction(stream["avg_frame_rate"])
    duration = float(stream.get("duration") or probe["format"]["duration"])
    if not (0 < fps <= 60 and 0 < duration <= 310 and width >= 96 and height >= 54):
        raise ValueError("unsupported clip dimensions, cadence or duration")
    # Bound decoded bytes; preserve cadence, not just sampled keyframes.
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
         "-vf", "scale=96:54,format=gray", "-fps_mode", "passthrough",
         "-frames:v", "18601", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
        check=True, capture_output=True, timeout=600).stdout
    stride = 96 * 54
    if len(raw) % stride or not 2 <= len(raw)//stride <= 18600:
        raise ValueError("incomplete or excessive frame decode")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, stride)
    expected = round(float(fps) * duration)
    if abs(len(frames) - expected) > max(2, expected * .01):
        raise ValueError("decoded frame count disagrees with cadence/duration")
    diffs = [float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) / 255
             for a, b in zip(frames[1:], frames[:-1])]
    return {"sha256": sha256(path), "width": width, "height": height,
            "fps": str(fps), "duration": duration, "frames": len(frames),
            "mean_luma_change": mean(diffs),
            "near_static_fraction": mean(float(x < 1/255) for x in diffs),
            "diagnostic_scope": "96x54 grayscale frame differences; not intended motion or quality"}


def prepare_arena(manifest, out):
    """Score matched rendered outputs and prepare independent blinded A/B review."""
    manifest = Path(manifest).resolve()
    data = read_json(manifest)
    pairs = data["pairs"]
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("nonempty pairs required")
    out = fresh(out)
    write_json(out/"preregistration.json", {"manifest_sha256": sha256(manifest),
               "dimensions": DIMENSIONS, "diagnostics_not_quality": True,
               "resource_measurements": "operator supplied, not independently verified"})
    seen, source_seeds, hashes, key, sheet, receipts = set(), set(), set(), {}, [], []
    for pair in pairs:
        ident = pair["id"]
        if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ident) or ident in seen:
            raise ValueError("unique safe pair id required")
        seen.add(ident)
        if not isinstance(pair["prompt"], str) or not pair["prompt"].strip():
            raise ValueError("nonempty prompt required")
        if not isinstance(pair["source_id"], str) or not pair["source_id"].strip():
            raise ValueError("nonempty source_id required")
        if isinstance(pair["seed"], bool) or not isinstance(pair["seed"], int):
            raise ValueError("integer seed required")
        src_seed = (pair["source_id"], pair["seed"])
        if src_seed in source_seeds:
            raise ValueError("duplicate source/seed pair")
        source_seeds.add(src_seed)
        arms, paths = {}, {}
        for arm in ("baseline", "candidate"):
            row = pair[arm]
            path = (manifest.parent / row["path"]).resolve()
            if path.suffix.lower() not in (".mp4", ".mov", ".mkv", ".webm"):
                raise ValueError("supported local video files only")
            for k in ("model", "revision"):
                if not isinstance(row[k], str) or not row[k].strip():
                    raise ValueError(f"{arm}: model and immutable revision required")
            positive_number(row["wall_seconds"], "wall_seconds")
            positive_number(row["peak_vram_mib"], "peak_vram_mib")
            arms[arm] = {**inspect_clip(path), **{k: row[k] for k in
                         ("model", "revision", "wall_seconds", "peak_vram_mib")}}
            if arms[arm]["sha256"] in hashes:
                raise ValueError("duplicate video bytes across arms or cases")
            hashes.add(arms[arm]["sha256"])
            paths[arm] = path
        a, b = arms["baseline"], arms["candidate"]
        if any(a[k] != b[k] for k in ("width", "height", "fps", "frames")):
            raise ValueError(f"{ident}: native resolution/cadence/frame count mismatch")
        order = ["baseline", "candidate"]
        random.SystemRandom().shuffle(order)
        key[ident] = dict(zip(("A", "B"), order))
        folder = out/"blind"/ident
        folder.mkdir(parents=True)
        clips = {}
        for side, arm in key[ident].items():
            dest = folder/(side + paths[arm].suffix.lower())
            shutil.copyfile(paths[arm], dest)
            if sha256(dest) != arms[arm]["sha256"]:
                raise ValueError("source changed while copying")
            clips[side] = str(dest.relative_to(out))
        sheet.append({"id": ident, "prompt": pair["prompt"], "clips": clips,
                      "votes": {d: None for d in DIMENSIONS}})
        receipts.append({"id": ident, "source_id": pair["source_id"], "seed": pair["seed"],
                         "prompt": pair["prompt"], "arms": arms})
    write_json(out/"receipts.private.json", receipts)
    private = out/"role-key.private.json"
    # Do not distribute this key or receipts to reviewers.
    import os
    fd = os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(key, f, indent=2, sort_keys=True)
    write_json(out/"ballot.json", {"reviewer": "", "pairs": sheet})
    return {"pairs": len(pairs), "review_pending": True, "output": str(out)}


def tally(key, ballots):
    if not key:
        raise ValueError("no cases")
    for mapping in key.values():
        if set(mapping) != {"A", "B"} or set(mapping.values()) != {"baseline", "candidate"}:
            raise ValueError("invalid role key")
    reviewers, totals = set(), {d: {"candidate": 0, "baseline": 0, "tie": 0} for d in DIMENSIONS}
    for ballot in ballots:
        reviewer = ballot["reviewer"]
        if not isinstance(reviewer, str) or not reviewer.strip() or reviewer in reviewers:
            raise ValueError("unique nonempty reviewer IDs required")
        reviewers.add(reviewer)
        rows = ballot["pairs"]
        if len(rows) != len(key) or {r["id"] for r in rows} != set(key):
            raise ValueError("every ballot must cover all pairs exactly once")
        for row in rows:
            if set(row["votes"]) != set(DIMENSIONS):
                raise ValueError("missing rubric dimension")
            for dim, vote in row["votes"].items():
                if vote not in ("A", "B", "tie"):
                    raise ValueError("incomplete/invalid vote")
                role = "tie" if vote == "tie" else key[row["id"]][vote]
                totals[dim][role] += 1
    if not reviewers:
        raise ValueError("no ballots")
    n = len(key) * len(reviewers)
    return {"pairs": len(key), "reviewers": len(reviewers), "votes_per_dimension": n,
            "dimensions": {d: {**v, "candidate_preference":
                               (v["candidate"] + .5*v["tie"])/n} for d, v in totals.items()},
            "promotion": False, "scope": "local supplied blind ballots, not public Arena Elo",
            "independence_note": "reviewer IDs and independence are operator attestations"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("tune"); t.add_argument("--out", required=True)
    a = sub.add_parser("arena"); a.add_argument("--manifest", required=True); a.add_argument("--out", required=True)
    r = sub.add_parser("tally"); r.add_argument("--key", required=True); r.add_argument("--ballots", nargs="+", required=True); r.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "tune":
        result = tune(args.out)
    elif args.command == "arena":
        result = prepare_arena(args.manifest, args.out)
    else:
        result = tally(read_json(args.key), [read_json(p) for p in args.ballots])
        write_json(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
