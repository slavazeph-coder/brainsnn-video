"""Video-specific, reversible checkpoint experiments. Local files only; no auto-promotion."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import time

import torch

from .v2_lab import fresh, read_json, sha256, write_json

OBJECTIVES = ("rollout_mse", "motion_error", "late_mse", "detail_error")
ARCH = ("dim", "layers", "heads", "frames", "grid", "grid_w", "in_ch", "kind",
        "causal", "residual", "kernel_version", "linear_pad", "time_pos", "gate",
        "local_fuse", "pole_param", "hl_min", "hl_max", "write_gate", "clean_write",
        "fuse", "q_mix", "quat_color", "data_source")
REQUIRED = ("dim", "layers", "heads", "frames", "grid", "kind", "causal",
            "residual", "kernel_version", "linear_pad", "time_pos", "data_source")


def digest_ok(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verified(path, expected):
    path = Path(path).resolve()
    if not digest_ok(expected) or sha256(path) != expected:
        raise ValueError(f"file SHA256 mismatch: {path.name}")
    return path


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        data = tensor.detach().cpu().contiguous()
        h.update(json.dumps([name, str(data.dtype), list(data.shape)]).encode())
        h.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_checkpoint(path, expected, config_path=None):
    """Rebuild the exact existing wave architecture, including rectangular VAE grids."""
    path = verified(path, expected)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
        raise ValueError("expected original weights-only {'state': ...} model export")
    state = saved["state"]
    if not state or any(not isinstance(v, torch.Tensor) or not torch.isfinite(v).all()
                        for v in state.values()):
        raise ValueError("invalid/nonfinite state")
    embedded = saved.get("config")
    cfg = read_json(config_path) if config_path else embedded
    if not isinstance(cfg, dict) or any(k not in cfg for k in REQUIRED):
        raise ValueError("exact model config required; use the matching result JSON")
    if isinstance(embedded, dict):
        for k in ARCH:
            if k in embedded and k in cfg and embedded[k] != cfg[k]:
                raise ValueError(f"config conflicts with embedded {k}")
        if embedded.get("vae") and cfg.get("vae") != embedded["vae"]:
            raise ValueError("embedded VAE metadata differs")
    cfg = {**(embedded if isinstance(embedded, dict) else {}), **cfg}
    for key in ("dim", "layers", "heads", "frames", "grid"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"invalid {key}")
    cfg.setdefault("grid_w", cfg["grid"])
    cfg.setdefault("in_ch", 3)
    for key in ("grid_w", "in_ch"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"invalid {key}")
    if (cfg["kind"] != "wave" or cfg["causal"] is not True
            or cfg["residual"] is not True or cfg["kernel_version"] != "dispersion"
            or cfg["linear_pad"] is not True or cfg["time_pos"] not in ("none", "table")
            or cfg.get("gate", False) or cfg.get("local_fuse", False)
            or cfg.get("fuse", "none") != "none" or cfg.get("q_mix", False)
            or cfg.get("quat_color", False)):
        raise ValueError("this lab supports only the native causal residual dispersion wave arm")
    if cfg["data_source"] not in ("latents", "balls", "waves", "occlusion"):
        raise ValueError("unsupported original data source")
    if cfg["data_source"] != "latents" and cfg["in_ch"] != 3:
        raise ValueError("pixel checkpoint must have three channels")
    for flag in ("gate", "local_fuse", "write_gate", "clean_write"):
        if flag in cfg and type(cfg[flag]) is not bool:
            raise ValueError(f"invalid flag {flag}")
    # Train_compare rounds FFN ratios; tensor dimensions are the authority.
    hidden, dim = state["blocks.0.ffn.fc1.weight"].shape
    if dim != cfg["dim"]:
        raise ValueError("FFN width mismatch")
    cfg["ffn_mult"] = hidden / dim
    pole = cfg.get("pole_param", "softplus")
    if pole not in ("softplus", "halflife"):
        raise ValueError("unsupported pole")
    if pole == "halflife" and not all(k in cfg for k in ("hl_min", "hl_max")):
        raise ValueError("exact half-life bounds required")
    from . import VideoPredictor
    model = VideoPredictor(cfg["dim"], cfg["layers"], cfg["heads"], cfg["frames"],
                           cfg["grid"], cfg["grid_w"], "wave", causal=True, residual=True,
                           ffn_mult=cfg["ffn_mult"], kernel_version="dispersion",
                           linear_pad=True, time_pos=cfg["time_pos"], pole_param=pole,
                           hl_min=cfg.get("hl_min", 2.), hl_max=cfg.get("hl_max", 4096.),
                           write_gate=cfg.get("write_gate", False),
                           clean_write=cfg.get("clean_write", False), in_ch=cfg["in_ch"])
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model, cfg


def load_cases(manifest, cfg, horizon, *, splits=("calibration", "holdout"), excluded_sources=()):
    """Separate observed prefix from scorer-only continuation; reject reused source hashes."""
    manifest = Path(manifest).resolve()
    doc = read_json(manifest)
    if doc.get("authorized") is not True or doc.get("prefix_causality_attested") is not True:
        raise ValueError("authorized source and causal-prefix attestation required")
    train = doc.get("training_source_sha256")
    if not isinstance(train, list) or not train or not all(digest_ok(x) for x in train):
        raise ValueError("document original training sources (hashes)")
    if len(set(train)) != len(train):
        raise ValueError("duplicate training hashes")
    latent = cfg["data_source"] == "latents"
    fp = (cfg.get("vae") or {}).get("fingerprint")
    if latent and (not fp or doc.get("vae_fingerprint") != fp):
        raise ValueError("VAE fingerprint mismatch or missing")
    if not latent and doc.get("vae_fingerprint") is not None:
        raise ValueError("pixel experiment should not declare a VAE")
    if doc.get("space") != ("normalized_latents" if latent else "rgb"):
        raise ValueError("representation mismatch")
    if not splits or len(set(splits)) != len(splits) or not all(digest_ok(x) for x in excluded_sources):
        raise ValueError("invalid split or exclusion list")
    source_hashes, tensor_hashes, ids = set(train) | set(excluded_sources), set(), set()
    cases = {split: [] for split in splits}
    shape = (cfg["in_ch"], cfg["grid"], cfg["grid_w"])
    for row in doc["cases"]:
        split, ident, source = row["split"], row["id"], row["source_sha256"]
        if (split not in cases or not isinstance(ident, str) or
                not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ident) or ident in ids
                or not digest_ok(source) or source in source_hashes):
            raise ValueError("duplicate source/ID, invalid split, or training overlap")
        ids.add(ident)
        source_hashes.add(source)
        path = verified(manifest.parent / row["path"], row["sha256"])
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or set(data) != {"context", "future"}:
            raise ValueError("case must contain only context/future tensors")
        context, target = data["context"], data["future"]
        for x in (context, target):
            if (not isinstance(x, torch.Tensor) or x.ndim != 4 or tuple(x.shape[1:]) != shape
                    or not x.is_floating_point() or not torch.isfinite(x).all()):
                raise ValueError("invalid case tensor; expected [T,C,H,W] finite")
            if not latent and (x.min() < 0 or x.max() > 1):
                raise ValueError("RGB outside [0,1]")
        if len(context) != cfg["frames"] or len(target) != horizon:
            raise ValueError("all cases need exact context/horizon")
        for x in (context, target):
            digest = hashlib.sha256(x.float().contiguous().numpy().tobytes()).hexdigest()
            if digest in tensor_hashes:
                raise ValueError("duplicate tensor content across cases/prefixes")
            tensor_hashes.add(digest)
        cases[split].append({"id": ident, "source_sha256": source, "file_sha256": row["sha256"],
                             "context": context.float(), "future": target.float()})
    if any(not 3 <= len(v) <= 24 for v in cases.values()):
        raise ValueError("require 3–24 independent source cases per split")
    return cases, doc


def rollout(model, context, horizon, pixel=False, activations=False):
    """Prediction loop sees only observed prefix and its own predictions."""
    dev = next(model.parameters()).device
    recorded = []
    hook = None
    if activations:
        def record(_module, inputs):
            recorded.append(inputs[0].detach().float().reshape(-1, inputs[0].shape[-1]).mean(0).cpu())
        hook = model.head.register_forward_pre_hook(record)
    try:
        with torch.no_grad():
            ctx = context.unsqueeze(0).to(dev)
            st = model.stream_init(1, dev)
            for t in range(ctx.shape[1]):
                nxt, st = model.stream_step(ctx[:, t], st, t)
                if pixel:
                    nxt = nxt.clamp(0, 1)
            outputs = []
            for k in range(horizon):
                if not torch.isfinite(nxt).all():
                    raise FloatingPointError("nonfinite autoregressive output")
                outputs.append(nxt[0].detach().cpu())
                if k + 1 < horizon:
                    nxt, st = model.stream_step(nxt, st, ctx.shape[1] + k)
                    if pixel:
                        nxt = nxt.clamp(0, 1)
        return torch.stack(outputs), torch.stack(recorded[-horizon:]) if activations else None
    finally:
        if hook is not None:
            hook.remove()


def scores(pred, target, last):
    """Multi-objective paired forecast errors. Latent errors are not visual preference."""
    if pred.shape != target.shape or not torch.isfinite(pred).all():
        raise FloatingPointError("invalid forecast")
    err = (pred-target).square().flatten(1).mean(1)
    previous = last.unsqueeze(0)
    pd = torch.diff(torch.cat([previous, pred]), dim=0)
    td = torch.diff(torch.cat([previous, target]), dim=0)
    motion = float((pd-td).square().mean())
    # Spatial gradients; prevent blur from winning on MSE alone.
    detail = sum(float((torch.diff(pred, dim=d)-torch.diff(target, dim=d)).square().mean())
                 for d in (-1,-2) if pred.shape[d] > 1)
    out = {"rollout_mse": float(err.mean()), "late_mse": float(err[-max(1,len(err)//4):].mean()),
           "motion_error": motion, "detail_error": detail,
           "predicted_motion": float(pd.square().mean()), "target_motion": float(td.square().mean()),
           "error_curve": err.tolist()}
    if not all(math.isfinite(out[k]) for k in (*OBJECTIVES, "predicted_motion", "target_motion")):
        raise FloatingPointError("nonfinite metrics")
    return out


def measure(model, cases, horizon, pixel, capture=False):
    rows, contrasts = [], []
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    for case in cases:
        start = time.monotonic()
        pred, acts = rollout(model, case["context"], horizon, pixel, capture)
        target, last = case["future"], case["context"][-1]
        metric = scores(pred, target, last)
        frozen = scores(last.expand_as(target), target, last)
        if capture:
            # Pair high- and low-error activations inside each calibration clip.
            # This direction is a hypothesis, not a causal diagnosis.
            order = torch.tensor(metric["error_curve"]).argsort()
            k = max(1,horizon//4)
            contrasts.append(acts[order[-k:]].mean(0)-acts[order[:k]].mean(0))
        rows.append({"id":case["id"], "source_sha256":case["source_sha256"],
                     **metric, "frozen_mse":frozen["rollout_mse"],
                     "wall_seconds":time.monotonic()-start})
    aggregate = {k:sum(r[k] for r in rows)/len(rows) for k in (*OBJECTIVES,"frozen_mse",
                "predicted_motion","target_motion")}
    aggregate["peak_vram_mib"] = (torch.cuda.max_memory_allocated(device)/2**20
                                   if device.type == "cuda" else None)
    aggregate["wall_seconds"] = sum(r["wall_seconds"] for r in rows)
    return aggregate, rows, contrasts


def basis_from_contrasts(contrasts, rank):
    if not contrasts:
        return None
    matrix = torch.stack(contrasts).float()
    if not torch.isfinite(matrix).all() or matrix.norm() < 1e-8:
        return None
    _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    keep = min(rank, int((singular > singular.max()*1e-5).sum()))
    return vh[:keep].T.contiguous() if keep else None


def variants(model, basis):
    """Bounded deterministic search; each candidate is independently reversible."""
    yield {"kind":"baseline"}
    for factor in (.75, .9, 1.1, 1.25):
        yield {"kind":"residual_gain","factor":factor}
    for band in ("early","middle","late"):
        for factor in (.85,1.15):
            yield {"kind":"mix_gain","band":band,"factor":factor}
        for shift in (-.15,.15):
            yield {"kind":"pole_shift","band":band,"shift":shift}
    if basis is not None:
        for rank in sorted({1, basis.shape[1]}):
            for strength in (.1,.25,.5):
                yield {"kind":"contrast_projection","rank":rank,"strength":strength}


def layer_ids(n, band):
    lo, hi = {"early":(0,(n+2)//3),"middle":(n//3,(2*n+2)//3),
              "late":(2*n//3,n)}[band]
    return range(lo,hi)


@contextmanager
def modify(model, params, basis=None):
    """Patch existing weights, always restore exact tensor bytes even after failure."""
    touched = []
    def set_(p, value):
        if not torch.isfinite(value).all():
            raise FloatingPointError("nonfinite weight edit")
        touched.append((p,p.detach().clone()))
        p.copy_(value)
    try:
        with torch.no_grad():
            kind = params["kind"]
            if kind == "residual_gain":
                for p in (model.head.weight,model.head.bias):
                    if p is not None:
                        set_(p,p*params["factor"])
            elif kind in ("mix_gain","pole_shift"):
                for i in layer_ids(len(model.blocks),params["band"]):
                    mix = model.blocks[i].mix
                    if kind == "mix_gain":
                        for p in (mix.po.weight,mix.po.bias):
                            if p is not None:
                                set_(p,p*params["factor"])
                    else:
                        p = mix.hl_raw if mix.pole_param == "halflife" else mix.a0
                        set_(p,p+params["shift"])
            elif kind == "contrast_projection":
                if basis is None:
                    raise ValueError("no calibrated basis")
                w = model.head.weight
                u = basis[:,:params["rank"]].to(w)
                set_(w,w-params["strength"]*((w@u)@u.T))
            elif kind != "baseline":
                raise ValueError("unknown modifier")
        yield
    finally:
        with torch.no_grad():
            for p,original in reversed(touched):
                p.copy_(original)


def eligible(candidate, baseline):
    # Require actual MSE improvement; other objectives may degrade at most 2%.
    return (candidate["rollout_mse"] <= baseline["rollout_mse"]*.98
            and all(candidate[k] <= baseline[k]*1.02 + 1e-10 for k in OBJECTIVES[1:]))


def frontier(rows):
    def dominates(a,b):
        return all(a["metrics"][k]<=b["metrics"][k] for k in OBJECTIVES) and any(
            a["metrics"][k]<b["metrics"][k] for k in OBJECTIVES)
    return [a for a in rows if not any(dominates(b,a) for b in rows)]


def run(args):
    if not 4 <= args.horizon <= 128:
        raise ValueError("horizon 4–128 steps; latent steps are not raw frames")
    model,cfg = load_checkpoint(args.checkpoint,args.sha256,args.config)
    if cfg["frames"]>64 or cfg["grid"]*cfg["grid_w"]>4096:
        raise ValueError("bounded lab supports <=64 context and <=4096 spatial cells")
    cases,doc = load_cases(args.manifest,cfg,args.horizon)
    if args.device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; no silent CPU fallback")
    torch.set_num_threads(1)
    model.to(args.device,dtype=torch.float32)
    pixel = cfg["data_source"]!="latents"
    original=state_hash(model)
    out=fresh(args.out)
    prereg={"checkpoint_sha256":args.sha256,"initial_state_sha256":original,
            "config":cfg,"manifest_sha256":sha256(args.manifest),
            "source_sha256":sha256(__file__),"engine_sha256":sha256(Path(__file__).parent/"engine"/"wfvideo.py"),
            "horizon_steps":args.horizon,"space":doc["space"],"case_ids":{k:[r["id"] for r in v] for k,v in cases.items()},
            "objectives_minimize":OBJECTIVES,"thresholds":{"mse_improvement":.02,"other_regression_max":.02},
            "device":args.device,"torch":torch.__version__,"python":platform.python_version(),
            "platform":platform.platform(),"training_source_and_causality_attested_not_independently_verified":True,
            "actual_gpu_training":False,"scope":"paired autoregressive forecast; not text-to-video or human quality"}
    write_json(out/"preregistration.json",prereg)
    base,rows,contrasts=measure(model,cases["calibration"],args.horizon,pixel,True)
    write_json(out/"calibration-baseline.json",{"metrics":base,"cases":rows})
    basis=basis_from_contrasts(contrasts,3)
    if basis is not None:
        torch.save({"basis":basis},out/"contrast-basis.pt")
    adaptive=getattr(args,"adaptive_trials",0)
    if adaptive and not 8<=adaptive<=64:
        raise ValueError("adaptive trial budget must be 8–64")
    if adaptive:
        from .adaptive_search import AdaptiveSearch
        search=AdaptiveSearch(adaptive,basis)
        plan=[{"kind":"baseline"}]
        write_json(out/"plan.json",{"method":"Optuna seeded multivariate TPE","trials":adaptive,
                                   "objectives":OBJECTIVES,"seed":20261206})
        trial_iterator=range(1,adaptive+1)
    else:
        plan=list(variants(model,basis))
        write_json(out/"plan.json",plan)
        trial_iterator=range(1,len(plan))
    trials=[{"index":0,"params":plan[0],"metrics":base}]
    failed=[]
    for idx in trial_iterator:
        ticket=None
        if adaptive:
            ticket,params=search.ask()
        else:
            params=plan[idx]
        try:
            with modify(model,params,basis):
                metrics,rows,_=measure(model,cases["calibration"],args.horizon,pixel)
            trial={"index":idx,"params":params,"metrics":metrics}
            trials.append(trial)
            if adaptive:search.tell(ticket,[metrics[k] for k in OBJECTIVES])
            write_json(out/f"trial-{idx:03d}.json",{**trial,"cases":rows})
        except (FloatingPointError,torch.cuda.OutOfMemoryError) as e:
            failed.append({"index":idx,"params":params,"failure":str(e)})
            if adaptive:search.fail(ticket)
            write_json(out/f"trial-{idx:03d}.json",failed[-1])
        finally:
            if state_hash(model)!=original:
                raise RuntimeError("original model not restored")
    feasible=[t for t in trials[1:] if eligible(t["metrics"],base)]
    selected=min(feasible,key=lambda t:(t["metrics"]["rollout_mse"],t["index"])) if feasible else trials[0]
    write_json(out/"selection.json",{"selected":selected,"pareto":frontier(trials),"failures":failed,
                                   "selection_split":"calibration_only"})
    hb,hrows,_=measure(model,cases["holdout"],args.horizon,pixel)
    write_json(out/"holdout-baseline.json",{"metrics":hb,"cases":hrows})
    if selected["index"]:
        with modify(model,selected["params"],basis):
            hc,crows,_=measure(model,cases["holdout"],args.horizon,pixel)
            candidate_hash=state_hash(model)
        write_json(out/"holdout-candidate.json",{"metrics":hc,"cases":crows})
        # Require beating persistence too, and no individual source >5% MSE regression.
        robust=all(c["id"]==b["id"] and c["rollout_mse"]<=1.05*b["rollout_mse"]+1e-10
                   for c,b in zip(crows,hrows))
        passed=eligible(hc,hb) and hc["rollout_mse"]<hc["frozen_mse"] and robust
    else:
        hc=hb
        candidate_hash=original
        passed=False
    if state_hash(model)!=original or sha256(args.checkpoint)!=args.sha256:
        raise RuntimeError("source weights changed")
    result={"candidate":selected,"holdout_baseline":hb,"holdout_candidate":hc,
            "forecast_gate_pass":passed,"candidate_state_sha256":candidate_hash,
            "original_restored":True,"exported_weights":False,"promotion":False,
            "basis_sha256":sha256(out/"contrast-basis.pt") if basis is not None else None,
            "selection_sha256":sha256(out/"selection.json"),
            "preregistration_sha256":sha256(out/"preregistration.json"),
            "decoded_video_gate_pass":False,"human_quality_gate_pass":False,
            "scope":prereg["scope"]}
    write_json(out/"result.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--config")
    p.add_argument("--manifest",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--horizon",type=int,default=32)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--adaptive-trials",type=int,default=0,help="Optional seeded TPE search; 8–64 trials")
    print(json.dumps(run(p.parse_args(argv)),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
