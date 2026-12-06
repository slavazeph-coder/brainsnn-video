"""Local video-to-case preparation using the original Crumb video preprocessing."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
from collections import Counter

import torch

from .checkpoint_lab import digest_ok, load_checkpoint, load_cases
from .evolution import prior_exclusions
from .v2_lab import fresh, read_json, sha256, write_json

SPLITS=("train","calibration","holdout")
ATOL=1e-5
RTOL=1e-5


def window(path, fps, height, width, count, segment):
    # The package's native model import sets the incumbent engine search path.
    from . import VideoPredictor  # noqa: F401
    from .engine.encode_videos import iter_segments
    it=iter_segments(path,fps,height,width,count,skip=segment)
    try:
        start,frames,actual_fps=next(it)
    except StopIteration:
        raise ValueError("source has no requested complete window") from None
    finally:
        it.close()
    if start!=segment*count or len(frames)!=count:
        raise ValueError("source is too short for the exact model window")
    if abs(actual_fps-fps)>1e-6:
        raise ValueError("source cadence below target; no duplicated-frame upsampling")
    if not torch.isfinite(frames).all() or frames.min()<0 or frames.max()>1:
        raise ValueError("invalid preprocessed RGB")
    return frames,start,float(actual_fps)


@torch.no_grad()
def causal_pack(codec, frames, context_steps, horizon):
    """Check actual codec prefix against full and two future-poisoned encodes.

    The predictor receives an independently encoded prefix. Targets are the
    corresponding continuation of the full encoding, never model inputs.
    This is a finite test on this exact window, not a proof for every video.
    """
    stride=codec.t_stride
    n_context=1+(context_steps-1)*stride
    expected=1+(context_steps+horizon-1)*stride
    if len(frames)!=expected:
        raise ValueError("wrong raw frame count for codec grid")
    prefix=codec.encode(frames[None,:n_context])[0].detach().cpu().float()
    full=codec.encode(frames[None])[0].detach().cpu().float()
    if len(prefix)!=context_steps or len(full)!=context_steps+horizon:
        raise ValueError("unexpected codec time grid")
    if not torch.isfinite(prefix).all() or not torch.isfinite(full).all():
        raise ValueError("nonfinite encoded latents")
    comparisons={}
    def check(name,value):
        if value.shape!=prefix.shape or not torch.isfinite(value).all():
            raise ValueError("invalid codec prefix")
        delta=float((prefix-value).abs().max())
        comparisons[name]=delta
        if not torch.allclose(prefix,value,atol=ATOL,rtol=RTOL):
            raise ValueError(f"future leakage or prefix-length dependence: {name} ({delta:.8g})")
    check("full_vs_prefix",full[:context_steps])
    for name in ("inverted_future","alternating_future"):
        poisoned=frames.clone()
        if name=="inverted_future":
            poisoned[n_context:]=1-poisoned[n_context:]
        else:
            poisoned[n_context:]=0
            poisoned[n_context::2]=1
        # Constant/symmetric inputs can make one intervention a no-op.
        if torch.equal(poisoned[n_context:],frames[n_context:]):
            poisoned[n_context:]=.37 if name=="inverted_future" else .73
        if torch.equal(poisoned[n_context:],frames[n_context:]):
            raise ValueError("future intervention did not change any pixel")
        encoded=codec.encode(poisoned[None])[0].detach().cpu().float()
        check(name,encoded[:context_steps])
    # Original encode_videos stores fp16 shards, later read as float32.
    ctx=prefix.half().float()
    future=full[context_steps:].half().float()
    if not torch.isfinite(ctx).all() or not torch.isfinite(future).all():
        raise ValueError("latent storage cast overflow")
    return ctx,future,{"raw_context_frames":n_context,"raw_future_frames":expected-n_context,
        "latent_context_steps":context_steps,"latent_future_steps":horizon,
        "prefix_max_abs_differences":comparisons,"atol":ATOL,"rtol":RTOL,
        "storage":"fp16-roundtrip-fp32, matching original shards"}


def validate_sources(doc, root, excluded):
    if doc.get("authorized") is not True or doc.get("independent_sources_attested") is not True:
        raise ValueError("explicit authorized/independent source attestation required")
    training=doc.get("training_source_sha256")
    if not isinstance(training,list) or not training or not all(digest_ok(x) for x in training):
        raise ValueError("recover original training source hashes first")
    if len(set(training))!=len(training):
        raise ValueError("duplicate original training hashes")
    seen=set(training)|set(excluded)
    ids=set()
    entries=[]
    for row in doc["sources"]:
        ident=row["id"]; split=row["split"]
        if not isinstance(ident,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",ident) or ident in ids:
            raise ValueError("invalid or duplicate case ID")
        if split not in SPLITS:
            raise ValueError("invalid source split")
        path=(root/row["path"]).resolve(strict=True)
        if not path.is_file() or path.suffix.lower() not in (".mp4",".mov",".mkv",".webm",".avi"):
            raise ValueError("local video file required")
        digest=sha256(path)
        if digest!=row.get("sha256") or digest in seen:
            raise ValueError("source hash mismatch, reuse, or training overlap")
        segment=row.get("segment",0)
        if type(segment) is not int or not 0<=segment<=30:
            raise ValueError("segment must be integer 0–30")
        seen.add(digest); ids.add(ident)
        entries.append((ident,split,path,digest,segment))
    counts=Counter(x[1] for x in entries)
    if any(not 3<=counts[s]<=24 for s in SPLITS):
        raise ValueError("need 3–24 independent video sources per split")
    return entries,training


def prepare(args):
    if not 4<=args.horizon<=128 or not math.isfinite(args.fps) or not 1<=args.fps<=60:
        raise ValueError("invalid horizon/cadence")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.set_num_threads(1)
    model,cfg=load_checkpoint(args.checkpoint,args.sha256,args.config)
    del model
    _,excluded=prior_exclusions(cfg)
    input_path=Path(args.sources).resolve(strict=True)
    doc=read_json(input_path)
    entries,training=validate_sources(doc,input_path.parent,excluded)
    latent=cfg["data_source"]=="latents"
    codec=None
    if latent:
        if not args.vae_path or not Path(args.vae_path).is_dir():
            raise ValueError("pinned local VAE directory required; no auto-download")
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
        from video_vae import VideoVAE
        meta=cfg.get("vae") or {}
        if meta.get("backend") not in ("ltx","wan"):
            raise ValueError("unsupported recorded VAE")
        codec=VideoVAE(meta["backend"],path=str(Path(args.vae_path).resolve()),device=args.device)
        if codec.fingerprint!=meta.get("fingerprint") or codec.channels!=cfg["in_ch"]:
            raise ValueError("original codec fingerprint/channels mismatch")
        height,width=cfg["grid"]*codec.s_stride,cfg["grid_w"]*codec.s_stride
        count=1+(cfg["frames"]+args.horizon-1)*codec.t_stride
    else:
        if args.vae_path:
            raise ValueError("RGB checkpoint must not use a VAE")
        height,width=cfg["grid"],cfg["grid_w"]
        count=cfg["frames"]+args.horizon
    if count*height*width*3*4>384*2**20:
        raise ValueError("raw window exceeds 384 MiB input budget; use shorter horizon")
    out=fresh(args.out)
    write_json(out/"preparation.json",{"checkpoint_sha256":args.sha256,
        "input_manifest_sha256":sha256(input_path),"preparation_source_sha256":sha256(__file__),
        "preprocess":"incumbent encode_videos.iter_segments: timestamp selection, bilinear cover/center crop",
        "height":height,"width":width,"raw_frames":count,"fps":args.fps,"device":args.device,
        "torch":torch.__version__,"codec":codec.describe() if codec else None,
        "source_independence_operator_attested":True})
    rows=[]
    for ident,split,path,digest,segment in entries:
        frames,start,fps=window(path,args.fps,height,width,count,segment)
        if codec:
            ctx,future,receipt=causal_pack(codec,frames,cfg["frames"],args.horizon)
        else:
            ctx=frames[:cfg["frames"]].clone()
            future=frames[cfg["frames"]:].clone()
            receipt={"raw_context_frames":len(ctx),"raw_future_frames":len(future),
                     "prefix":"direct RGB split; no temporal encoder"}
        expected_shape=(cfg["in_ch"],cfg["grid"],cfg["grid_w"])
        if tuple(ctx.shape)!=(cfg["frames"],*expected_shape) or tuple(future.shape)!=(args.horizon,*expected_shape):
            raise ValueError("case shape does not match checkpoint")
        if sha256(path)!=digest:
            raise ValueError("source changed during preparation")
        case=out/f"{ident}.pt"
        torch.save({"context":ctx,"future":future},case)
        rows.append({"id":ident,"split":split,"source_sha256":digest,"path":case.name,
                     "sha256":sha256(case),"start_frame":start,"fps":fps})
        write_json(out/f"{ident}.receipt.json",{"id":ident,"split":split,
            "source_sha256":digest,"case_sha256":rows[-1]["sha256"],"start_frame":start,
            "fps":fps,**receipt})
    result={"authorized":True,"prefix_causality_attested":True,
            "space":"normalized_latents" if codec else "rgb",
            "vae_fingerprint":codec.fingerprint if codec else None,
            "training_source_sha256":training,"cases":rows,
            "preparation_sha256":sha256(out/"preparation.json"),
            "scope":"finite per-window causal check; not general encoder certification"}
    # Validate the exact output schema before publishing the completion manifest.
    temp=out/"cases.pending.json"
    write_json(temp,result)
    load_cases(temp,cfg,args.horizon,splits=SPLITS,excluded_sources=excluded)
    temp.rename(out/"cases.json")
    return {"manifest":str(out/"cases.json"),"cases":len(rows),"space":result["space"],
            "actual_gpu_training":False,"quality_claim":False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","sha256","sources","out"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--config")
    p.add_argument("--vae-path")
    p.add_argument("--fps",type=float,required=True)
    p.add_argument("--horizon",type=int,default=32)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    import json
    print(json.dumps(prepare(p.parse_args(argv)),indent=2))


if __name__=="__main__":
    main()
