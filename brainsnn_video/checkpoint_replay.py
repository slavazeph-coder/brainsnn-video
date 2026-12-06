"""Reproduce a frozen selected video candidate and render complete held-out futures."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch

from .checkpoint_lab import load_checkpoint, load_cases, modify, rollout, state_hash, verified
from .v2_lab import fresh, read_json, sha256, write_json


def restore_recipe(model, run_dir, checkpoint, manifest, cfg, device):
    run_dir=Path(run_dir)
    receipt=read_json(run_dir/"result.json")
    prereg=read_json(verified(run_dir/"preregistration.json",receipt["preregistration_sha256"]))
    selection=read_json(verified(run_dir/"selection.json",receipt["selection_sha256"]))
    if (prereg["checkpoint_sha256"]!=sha256(checkpoint) or
            prereg["manifest_sha256"]!=sha256(manifest) or prereg["config"]!=cfg or
            prereg["device"]!=device or prereg["torch"]!=torch.__version__):
        raise ValueError("recipe inputs, device, or PyTorch version differ")
    if (prereg["source_sha256"]!=sha256(Path(__file__).with_name("checkpoint_lab.py")) or
            prereg["engine_sha256"]!=sha256(Path(__file__).parent/"engine"/"wfvideo.py")):
        raise ValueError("lab or engine source differs")
    if state_hash(model)!=prereg["initial_state_sha256"] or selection["selected"]!=receipt["candidate"]:
        raise ValueError("original model or selected parameters differ")
    if not receipt["candidate"]["index"]:
        raise ValueError("search retained original baseline; no distinct candidate to replay")
    basis=None
    if receipt["basis_sha256"] is not None:
        path=verified(run_dir/"contrast-basis.pt",receipt["basis_sha256"])
        basis=torch.load(path,map_location="cpu",weights_only=True)["basis"]
        if basis.ndim!=2 or basis.shape[0]!=model.head.in_features or not 1<=basis.shape[1]<=3:
            raise ValueError("invalid stored basis")
        if not torch.isfinite(basis).all() or not torch.allclose(basis.T@basis,torch.eye(basis.shape[1]),atol=1e-5):
            raise ValueError("nonorthonormal basis")
    return receipt,prereg,basis


def pixel_chunks(context,prediction,codec=None,history=0,lookahead=0,chunk=4):
    if codec is None:
        for part in prediction.split(chunk):
            yield part
        return
    from video_vae import StreamDecoder
    decoder=StreamDecoder(codec,history,lookahead)
    decoder.seed(context.unsqueeze(0))
    for part in prediction.split(chunk):
        frames=decoder.push(part.unsqueeze(0))
        if frames is not None:
            yield frames[0]
    frames=decoder.flush()
    if frames is not None:
        yield frames[0]


def write_mp4(chunks,destination,fps,expected_frames):
    """Encode every emitted RGB frame with identical settings; no silent resize."""
    process=None
    count=0
    size=None
    try:
        for frames in chunks:
            if frames.ndim!=4 or frames.shape[1]!=3 or not torch.isfinite(frames).all():
                raise ValueError("invalid decoded frames")
            h,w=frames.shape[-2:]
            if not h%2==0 or not w%2==0:
                raise ValueError("H/W must be even for yuv420p")
            if process is None:
                size=(w,h)
                process=subprocess.Popen(["ffmpeg","-nostdin","-v","error","-n",
                    "-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(fps),
                    "-i","pipe:0","-map_metadata","-1","-an","-c:v","libx264","-crf","18",
                    "-pix_fmt","yuv420p",str(destination)],stdin=subprocess.PIPE)
            elif size!=(w,h):
                raise ValueError("decoder changed native shape")
            rgb=(frames.clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).contiguous()
            process.stdin.write(rgb.numpy().tobytes())
            count+=len(frames)
        if process is None or count!=expected_frames:
            raise ValueError(f"decoded frame count mismatch: {count} != {expected_frames}")
        process.stdin.close()
        if process.wait(timeout=120):
            raise RuntimeError("ffmpeg encode failed")
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
    return {"frames":count,"width":size[0],"height":size[1],"fps":fps,"sha256":sha256(destination)}


def run(args):
    if not 1<=args.fps<=60:
        raise ValueError("fps must match source cadence and be 1–60")
    torch.set_num_threads(1)
    if args.device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    model,cfg=load_checkpoint(args.checkpoint,args.sha256,args.config)
    model.to(args.device,dtype=torch.float32)
    receipt,prereg,basis=restore_recipe(model,args.search_dir,args.checkpoint,args.manifest,cfg,args.device)
    horizon=prereg["horizon_steps"]
    cases,doc=load_cases(args.manifest,cfg,horizon)
    latent=doc["space"]=="normalized_latents"
    original=state_hash(model)
    codec=None
    history=lookahead=0
    stride=1
    if latent:
        if args.vae_path is None or not Path(args.vae_path).is_dir():
            raise ValueError("exact local VAE snapshot directory required; no downloads")
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
        from video_vae import VideoVAE, measure_temporal_rf, history_with_margin
        backend=cfg["vae"]["backend"]
        if backend not in ("ltx","wan"):
            raise ValueError("unsupported production codec")
        codec=VideoVAE(backend,path=str(Path(args.vae_path).resolve()),device=args.device)
        if codec.fingerprint!=cfg["vae"]["fingerprint"]:
            raise ValueError("decoder fingerprint differs from original")
        back,forward=measure_temporal_rf(codec,cfg["in_ch"],cfg["grid"],cfg["grid_w"])
        history,lookahead=history_with_margin(back),forward+1
        stride=codec.t_stride
    elif args.vae_path:
        raise ValueError("RGB model cannot use VAE")
    out=fresh(args.out)
    write_json(out/"replay-preregistration.json",{"search_result_sha256":sha256(Path(args.search_dir)/"result.json"),
        "checkpoint_sha256":args.sha256,"manifest_sha256":sha256(args.manifest),
        "forecast_gate_pass":receipt["forecast_gate_pass"],"codec_fingerprint":codec.fingerprint if codec else None,
        "history":history,"lookahead":lookahead,"stride":stride,"fps_operator_attested":args.fps,
        "scope":"future continuation only; codec reconstruction target is not original raw footage",
        "independent_human_review":False})
    reports=[]
    for case in cases["holdout"]:
        dest=out/case["id"]
        dest.mkdir()
        ctx,target=case["context"],case["future"]
        record={"id":case["id"],"source_sha256":case["source_sha256"],"arms":{}}
        for arm in ("baseline","candidate","reference"):
            if args.device=="cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            if arm=="candidate":
                with modify(model,receipt["candidate"]["params"],basis):
                    if state_hash(model)!=receipt["candidate_state_sha256"]:
                        raise ValueError("candidate state does not reproduce exactly")
                    pred,_=rollout(model,ctx,horizon,not latent)
            elif arm=="baseline":
                pred,_=rollout(model,ctx,horizon,not latent)
            else:
                pred=target
            if state_hash(model)!=original:
                raise RuntimeError("original state not restored")
            prediction_seconds=time.monotonic()-started
            record["arms"][arm]=write_mp4(pixel_chunks(ctx,pred,codec,history,lookahead),
                                            dest/f"{arm}.mp4",args.fps,horizon*stride)
            record["arms"][arm].update({"prediction_wall_seconds":prediction_seconds,
                    "prediction_decode_encode_wall_seconds":time.monotonic()-started,
                    "peak_allocated_vram_mib":torch.cuda.max_memory_allocated()/2**20
                        if args.device=="cuda" else None,
                    "resource_scope":"process allocated peak including resident model/codec; not device-wide usage"})
        reports.append(record)
        write_json(dest/"receipt.json",record)
    if sha256(args.checkpoint)!=args.sha256:
        raise RuntimeError("original checkpoint changed")
    result={"cases":reports,"candidate_reproduced":True,"forecast_gate_pass":receipt["forecast_gate_pass"],
            "visual_quality_pass":False,"promotion":False}
    write_json(out/"replay-result.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","sha256","manifest","search-dir","out"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--config")
    p.add_argument("--vae-path")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--fps",type=int,required=True)
    print(json.dumps(run(p.parse_args(argv)),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
