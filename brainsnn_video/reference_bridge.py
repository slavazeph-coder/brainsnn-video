"""Connect native WaveField forecasts and observed geometry to real I2V inputs.

All arms use the same generator, prompt and seed. The bridge supplies a single
RGB image, not foreign latents or a claim of native 3D model conditioning.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from .checkpoint_lab import load_checkpoint, rollout, state_hash, verified
from .competitive import Reference, Shot, WanBackend, plan
from .v2_lab import fresh, inspect_clip, read_json, sha256, write_json

SIZE=(1280,704)


def png(frame,path,size=SIZE):
    from PIL import Image
    if frame.ndim!=3 or frame.shape[0]!=3 or not torch.isfinite(frame).all():
        raise ValueError("invalid RGB frame")
    rgb=(frame.detach().cpu().clamp(0,1)*255).round().to(torch.uint8).permute(1,2,0).numpy()
    img=Image.fromarray(rgb,"RGB").resize(size,Image.Resampling.BILINEAR)
    if Path(path).exists():
        raise FileExistsError(path)
    img.save(path)


def observed_tail(video, count, height, width):
    """Read only a verified completed observed clip, not the target continuation."""
    meta=inspect_clip(video)
    if meta["fps"]!="24" or not 1<=count<=meta["frames"]:
        raise ValueError("requires enough observed frames at 24 fps")
    if count*height*width*3*4>384*2**20:
        raise ValueError("observed input exceeds budget")
    # Fixed preprocessing for every reference arm. Cover and center crop; no
    # claim of bit-identical equivalence with the historical bilinear sampler.
    filters=(f"trim=start_frame={meta['frames']-count},"
             f"scale={width}:{height}:force_original_aspect_ratio=increase,"
             f"crop={width}:{height},format=rgb24")
    data=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",str(video),
        "-map","0:v:0","-vf",filters,"-fps_mode","passthrough","-frames:v",str(count),
        "-f","rawvideo","-pix_fmt","rgb24","pipe:1"],timeout=180)
    if len(data)!=count*height*width*3:
        raise ValueError("observed decode frame count mismatch")
    frames=torch.from_numpy(np.frombuffer(data,dtype=np.uint8).copy().reshape(count,height,width,3))
    return frames.permute(0,3,1,2).float()/255.,meta


@torch.no_grad()
def forecast_refs(model,frames,codec=None):
    """Same native representation and decoder for persistence and learned forecast."""
    if codec is None:
        ctx=frames.float()
    else:
        ctx=codec.encode(frames[None])[0].detach().cpu().half().float()
    expected=(model.T,model.in_ch,model.H,model.W)
    if tuple(ctx.shape)!=expected or not torch.isfinite(ctx).all():
        raise ValueError("observed representation mismatch")
    prediction,_=rollout(model,ctx,1,pixel=codec is None)
    hold=ctx[-1:]
    if codec is None:
        reconstructed=hold[0]
        forecast=prediction[0]
    else:
        # Both use exactly the same context and one extra latent, with no
        # target frames. Full decode of these short sequences, no chunk seams.
        a=codec.decode(torch.cat([ctx,hold],dim=0)[None])[0].detach().cpu()
        b=codec.decode(torch.cat([ctx,prediction],dim=0)[None])[0].detach().cpu()
        if a.shape!=b.shape or a.shape[0]!=1+model.T*codec.t_stride:
            raise ValueError("unexpected decoder shape/time grid")
        reconstructed,forecast=a[-1],b[-1]
    return {"observed":frames[-1].cpu(),"codec_hold":reconstructed,
            "wavefield":forecast}


def project_observed(xyz,rgb,confidence,observed_at,query_frame,world_to_camera,intrinsics,
                     width,height,*,min_confidence=.8,radius=1):
    """Z-buffer rasterization of measured colored points. Unknown pixels are masked.

    The camera convention is +Z forward, +X right, +Y down, metres.
    Input observations and calibration are owner-attested, not inferred here.
    """
    xyz=np.asarray(xyz);rgb=np.asarray(rgb);confidence=np.asarray(confidence)
    observed_at=np.asarray(observed_at);pose=np.asarray(world_to_camera,dtype=np.float64)
    k=np.asarray(intrinsics,dtype=np.float64)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)>2_000_000 or rgb.shape!=xyz.shape or confidence.shape!=(len(xyz),) or observed_at.shape!=(len(xyz),):
        raise ValueError("invalid point record arrays")
    if not all(np.isfinite(v).all() for v in (xyz,rgb,confidence,observed_at,pose,k)):
        raise ValueError("nonfinite geometry")
    if type(query_frame) is not int or query_frame<0 or np.any(observed_at<0) or np.any(observed_at>query_frame) or np.any(observed_at!=np.floor(observed_at)):
        raise ValueError("future or invalid point observation")
    if pose.shape!=(4,4) or not np.allclose(pose[3],[0,0,0,1]) or not np.allclose(pose[:3,:3]@pose[:3,:3].T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(pose[:3,:3]),1.,atol=1e-5):
        raise ValueError("expected proper rigid camera transform")
    if k.shape!=(4,) or np.any(k[:2]<=0):
        raise ValueError("expected fx, fy, cx, cy intrinsics")
    if not (1<=width<=1280 and 1<=height<=1280 and type(radius) is int and 0<=radius<=2):
        raise ValueError("invalid raster budget")
    if not 0<=min_confidence<=1 or np.any(confidence<0) or np.any(confidence>1) or np.any(rgb<0) or np.any(rgb>1):
        raise ValueError("invalid color/confidence range")
    camera=xyz@pose[:3,:3].T+pose[:3,3]
    valid=(confidence>=min_confidence)&(camera[:,2]>.05)
    camera=camera[valid];colors=rgb[valid]
    u=np.rint(k[0]*camera[:,0]/camera[:,2]+k[2])
    v=np.rint(k[1]*camera[:,1]/camera[:,2]+k[3])
    inside=(u>=-radius)&(u<width+radius)&(v>=-radius)&(v<height+radius)
    u=u[inside].astype(np.int64);v=v[inside].astype(np.int64)
    z=camera[inside,2];colors=colors[inside]
    depth=np.full(width*height,np.inf,dtype=np.float64)
    image=np.zeros((width*height,3),dtype=np.float32)
    # Per-offset vectorized closest-point raster, preserving true depth.
    # Stable sort and unique pixel choose nearest depth within that offset.
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            uu=u+dx;vv=v+dy
            keep=(uu>=0)&(uu<width)&(vv>=0)&(vv<height)
            ix=np.nonzero(keep)[0]
            flat=vv[ix]*width+uu[ix]
            order=np.lexsort((ix,z[ix],flat))
            _,first=np.unique(flat[order],return_index=True)
            idx=ix[order[first]];pos=flat[order[first]]
            nearer=z[idx]<depth[pos]
            idx=idx[nearer];pos=pos[nearer]
            depth[pos]=z[idx];image[pos]=colors[idx]
    mask=np.isfinite(depth).reshape(height,width)
    depth=np.where(np.isfinite(depth),depth,0.).reshape(height,width).astype(np.float32)
    return torch.from_numpy(image.reshape(height,width,3)).permute(2,0,1),mask,depth


def prepare(args):
    if args.device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.set_num_threads(1)
    source=verified(args.video,args.video_sha256)
    model,cfg=load_checkpoint(args.checkpoint,args.sha256,args.config)
    model.to(args.device,dtype=torch.float32)
    original=state_hash(model)
    codec=None
    if cfg["data_source"]=="latents":
        if not args.vae_path or not Path(args.vae_path).is_dir():
            raise ValueError("pinned local codec required")
        os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
        from video_vae import VideoVAE
        meta=cfg["vae"]
        if meta["backend"] not in ("ltx","wan"):
            raise ValueError("unsupported VAE")
        codec=VideoVAE(meta["backend"],path=str(Path(args.vae_path).resolve()),device=args.device)
        if codec.fingerprint!=meta["fingerprint"] or codec.channels!=cfg["in_ch"]:
            raise ValueError("codec fingerprint/channels mismatch")
        count=1+(model.T-1)*codec.t_stride
        height,width=model.H*codec.s_stride,model.W*codec.s_stride
    else:
        if args.vae_path:raise ValueError("RGB checkpoint has no codec")
        count,height,width=model.T,model.H,model.W
    frames,meta=observed_tail(source,count,height,width)
    start=time.monotonic()
    refs=forecast_refs(model,frames,codec)
    out=fresh(args.out)
    rows=[]
    for name,frame in refs.items():
        file=out/f"{name}.png";png(frame,file)
        rows.append({"arm":name,"path":file.name,"sha256":sha256(file)})
    geometry=None
    if args.geometry:
        spec=read_json(args.geometry)
        if spec.get("authorized") is not True or spec.get("same_observed_scene_attested") is not True:
            raise ValueError("authorized same-scene geometry attestation required")
        points=verified(Path(args.geometry).resolve().parent/spec["points"],spec["points_sha256"])
        with np.load(points,allow_pickle=False) as data:
            if set(data.files)!={"xyz","rgb","confidence","observed_at"}:
                raise ValueError("unexpected geometry archive schema")
            frame,mask,depth=project_observed(data["xyz"],data["rgb"],data["confidence"],data["observed_at"],
                spec["query_frame"],spec["world_to_camera"],spec["intrinsics"],*SIZE)
        coverage=float(mask.mean())
        if coverage<.15:
            raise ValueError("geometry support below 15%; refuse sparse reference")
        file=out/"geometry.png";png(frame,file)
        np.savez_compressed(out/"geometry-support.npz",mask=mask,depth_m=depth)
        rows.append({"arm":"geometry","path":file.name,"sha256":sha256(file)})
        geometry={"input_sha256":sha256(args.geometry),"points_sha256":sha256(points),
                  "coverage":coverage,"query_frame":spec["query_frame"],
                  "unknown_policy":"black, explicit separate mask; no completion claim"}
    if sha256(source)!=args.video_sha256 or sha256(args.checkpoint)!=args.sha256 or state_hash(model)!=original:
        raise RuntimeError("source or model changed")
    report={"checkpoint_sha256":args.sha256,"observed_video_sha256":args.video_sha256,
        "observed_frames":count,"codec_fingerprint":codec.fingerprint if codec else None,
        "reference_size":list(SIZE),"geometry":geometry,"references":rows,
        "preparation_seconds":time.monotonic()-start,
        "scope":"causal single-image conditions; not latent compatibility or visual quality"}
    write_json(out/"references.json",report)
    return report


def probe(root,backend,shot,seed,out):
    root=Path(root).resolve(strict=True)
    doc=read_json(root/"references.json")
    rows=doc["references"]
    arms=[r["arm"] for r in rows]
    if len(set(arms))!=len(arms) or not {"observed","codec_hold","wavefield"}<=set(arms) or not set(arms)<={"observed","codec_hold","wavefield","geometry"}:
        raise ValueError("invalid reference arms")
    out=fresh(out)
    write_json(out/"plan.json",{"reference_manifest_sha256":sha256(root/"references.json"),
        "stories":[{"id":"reference-probe","shots":[{"prompt":shot.prompt,"scene":shot.scene,"focus":shot.focus}]}],
        "arms":arms,"seeds":[seed],"planned_shots":len(rows),
        "scope":"single matched I2V condition; geometry has extra observed information if enabled"})
    write_json(out/"backend.json",backend.identity)
    results=[]
    for r in rows:
        path=verified(root/r["path"],r["sha256"])
        folder=out/"reference-probe"/str(seed)/r["arm"]/"00";folder.mkdir(parents=True)
        ref=Reference(0,shot.scene,shot.focus,path,r["sha256"])
        row={"story":"reference-probe","seed":seed,"arm":r["arm"],"shot":0,"reference_sha256":r["sha256"]}
        start=time.monotonic()
        try:
            _,receipt=backend.generate(shot,seed,folder,ref)
            row.update({"status":"generated","receipt":receipt})
        except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as e:
            row.update({"status":"failed","error":str(e)})
        row["end_to_end_seconds"]=time.monotonic()-start
        write_json(folder/"receipt.json",row);results.append(row)
    report={"planned_shots":len(results),"outcomes":{r["arm"]:r["status"] for r in results},
            "quality_review_pending":True,"promotion":False}
    write_json(out/"result.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    for n in ("video","video-sha256","checkpoint","sha256","out"):
        prep.add_argument("--"+n,required=True)
    prep.add_argument("--config");prep.add_argument("--vae-path");prep.add_argument("--geometry")
    prep.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    run=sub.add_parser("probe-wan")
    for n in ("references","checkout","weights","weight-manifest","prompt","out"):
        run.add_argument("--"+n,required=True)
    run.add_argument("--seed",type=int,default=0);run.add_argument("--timeout",type=int,default=1200)
    run.add_argument("--execute-on-authorized-conductor",action="store_true")
    a=p.parse_args()
    if a.command=="prepare":
        result=prepare(a)
    else:
        if not a.execute_on_authorized_conductor or not 60<=a.timeout<=3600 or a.seed<0:
            p.error("authorized conductor, bounded timeout and nonnegative seed required")
        backend=WanBackend(a.checkout,a.weights,a.weight_manifest,plan("smoke")["backbone"],a.timeout)
        result=probe(a.references,backend,Shot(a.prompt,"A","target"),a.seed,a.out)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
