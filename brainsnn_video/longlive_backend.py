"""Pinned LongLive 2.0 CLI adapter, with separate online and native-story lanes.

Only local, owner-verified upstream weights are accepted. No download or job
dispatch. Native multi-shot mode is explicitly offline (all captions supplied).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .competitive import LONGLIVE_COMMIT, Shot, extract_last, verify_weights, suite
from .v2_lab import fresh, inspect_clip, read_json, sha256, write_json

ARMS=("no_memory","previous","scene_only","crumb")
MODEL="Efficient-Large-Model/LongLive-2.0-5B"


def configuration(root, output, checkpoint, seed, *, i2v=False, latents=16, fp8=True):
    if type(latents) is not int or not 8<=latents<=128 or latents%8:
        raise ValueError("LongLive latents must be multiples of 8 from 8 to 128")
    if type(seed) is not int or seed<0:
        raise ValueError("nonnegative integer seed required")
    return {
        "model_kwargs":{"model_name":"Wan2.2-TI2V-5B","timestep_shift":5.0,
                        "num_frame_per_block":8,"local_attn_size":32},
        "i2v":bool(i2v),"use_ema":False,"output_folder":str(output),"num_samples":1,
        "num_output_frames":latents,"save_latents_only":False,"save_with_index":True,
        "inference_iter":0,"fp8_quant":bool(fp8),"model_quant":False,"torch_compile":False,
        "data":{"data_path":str(root),"image_or_video_shape":[1,latents,48,44,80]},
        "inference":{"sampling_steps":4,"sink_size":8,"guidance_scale":1.0,
                     "independent_first_frame":bool(i2v),"multi_shot_sink":True,
                     "multi_shot_rope_offset":8,"streaming_vae":False,"async_vae":False,
                     "vae_type":"wan"},
        "checkpoints":{"generator_ckpt":str(checkpoint)},
        "logging":{"seed":seed},
    }


def shot_inputs(folder, shot, ref):
    if ref is None:
        dest=folder/"prompt.txt"
        dest.write_text(shot.prompt.replace("\n"," ")+"\n",encoding="utf8")
        return dest
    dest=folder/"input"
    dest.mkdir()
    if sha256(ref.path)!=ref.digest:
        raise ValueError("reference changed before inference")
    shutil.copyfile(ref.path,dest/"reference.png")
    (dest/"reference.txt").write_text(shot.prompt.replace("\n"," ")+"\n",encoding="utf8")
    return dest


def story_inputs(folder,shots,blocks_per_shot):
    if not shots or not 1<=blocks_per_shot<=4:
        raise ValueError("invalid native story input")
    root=folder/"native-prompts"
    dest=root/"caption"/"story"
    dest.mkdir(parents=True)
    for i,shot in enumerate(shots):
        write_json(dest/f"{i}.json",{"caption":shot.prompt})
    (dest/"shot_durations.txt").write_text(" ".join([str(blocks_per_shot)]*len(shots)))
    return root


class LongLiveBackend:
    def __init__(self, checkout, wan_weights, wan_manifest, generator, generator_sha,
                 *, fp8=True, allow_i2v=False, timeout=1800):
        self.checkout=Path(checkout).resolve(strict=True)
        git=lambda *args:subprocess.check_output(["git","-C",str(self.checkout),*args],text=True).strip()
        if git("rev-parse","HEAD")!=LONGLIVE_COMMIT or git("status","--porcelain"):
            raise ValueError("exact clean pinned LongLive checkout required")
        self.script=self.checkout/"LongLive2.0"/"inference.py"
        self.wan_weights=Path(wan_weights).resolve(strict=True)
        revision=verify_weights(self.wan_weights,wan_manifest)
        self.generator=Path(generator).resolve(strict=True)
        if not self.generator.is_file() or sha256(self.generator)!=generator_sha:
            raise ValueError("LongLive generator hash mismatch")
        if not 60<=timeout<=3600:
            raise ValueError("timeout outside bounded range")
        self.fp8=fp8
        self.allow_i2v=allow_i2v
        self.timeout=timeout
        self.identity={"model":MODEL,"code_sha":LONGLIVE_COMMIT,"generator_sha256":generator_sha,
                       "wan_snapshot_revision":revision,"wan_manifest_sha256":sha256(wan_manifest),
                       "fp8":fp8,"i2v_compatibility_operator_attested":allow_i2v,
                       "scope":"local official CLI; cold process; no upstream throughput claim"}
    def _invoke(self,folder,inputs,seed,i2v,latents):
        if i2v and not self.allow_i2v:
            raise ValueError("I2V-compatible merged checkpoint must be explicitly verified")
        folder=folder.resolve()
        work=folder/"work"
        work.mkdir()
        (work/"wan_models").mkdir()
        (work/"wan_models"/"Wan2.2-TI2V-5B").symlink_to(self.wan_weights,target_is_directory=True)
        output=folder/"output"
        output.mkdir()
        cfg=configuration(inputs.resolve(),output,self.generator,seed,i2v=i2v,latents=latents,fp8=self.fp8)
        config=folder/"config.json"
        write_json(config,cfg) # OmegaConf.load accepts JSON as YAML subset
        resource=folder/"resources.json"
        worker=Path(__file__).with_name("local_gpu_worker.py").resolve()
        with (folder/"generation.log").open("x") as log:
            subprocess.run([sys.executable,str(worker),str(self.script),str(resource),
                            "--config_path",str(config)],cwd=work,stdout=log,stderr=subprocess.STDOUT,
                           timeout=self.timeout,check=True)
        videos=list(output.glob("*.mp4"))
        if len(videos)!=1:
            raise ValueError("expected exactly one generated video")
        stats=inspect_clip(videos[0])
        expected=(1280,704,"24",1+(latents-1)*4)
        actual=(stats["width"],stats["height"],stats["fps"],stats["frames"])
        if actual!=expected:
            raise ValueError(f"native dimensions/cadence/count differ: {actual} != {expected}")
        dest=folder/"video.mp4"
        shutil.move(videos[0],dest)
        last=folder/"last.png"
        extract_last(dest,last)
        return last,{"video":str(dest),"video_sha256":sha256(dest),"diagnostics":stats,
                     "resources":read_json(resource)}
    def generate(self,shot,seed,folder,ref):
        inputs=shot_inputs(folder,shot,ref)
        return self._invoke(folder,inputs,seed,ref is not None,16)
    def generate_story(self,shots,seed,folder):
        inputs=story_inputs(folder,shots,2)
        return self._invoke(folder,inputs,seed,False,16*len(shots))


def run_smoke(backend,out,mode):
    """One four-shot story; online shots are 61 frames, native story 253 frames.
    Do not pool the two lanes as a matched per-frame quality comparison.
    """
    from .competitive import CrumbMemory
    out=fresh(out)
    story=suite()["stories"][0]
    shots=[Shot(**s) for s in story["shots"][:4]]
    rows=[]
    arms=ARMS if mode=="online" else ("native_multishot",)
    write_json(out/"plan.json",{"profile":"longlive-smoke","mode":mode,
        "stories":[{"id":story["id"],"shots":story["shots"][:4]}],"seeds":[0],"arms":arms,
        "planned_shots":16 if mode=="online" else 1,
        "scope":"current-shot reference memory" if mode=="online" else "offline all captions; native multi-shot sink"})
    write_json(out/"backend.json",backend.identity)
    for arm in arms:
        memory=CrumbMemory()
        blocked=False
        jobs=list(enumerate(shots)) if mode=="online" else [(0,shots[0])]
        for i,shot in jobs:
            folder=out/story["id"]/"0"/arm/f"{i:02d}"
            folder.mkdir(parents=True)
            row={"story":story["id"],"seed":0,"arm":arm,"shot":i}
            if blocked:
                row["status"]="blocked_after_failure"
            else:
                start=time.monotonic()
                try:
                    if mode=="online":
                        ref=memory.retrieve(i,shot,arm)
                        row["reference"]=None if ref is None else {"index":ref.index,"sha256":ref.digest}
                        last,receipt=backend.generate(shot,i,folder,ref)
                        memory.observe(i,shot,last)
                    else:
                        _,receipt=backend.generate_story(shots,0,folder)
                    row.update({"status":"generated","receipt":receipt})
                except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
                    row.update({"status":"failed","error_type":type(e).__name__,"error":str(e)})
                    blocked=True
                row["end_to_end_seconds"]=time.monotonic()-start
            rows.append(row)
            write_json(folder/"receipt.json",row)
    result={"mode":mode,"planned_shots":len(rows),
            "counts":{a:{s:sum(r["arm"]==a and r["status"]==s for r in rows)
                     for s in ("generated","failed","blocked_after_failure")} for a in arms},
            "quality_review_pending":True,"promotion":False}
    write_json(out/"result.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("checkout","wan-weights","wan-manifest","generator","generator-sha","out"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--mode",choices=("online","native"),default="native")
    p.add_argument("--bf16",action="store_true")
    p.add_argument("--verified-i2v-checkpoint",action="store_true")
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--execute-on-authorized-conductor",action="store_true")
    a=p.parse_args()
    if not a.execute_on_authorized_conductor:
        p.error("explicit existing-conductor execution required")
    if a.mode=="online" and not a.verified_i2v_checkpoint:
        p.error("online comparison requires operator-verified I2V and T2V compatibility")
    backend=LongLiveBackend(a.checkout,a.wan_weights,a.wan_manifest,a.generator,a.generator_sha,
                          fp8=not a.bf16,allow_i2v=a.verified_i2v_checkpoint,timeout=a.timeout)
    print(json.dumps(run_smoke(backend,a.out,a.mode),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
