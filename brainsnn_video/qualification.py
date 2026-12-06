"""Read-only host preflight and complete-run receipt audit.

Does not load GPU checkpoints, launch generation, or certify visual quality.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess

from .v2_lab import read_json,sha256,write_json
from .competitive import WAN_COMMIT,LONGLIVE_COMMIT,verify_weights

HEX=re.compile(r"[0-9a-f]{64}")
NAME=re.compile(r"[A-Za-z0-9_-]{1,64}")


def git_check(path,expected):
    try:
        root=Path(path).resolve(strict=True)
        rev=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True,timeout=20).strip()
        clean=not subprocess.check_output(["git","-C",str(root),"status","--porcelain"],text=True,timeout=20).strip()
        return {"ready":rev==expected and clean,"revision":rev,"clean":clean}
    except (OSError,subprocess.SubprocessError) as e:
        return {"ready":False,"error":type(e).__name__}


def preflight(args):
    # Local file hashes and tool availability only; model quality and runtime fit unverified.
    result={"host":platform.platform(),"python":platform.python_version(),"checks":{},
            "gpu_execution_started":False,"quality_claim":False}
    c=result["checks"]
    for tool in ("ffmpeg","ffprobe","git","nvidia-smi"):
        c[tool]={"ready":shutil.which(tool) is not None}
    for mod in ("torch","numpy","PIL","diffusers"):
        c[mod]={"ready":importlib.util.find_spec(mod) is not None}
    try:
        p=Path(args.checkpoint).resolve(strict=True)
        actual=sha256(p)
        c["original_checkpoint"]={"ready":actual==args.sha256 and p.is_file(),"sha256":actual}
    except (OSError,ValueError):
        c["original_checkpoint"]={"ready":False}
    c["local_codec"]={"ready":Path(args.vae_path).is_dir(),
                      "scope":"directory existence only; fingerprint checked when loading"}
    c["wan_code"]=git_check(args.wan_checkout,WAN_COMMIT)
    c["longlive_code"]=git_check(args.longlive_checkout,LONGLIVE_COMMIT)
    try:
        revision=verify_weights(args.wan_weights,args.wan_manifest)
        c["wan_snapshot"]={"ready":True,"revision":revision}
    except (ValueError,OSError,KeyError,TypeError):
        c["wan_snapshot"]={"ready":False}
    try:
        p=Path(args.longlive_generator).resolve(strict=True)
        actual=sha256(p)
        c["longlive_generator"]={"ready":actual==args.longlive_sha256,"sha256":actual}
    except (OSError,ValueError):
        c["longlive_generator"]={"ready":False}
    try:
        p=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits"],text=True,timeout=20).strip()
        rows=[]
        for line in p.splitlines():
            name,total,free,driver=[v.strip() for v in line.split(",")]
            rows.append({"name":name,"total_mib":int(total),"free_mib":int(free),"driver":driver})
        c["gpu_inventory"]={"ready":bool(rows),"devices":rows,
                           "scope":"physical inventory, not CUDA visibility or runtime capacity"}
    except (ValueError,OSError,subprocess.SubprocessError):
        c["gpu_inventory"]={"ready":False,"devices":[]}
    try:
        free=shutil.disk_usage(Path(args.workdir).resolve(strict=True)).free/2**30
        c["output_disk"]={"ready":free>=args.min_free_gib,"free_gib":free,"min_free_gib":args.min_free_gib}
    except OSError:
        c["output_disk"]={"ready":False}
    result["static_checks_pass"]=all(x["ready"] for x in c.values())
    result["scope"]="static host readiness only; actual VAE identity, dependencies, VRAM and inference require smoke tests"
    return result


def audit(root):
    root=Path(root).resolve(strict=True)
    plan=read_json(root/"plan.json")
    result=read_json(root/"result.json")
    arms=plan["arms"];seeds=plan["seeds"];stories=plan["stories"]
    if len(set(arms))!=len(arms) or not arms or not all(isinstance(a,str) and NAME.fullmatch(a) for a in arms):
        raise ValueError("invalid plan arms")
    if not seeds or len(set(seeds))!=len(seeds) or not all(type(s) is int and s>=0 for s in seeds):
        raise ValueError("invalid plan seeds")
    seen=set(); expected=set()
    for s in stories:
        ident=s["id"]
        if not isinstance(ident,str) or not NAME.fullmatch(ident) or ident in seen or not s["shots"]:
            raise ValueError("invalid or duplicate story")
        seen.add(ident)
        for seed in seeds:
            for arm in arms:
                for i in range(1 if plan.get("mode")=="native" else len(s["shots"])):
                    expected.add((ident,seed,arm,i))
    if not expected or result["planned_shots"]!=len(expected) or plan["planned_shots"]!=len(expected):
        raise ValueError("planned denominator mismatch")
    counts={a:{"generated":0,"failed":0,"blocked_after_failure":0,
                "generated_wall_seconds":0.,"attempt_wall_seconds":0.,
                "peak_allocated_mib":None,"peak_reserved_mib":None,
                "resource_receipts":0,"native_shapes":[]} for a in arms}
    for ident,seed,arm,i in sorted(expected):
        folder=root/ident/str(seed)/arm/f"{i:02d}"
        row=read_json(folder/"receipt.json")
        if (row["story"],row["seed"],row["arm"],row["shot"])!=(ident,seed,arm,i):
            raise ValueError("receipt identity mismatch")
        status=row["status"]
        if status not in ("generated","failed","blocked_after_failure"):
            raise ValueError("unknown outcome")
        c=counts[arm];c[status]+=1
        elapsed=row.get("end_to_end_seconds",0.)
        if isinstance(elapsed,bool) or not isinstance(elapsed,(float,int)) or not math.isfinite(elapsed) or elapsed<0:
            raise ValueError("invalid timing")
        c["attempt_wall_seconds"]+=elapsed
        if status!="generated":
            continue
        info=row["receipt"];video=folder/"video.mp4"
        if sha256(video)!=info["video_sha256"]:
            raise ValueError("generated video hash mismatch")
        c["generated_wall_seconds"]+=elapsed
        meta=info.get("diagnostics")
        if meta:
            shape=[meta[k] for k in ("width","height","fps","frames")]
            if shape not in c["native_shapes"]:c["native_shapes"].append(shape)
        res=info.get("resources")
        if res:
            for name in ("peak_allocated_mib","peak_reserved_mib"):
                value=res[name]
                if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value<=0:
                    raise ValueError("invalid GPU memory receipt")
                c[name]=max(c[name] or 0,value)
            c["resource_receipts"]+=1
    if "counts" in result:
        for arm,c in counts.items():
            for status in ("generated","failed","blocked_after_failure"):
                if result["counts"][arm][status]!=c[status]:
                    raise ValueError("summary contradicts per-shot receipts")
    for c in counts.values():
        n=sum(c[s] for s in ("generated","failed","blocked_after_failure"))
        c["completion_rate"]=c["generated"]/n
    comparable=all(c["generated"]>0 and len(c["native_shapes"])==1 for c in counts.values()) and len({tuple(c["native_shapes"][0]) for c in counts.values()})==1
    return {"planned_shots":len(expected),"arms":counts,"all_receipts_present":True,
            "native_shape_comparable":comparable,"all_complete":all(c["failed"]==c["blocked_after_failure"]==0 for c in counts.values()),
            "scope":"integrity, completion and resource accounting; human and VBench scores separate",
            "promotion":False,"quality_claim":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("audit");a.add_argument("--root",required=True);a.add_argument("--out",required=True)
    f=sub.add_parser("preflight")
    for n in ("checkpoint","sha256","vae-path","wan-checkout","wan-weights","wan-manifest",
              "longlive-checkout","longlive-generator","longlive-sha256","workdir","out"):
        f.add_argument("--"+n,required=True)
    f.add_argument("--min-free-gib",type=int,default=40)
    args=p.parse_args()
    if args.command=="preflight" and not 1<=args.min_free_gib<=10000:
        p.error("invalid disk budget")
    report=audit(args.root) if args.command=="audit" else preflight(args)
    write_json(args.out,report)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
