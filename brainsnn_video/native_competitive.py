"""Evaluate recovered WaveField native continuation against persistence and linear controls."""
import argparse
import json
import time
from pathlib import Path

import torch

from .checkpoint_lab import load_checkpoint,load_cases,measure,rollout,scores,state_hash
from .competitive import paired_bootstrap
from .evolution import prior_exclusions
from .v2_lab import fresh,sha256,write_json


def evaluate(args):
    if args.device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if not 4<=args.horizon<=128:
        raise ValueError("horizon out of range")
    torch.set_num_threads(1)
    model,cfg=load_checkpoint(args.checkpoint,args.sha256,args.config)
    if cfg["frames"]<2:
        raise ValueError("two observed steps required for linear baseline")
    _,excluded=prior_exclusions(cfg)
    cases,doc=load_cases(args.manifest,cfg,args.horizon,splits=("train","calibration","holdout"),excluded_sources=excluded)
    model.to(args.device,dtype=torch.float32)
    original=state_hash(model)
    pixel=doc["space"]=="rgb"
    out=fresh(args.out)
    write_json(out/"preregistration.json",{"checkpoint_sha256":args.sha256,
        "manifest_sha256":sha256(args.manifest),"horizon":args.horizon,"space":doc["space"],
        "arms":["wavefield","copy_last","linear"],"device":args.device,
        "scope":"matched causal continuation, not text-to-video"})
    rows=[]
    for case in cases["holdout"]:
        context,target=case["context"],case["future"]
        if args.device=="cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        pred,_=rollout(model,context,args.horizon,pixel)
        if args.device=="cuda":
            torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        resources={"wall_seconds":elapsed,"peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20 if args.device=="cuda" else None,
                   "scope":"model rollout only, no VAE or encoding"}
        last=context[-1]
        delta=last-context[-2]
        linear=last+torch.arange(1,args.horizon+1,dtype=last.dtype).view(-1,1,1,1)*delta
        if pixel:
            linear=linear.clamp(0,1)
        controls={"wavefield":pred,"copy_last":last.expand_as(target),"linear":linear}
        rows.append({"id":case["id"],"resources":resources,"scores":{k:scores(v,target,last) for k,v in controls.items()}})
    arms=tuple(rows[0]["scores"])
    mse={arm:sum(r["scores"][arm]["rollout_mse"] for r in rows)/len(rows) for arm in arms}
    result={"scope":"native representation forecast; not decoded quality or external generator score",
        "heldout_sources":len(rows),"mean_rollout_mse":mse,
        "wavefield_minus_copy_last":paired_bootstrap([r["scores"]["wavefield"]["rollout_mse"]-
            r["scores"]["copy_last"]["rollout_mse"] for r in rows]),
        "wavefield_minus_linear":paired_bootstrap([r["scores"]["wavefield"]["rollout_mse"]-
            r["scores"]["linear"]["rollout_mse"] for r in rows]),
        "copy_last_ratio":mse["wavefield"]/mse["copy_last"] if mse["copy_last"]>0 else None,
        "promotion":False}
    if state_hash(model)!=original or sha256(args.checkpoint)!=args.sha256:
        raise RuntimeError("checkpoint changed")
    write_json(out/"rows.json",rows);write_json(out/"result.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint","sha256","manifest","out"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--config")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--horizon",type=int,default=32)
    print(json.dumps(evaluate(p.parse_args()),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
