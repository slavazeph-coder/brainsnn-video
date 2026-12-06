"""Checkpoint-first, bounded adapter training; research export only, no job dispatch."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch
from torch import nn
from torch.nn.utils import parametrize

from .checkpoint_lab import (OBJECTIVES, digest_ok, eligible, load_cases,
    load_checkpoint, measure, state_hash)
from .v2_lab import fresh, read_json, sha256, write_json

SEEDS = (17, 29, 53)
ARMS = ("head_lora", "head_lora_temporal")
KNOWN_MD5 = {"model_wave_W_soft_s1.pt": "70d6c0f3e52ce5da1d1aad69d9282848"}


def inventory(root, out):
    """Hash original final exports and adjacent results without unpickling weights."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("checkpoint root must be a directory")
    paths = sorted(p for p in root.rglob("model_*.pt") if p.is_file()
                   and not p.is_symlink() and root in p.resolve().parents)
    if len(paths) > 500:
        raise ValueError("scope inventory to <=500 final exports")
    records = []
    for p in paths:
        result = p.with_name(p.name.replace("model_", "result_", 1)).with_suffix(".json")
        record = {"checkpoint": str(p.relative_to(root)), "bytes": p.stat().st_size,
                  "sha256": sha256(p), "matching_result": None, "status": "weights_not_loaded"}
        if p.name in KNOWN_MD5:
            h = hashlib.md5(usedforsecurity=False)
            with p.open("rb") as f:
                for b in iter(lambda:f.read(1024*1024), b""):
                    h.update(b)
            record["historical_md5_matches"] = h.hexdigest() == KNOWN_MD5[p.name]
        if result.is_file() and not result.is_symlink() and root in result.resolve().parents:
            try:
                cfg = read_json(result)
                if not isinstance(cfg, dict):
                    raise ValueError("not a config object")
                record["matching_result"] = {"path": str(result.relative_to(root)),
                    "sha256": sha256(result),
                    "reported": {k: cfg.get(k) for k in ("kind","data_source","dim",
                        "layers","heads","in_ch","grid","grid_w","steps","params","eval_mse",
                        "eval_mse_over_copylast","vae","latents_fp")}}
            except (ValueError, OSError) as e:
                record["result_error"] = type(e).__name__
        records.append(record)
    report = {"root":str(root),"count":len(records),"checkpoints":records,
              "scope":"local file inventory; no weights loaded, no quality or compatibility claim"}
    write_json(out, report)
    return report


class LowRank(nn.Module):
    """Zero-initialized residual on a frozen existing head, not a replacement model."""
    def __init__(self, weight, rank, seed):
        super().__init__()
        if not 1 <= rank <= min(weight.shape):
            raise ValueError("rank exceeds head dimensions")
        generator = torch.Generator().manual_seed(seed)
        self.a = nn.Parameter((torch.randn(rank, weight.shape[1], generator=generator)
                               * .02).to(weight))
        self.b = nn.Parameter(torch.zeros(weight.shape[0], rank, device=weight.device,
                                         dtype=weight.dtype))
        self.rank = rank

    def forward(self, weight):
        return weight + (self.b @ self.a) / self.rank


def attach(model, arm, rank, seed):
    model.requires_grad_(False)
    parametrize.register_parametrization(model.head, "weight", LowRank(model.head.weight,rank,seed))
    params = list(model.head.parametrizations.weight[0].parameters())
    names = ["head.low_rank_a","head.low_rank_b"]
    if arm == "head_lora_temporal":
        for i, block in enumerate(model.blocks):
            mix = block.mix
            name = "hl_raw" if mix.pole_param == "halflife" else "a0"
            p = getattr(mix,name)
            p.requires_grad_(True)
            params.append(p)
            names.append(f"blocks.{i}.mix.{name}")
    elif arm != "head_lora":
        raise ValueError("unknown training arm")
    return params, names


def warm_truncated(model, context):
    """Earlier observed frames warm the state without gradients; final observed
    frame and generated feedback are differentiated. No future input is used."""
    ctx = context.unsqueeze(0).to(next(model.parameters()).device)
    with torch.no_grad():
        states = model.stream_init(1,ctx.device)
        for i in range(len(context)-1):
            _,states = model.stream_step(ctx[:,i],states,i)
    nxt,states = model.stream_step(ctx[:,-1],states,len(context)-1)
    return nxt,states,ctx[:,-1]


def differentiable_forecast(model, context, steps, pixel):
    nxt,states,last = warm_truncated(model,context)
    preds=[]
    for i in range(steps):
        if pixel:
            nxt=nxt.clamp(0,1)
        preds.append(nxt[0])
        if i+1<steps:
            nxt,states=model.stream_step(nxt,states,len(context)+i)
    return torch.stack(preds),last[0]


def objective(pred,target,last):
    """Motion/detail losses are computed in the model representation, not video quality."""
    error=(pred-target).square().flatten(1).mean(1)
    motion=(torch.diff(torch.cat([last[None],pred]),dim=0)-
            torch.diff(torch.cat([last[None],target]),dim=0)).square().mean()
    detail=pred.new_zeros(())
    for axis in (-1,-2):
        if pred.shape[axis]>1:
            detail=detail+(torch.diff(pred,dim=axis)-torch.diff(target,dim=axis)).square().mean()
    return error.mean()+.5*motion+.25*detail+.5*error[-max(1,len(error)//4):].mean()


def train_arm(base, cases, arm, rank, seed, steps, rollout_steps, lr, pixel):
    model=copy.deepcopy(base)
    params,names=attach(model,arm,rank,seed)
    initial=[p.detach().clone() for p in params]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
    # A fixed order across arms/seeds; initialization seed varies independently.
    order=torch.Generator().manual_seed(22061)
    log=[]
    device=next(base.parameters()).device
    if device.type=="cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start=time.monotonic()
    for step in range(steps):
        case=cases[int(torch.randint(len(cases),(1,),generator=order))]
        opt.zero_grad(set_to_none=True)
        pred,last=differentiable_forecast(model,case["context"],rollout_steps,pixel)
        target=case["future"][:rollout_steps].to(device)
        loss=objective(pred,target,last)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("missing or nonfinite adapter gradient")
        norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if any(not torch.isfinite(p).all() for p in params):
            raise FloatingPointError("nonfinite updated parameters")
        log.append({"step":step+1,"loss":float(loss.detach()),"grad_norm":float(norm)})
    changed=sum(int(not torch.equal(a,b.detach())) for a,b in zip(initial,params))
    count=sum(p.numel() for p in params)
    if not changed:
        raise FloatingPointError("no trained parameter changed")
    # Merge ONLY the low-rank residual into a standard, strictly loadable model.
    parametrize.remove_parametrizations(model.head,"weight",leave_parametrized=True)
    model.eval().requires_grad_(False)
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    stats={"trainable_parameters":count,"changed_parameter_tensors":changed,"targets":names,
           "completed_updates":steps,"training_wall_seconds":time.monotonic()-start,
           "training_peak_allocated_vram_mib":torch.cuda.max_memory_allocated(device)/2**20
                if device.type=="cuda" else None,"loss_curve":log,
           "state_sha256":state_hash(model)}
    return model,stats


def prior_exclusions(cfg):
    lineage=cfg.get("evolution_lineage",[])
    if not isinstance(lineage,list):
        raise ValueError("invalid lineage")
    seen=set()
    for entry in lineage:
        if not isinstance(entry,dict) or not digest_ok(entry.get("parent_checkpoint_sha256")):
            raise ValueError("invalid lineage entry")
        values=entry.get("consumed_source_sha256")
        if not isinstance(values,list) or not all(digest_ok(v) for v in values):
            raise ValueError("invalid lineage sources")
        seen.update(values)
    return lineage,seen


def choose_group(trials, baseline):
    """Require complete equal-update seed groups; never select on held-out data."""
    groups=[]
    for arm in ARMS:
        rows=[r for r in trials if r["arm"]==arm and "metrics" in r]
        if {r["seed"] for r in rows}!=set(SEEDS) or len(rows)!=len(SEEDS):
            continue
        passed=[r for r in rows if eligible(r["metrics"],baseline)]
        mean={k:sum(r["metrics"][k] for r in rows)/len(rows) for k in OBJECTIVES}
        if len(passed)>=2 and eligible(mean,baseline):
            # Conservative representative: worse of the two best passing seeds,
            # not the single luckiest run.
            ordered=sorted(passed,key=lambda r:(r["metrics"]["rollout_mse"],r["seed"]))
            selected=ordered[1]
            groups.append((mean["rollout_mse"],arm,selected))
    return min(groups,key=lambda x:(x[0],x[1]))[2] if groups else None


def gate(candidate,baseline,crows,brows):
    return (eligible(candidate,baseline) and candidate["rollout_mse"]<candidate["frozen_mse"]
            and len(crows)==len(brows) and all(
                c["id"]==b["id"] and c["rollout_mse"]<=1.05*b["rollout_mse"]+1e-10
                for c,b in zip(crows,brows)))


def run(args):
    if not 1<=args.steps<=256 or not 4<=args.horizon<=128 or not 2<=args.rollout_steps<=min(16,args.horizon):
        raise ValueError("bounded updates 1–256, horizon 4–128, training rollout 2–16")
    if not math.isfinite(args.lr) or not 0<args.lr<=.01:
        raise ValueError("invalid learning rate")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.set_num_threads(1)
    base,cfg=load_checkpoint(args.checkpoint,args.sha256,args.config)
    if cfg["frames"]>64 or cfg["grid"]*cfg["grid_w"]>4096:
        raise ValueError("model exceeds bounded lab shape")
    if not 1<=args.rank<=min(base.head.weight.shape):
        raise ValueError("rank exceeds head dimensions")
    lineage,excluded=prior_exclusions(cfg)
    cases,doc=load_cases(args.manifest,cfg,args.horizon,
        splits=("train","calibration","holdout"),excluded_sources=excluded)
    base.to(args.device,dtype=torch.float32)
    original=state_hash(base)
    pixel=doc["space"]=="rgb"
    out=fresh(args.out)
    prereg={"parent_checkpoint_sha256":args.sha256,"parent_state_sha256":original,
            "manifest_sha256":sha256(args.manifest),"config":cfg,"arms":ARMS,"seeds":SEEDS,
            "updates_per_arm_seed":args.steps,"rank":args.rank,"lr":args.lr,
            "train_rollout_steps":args.rollout_steps,"eval_horizon":args.horizon,
            "sources":{k:[r["source_sha256"] for r in v] for k,v in cases.items()},
            "source_sha256":{f:sha256(Path(__file__).with_name(f)) for f in
                ("evolution.py","checkpoint_lab.py")},
            "engine_sha256":sha256(Path(__file__).parent/"engine"/"wfvideo.py"),
            "device":args.device,"python":platform.python_version(),"torch":torch.__version__,
            "source_independence_and_causality_operator_attested":True,
            "scope":"bounded autoregressive forecast training, not a visual quality benchmark"}
    write_json(out/"preregistration.json",prereg)
    baseline,brows,_=measure(base,cases["calibration"],args.horizon,pixel)
    write_json(out/"calibration-baseline.json",{"metrics":baseline,"cases":brows})
    trials=[]
    for arm in ARMS:
        for seed in SEEDS:
            path=out/f"{arm}-{seed}.json"
            try:
                model,stats=train_arm(base,cases["train"],arm,args.rank,seed,args.steps,
                                     args.rollout_steps,args.lr,pixel)
                metrics,rows,_=measure(model,cases["calibration"],args.horizon,pixel)
                trial={"arm":arm,"seed":seed,"metrics":metrics,"training":stats}
                write_json(path,{**trial,"cases":rows})
                # Private run artifacts only, never automatically committed or published.
                torch.save({"state":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                            "config":cfg},out/f"{arm}-{seed}.pt")
                del model
            except (FloatingPointError,torch.cuda.OutOfMemoryError) as e:
                trial={"arm":arm,"seed":seed,"failure":str(e)}
                write_json(path,trial)
            trials.append(trial)
            if state_hash(base)!=original:
                raise RuntimeError("parent state changed")
    selected=choose_group(trials,baseline)
    write_json(out/"selection.json",{"selected":selected,"trials":trials,
                                     "selection_split":"calibration_only"})
    hb,hrows,_=measure(base,cases["holdout"],args.horizon,pixel)
    write_json(out/"holdout-baseline.json",{"metrics":hb,"cases":hrows})
    passed=False
    hc=None
    export=None
    if selected is not None:
        source=out/f"{selected['arm']}-{selected['seed']}.pt"
        model,_=load_checkpoint(source,sha256(source))
        model.to(args.device,dtype=torch.float32)
        if state_hash(model)!=selected["training"]["state_sha256"]:
            raise RuntimeError("candidate reload differs")
        hc,crows,_=measure(model,cases["holdout"],args.horizon,pixel)
        write_json(out/"holdout-candidate.json",{"metrics":hc,"cases":crows})
        passed=gate(hc,hb,crows,hrows)
        if passed and args.export_passing:
            consumed=sorted(set(doc["training_source_sha256"]) |
                            {r["source_sha256"] for split in cases.values() for r in split})
            metadata={"parent_checkpoint_sha256":args.sha256,
                      "consumed_source_sha256":consumed,
                      "selection_sha256":sha256(out/"selection.json"),
                      "preregistration_sha256":sha256(out/"preregistration.json"),
                      "forecast_gate_only":True}
            new_cfg={**cfg,"evolution_lineage":[*lineage,metadata]}
            dest=out/"research-candidate.pt"
            torch.save({"state":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        "config":new_cfg},dest)
            export={"path":dest.name,"sha256":sha256(dest),"state_sha256":state_hash(model)}
            check,_=load_checkpoint(dest,export["sha256"])
            if state_hash(check)!=export["state_sha256"]:
                raise RuntimeError("export failed strict reload")
    if state_hash(base)!=original or sha256(args.checkpoint)!=args.sha256:
        raise RuntimeError("parent checkpoint changed")
    result={"selected":selected,"holdout_baseline":hb,"holdout_candidate":hc,
            "forecast_gate_pass":passed,"research_export":export,"parent_preserved":True,
            "visual_quality_pass":False,"promotion":False,
            "scope":prereg["scope"]}
    write_json(out/"result.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    inv=sub.add_parser("inventory")
    inv.add_argument("--root",required=True)
    inv.add_argument("--out",required=True)
    fit=sub.add_parser("fit")
    for name in ("checkpoint","sha256","manifest","out"):
        fit.add_argument("--"+name,required=True)
    fit.add_argument("--config")
    fit.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    fit.add_argument("--steps",type=int,default=32)
    fit.add_argument("--horizon",type=int,default=32)
    fit.add_argument("--rollout-steps",type=int,default=4)
    fit.add_argument("--rank",type=int,default=2)
    fit.add_argument("--lr",type=float,default=.001)
    fit.add_argument("--export-passing",action="store_true")
    args=p.parse_args(argv)
    report=inventory(args.root,args.out) if args.command=="inventory" else run(args)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
