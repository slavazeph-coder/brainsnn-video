"""Online shared-backbone benchmark and local persistent reference memory.

No GPU dispatch, network download, or automatic promotion. The fixture benchmark
is retrieval only; external generator outputs require independent visual review.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time

from .v2_lab import fresh, read_json, sha256, write_json

WAN_COMMIT="1ea34ff48f87168174e12956e200b1d908b1c5ff"
LONGLIVE_COMMIT="d8cef331ea9375b3ec6d1de30e9317b950418021"
ARMS=("no_memory","previous","scene_only","crumb")
SEEDS=(0,1,2)
ID=re.compile(r"[a-zA-Z0-9_-]{1,64}")


@dataclass(frozen=True)
class Shot:
    prompt: str
    scene: str
    focus: str

    def __post_init__(self):
        if not isinstance(self.prompt,str) or not self.prompt.strip() or len(self.prompt)>2000:
            raise ValueError("invalid current prompt")
        if not all(isinstance(x,str) and ID.fullmatch(x) for x in (self.scene,self.focus)):
            raise ValueError("scene/focus are current disclosed user tags")


@dataclass(frozen=True)
class Reference:
    index: int
    scene: str
    focus: str
    path: Path
    digest: str


class CrumbMemory:
    """Causal bounded index of generated keyframes. No hidden annotations or future prompts.

    Scene/focus tags are provided by the current user request, not inferred visual
    facts. A stored frame is evidence of what the generator emitted, not proof
    that it correctly depicted the requested state.
    """
    def __init__(self,capacity=32):
        if type(capacity) is not int or not 1<=capacity<=128:
            raise ValueError("invalid capacity")
        self.capacity=capacity
        self.records=[]
        self.last=-1

    def observe(self,index,shot,path):
        if type(index) is not int or index<=self.last:
            raise ValueError("observations must advance")
        path=Path(path).resolve(strict=True)
        if not path.is_file():
            raise ValueError("missing observed frame")
        self.records.append(Reference(index,shot.scene,shot.focus,path,sha256(path)))
        self.records=self.records[-self.capacity:]
        self.last=index

    def erase(self):
        self.records.clear()

    def retrieve(self,index,shot,policy):
        if index!=self.last+1:
            raise ValueError("only the next online shot may query memory")
        if policy not in ARMS:
            raise ValueError("unknown memory policy")
        if policy=="no_memory" or not self.records:
            return None
        if policy=="previous":
            ref=self.records[-1]
        else:
            local=[r for r in self.records if r.scene==shot.scene]
            if policy=="crumb":
                exact=[r for r in local if r.focus==shot.focus]
                local=exact or local
            ref=local[-1] if local else None
        if ref is not None and (ref.index>=index or sha256(ref.path)!=ref.digest):
            raise ValueError("future or changed reference")
        return ref


def suite():
    """24 original development stories; these are prompts, not training data or official VBench."""
    themes=(
        ("identity","silver service robot","blue inspection cart","robotics laboratory","loading bay",
         "The same silver service robot turns toward the camera, now wearing a yellow safety stripe."),
        ("state","red tool case","green toolbox","maintenance workshop","corridor",
         "The red tool case is now open with a yellow handle; preserve its shape and location."),
        ("revisit","wooden chair","floor lamp","quiet reading room","outdoor patio",
         "The wooden chair is moved beside the window; preserve the room layout."),
        ("geometry","white pump assembly","orange valve rack","mechanical plant room","adjacent storage",
         "The same white pump assembly is viewed from the opposite side, with the pipes unchanged.")
    )
    variations=("daylight","warm evening light","overcast light","soft studio light","cool morning light","neutral overhead light")
    stories=[]
    for category,target,distractor,room,other,update in themes:
        for i,light in enumerate(variations):
            def s(prompt,scene,focus):
                return {"prompt":prompt+" Realistic continuous camera motion, "+light+".",
                        "scene":scene,"focus":focus}
            shots=[
                s(f"Establish a {target} inside a {room}.","A","target"),
                s(f"Show the {distractor} on the other side of the same {room}.","A","distractor"),
                s(f"Walk into the {other} and show a stationary cabinet.","B","other"),
                s(f"Return to the {room} and focus on the same {target} seen earlier.","A","target"),
                s(update,"A","target"),
                s(f"Show the {distractor} again from a different angle.","A","distractor"),
                s(f"Walk to the {other}, with the same cabinet visible.","B","other"),
                s(f"Revisit the {target} in its latest changed state in the {room}.","A","target"),
                s(f"Follow the wall of the {room}, focusing on the {distractor}.","A","distractor"),
                s(f"Return to the {other} and pan across the cabinet.","B","other"),
                s(f"Return to the {room}, view the {target} from a new camera angle.","A","target"),
                s(f"Finish on the same {target}, preserving its latest state and surroundings.","A","target")]
            stories.append({"id":f"{category}-{i+1:02d}","category":category,"shots":shots})
    return {"id":"crumb-persist-dev-v1","scope":"original authored development prompts; tags disclosed equally",
            "stories":stories}


def paired_bootstrap(values,seed=20261206,draws=2000):
    """Resample independent story/source clusters, never individual frames."""
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("finite nonempty paired differences required")
    rng=random.Random(seed)
    n=len(values)
    samples=sorted(sum(rng.choices(values,k=n))/n for _ in range(draws))
    return {"mean":sum(values)/n,"ci95":[samples[int(.025*draws)],samples[min(draws-1,int(.975*draws))]],
            "clusters":n,"draws":draws}


def fixture_benchmark(out):
    """Synthetic retrieval diagnostic, not rendered quality or a competitive model score.

    Each historical PPM is generated independently from a seeded state. The
    scorer knows the desired latest matching historical frame; the retrieval
    API receives only the current shot tags and previously observed files.
    """
    out=fresh(out)
    shots_by_story=suite()["stories"]
    rows=[]
    for story in shots_by_story:
        for seed in SEEDS:
            folder=out/story["id"]/str(seed)
            folder.mkdir(parents=True)
            memories={arm:CrumbMemory() for arm in ARMS}
            history={}
            hits={arm:[] for arm in ARMS}
            erase=[]; donor=[]
            for i,raw in enumerate(story["shots"]):
                shot=Shot(**raw)
                key=(shot.scene,shot.focus)
                expected=history.get(key)
                for arm,m in memories.items():
                    ref=m.retrieve(i,shot,arm)
                    if expected is not None:
                        hits[arm].append(float(ref is not None and ref.digest==expected))
                if expected is not None and i==7:
                    # Explicit scorer intervention. Keep the same request, replace
                    # the retrieved evidence with an unrelated generated frame.
                    m=memories["crumb"]
                    saved=list(m.records)
                    m.erase()
                    erased=m.retrieve(i,shot,"crumb")
                    erase.append(float(erased is not None and erased.digest==expected))
                    m.records=saved
                    wrong=next(r for r in saved if r.scene!=shot.scene)
                    replaced=Reference(saved[-1].index,shot.scene,shot.focus,wrong.path,wrong.digest)
                    m.records=[r for r in saved if (r.scene,r.focus)!=key]+[replaced]
                    swapped=m.retrieve(i,shot,"crumb")
                    donor.append(float(swapped is not None and swapped.digest==expected))
                    m.records=saved
                # Actual bytes are scorer-generated observed fixtures. Their
                # appearance is not supplied to retrieval except via the files.
                rng=random.Random(f"{story['id']}:{seed}:{i}")
                pixels=bytes(rng.randrange(256) for _ in range(8*8*3))
                path=folder/f"{i:02d}.ppm"
                path.write_bytes(b"P6\n8 8\n255\n"+pixels)
                digest=sha256(path)
                history[key]=digest
                for m in memories.values():
                    m.observe(i,shot,path)
            rows.append({"story":story["id"],"category":story["category"],"seed":seed,
                "queries":len(hits["crumb"]),"recall":{k:sum(v)/len(v) for k,v in hits.items()},
                "erased_recall":sum(erase)/len(erase),"donor_recall":sum(donor)/len(donor)})
    summary={arm:sum(r["recall"][arm] for r in rows)/len(rows) for arm in ARMS}
    clusters=[]
    for story in shots_by_story:
        subset=[r for r in rows if r["story"]==story["id"]]
        clusters.append(sum(r["recall"]["crumb"]-r["recall"]["scene_only"] for r in subset)/len(subset))
    result={"scope":"synthetic exact-reference selection only; no Wan/LongLive inference or visual quality",
        "stories":len(shots_by_story),"seed_story_runs":len(rows),
        "revisit_queries":sum(r["queries"] for r in rows),"recall":summary,
        "crumb_minus_scene_only":paired_bootstrap(clusters),
        "interval_scope":"descriptive repeated authored templates; not a population confidence interval",
        "erased_recall":sum(r["erased_recall"] for r in rows)/len(rows),
        "donor_recall":sum(r["donor_recall"] for r in rows)/len(rows),
        "gpu_runs":0,"promotion":False}
    write_json(out/"rows.json",rows)
    write_json(out/"result.json",result)
    return result


def plan(profile):
    data=suite()
    stories=data["stories"][:1] if profile=="smoke" else data["stories"]
    seeds=SEEDS[:1] if profile=="smoke" else SEEDS
    frames=49 if profile=="smoke" else 121
    selected=[{**s,"shots":s["shots"][:4] if profile=="smoke" else s["shots"]} for s in stories]
    return {"suite":data["id"],"profile":profile,"stories":selected,"seeds":list(seeds),"arms":list(ARMS),
        "backbone":{"model":"Wan-AI/Wan2.2-TI2V-5B","code_sha":WAN_COMMIT,
                    "width":1280,"height":704,"fps":24,"frames":frames,
                    "solver":"unipc","steps":50,"shift":5.0,"guide":5.0,
                    "offload":True,"t5_cpu":True,"convert_model_dtype":True},
        "planned_shots":sum(len(s["shots"]) for s in selected)*len(seeds)*len(ARMS),
        "information_policy":"current prompt/tags and actual past generated frames only",
        "scope":"development, not VBench or LongStory-Online"}


def validate_plan(doc):
    if doc.get("profile") not in ("smoke","development") or doc!=plan(doc["profile"]):
        raise ValueError("plan differs from frozen authored profile")
    return doc


def verify_weights(root,manifest):
    root=Path(root).resolve(strict=True)
    doc=read_json(manifest)
    if doc.get("model")!="Wan-AI/Wan2.2-TI2V-5B" or not re.fullmatch(r"[0-9a-f]{40}",doc.get("revision","")):
        raise ValueError("pin exact model snapshot revision")
    recorded=doc["files"]
    if not isinstance(recorded,dict) or not recorded:
        raise ValueError("full snapshot hash manifest required")
    actual={str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and not
            any(part.startswith(".") for part in p.relative_to(root).parts)}
    if actual!=set(recorded):
        raise ValueError("snapshot file set differs")
    for name,digest in sorted(recorded.items()):
        if not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest) or sha256(root/name)!=digest:
            raise ValueError(f"weight/config hash mismatch: {name}")
    return doc["revision"]


def snapshot_manifest(root,revision,out):
    if not re.fullmatch(r"[0-9a-f]{40}",revision):
        raise ValueError("exact 40-character upstream model revision required")
    root=Path(root).resolve(strict=True)
    files={str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob("*")) if p.is_file()
           and not any(part.startswith(".") for part in p.relative_to(root).parts)}
    if not files:
        raise ValueError("empty model snapshot")
    doc={"model":"Wan-AI/Wan2.2-TI2V-5B","revision":revision,"files":files,
         "revision_provenance":"operator attests local snapshot corresponds to pinned upstream revision"}
    write_json(out,doc)
    return {"files":len(files),"manifest":str(out)}


def wan_arguments(cfg,weights,shot,seed,dest,ref):
    args=["--task","ti2v-5B","--size",f"{cfg['width']}*{cfg['height']}",
          "--frame_num",str(cfg["frames"]),"--ckpt_dir",str(weights),
          "--offload_model","True","--t5_cpu","--convert_model_dtype",
          "--sample_solver",cfg["solver"],"--sample_steps",str(cfg["steps"]),
          "--sample_shift",str(cfg["shift"]),"--sample_guide_scale",str(cfg["guide"]),
          "--base_seed",str(seed),"--prompt",shot.prompt,"--save_file",str(dest)]
    if ref is not None:
        args.extend(["--image",str(ref.path)])
    return args


def extract_last(video,dest):
    # Decode in order; update one output image on each frame; final image is last.
    subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(video),
                    "-map","0:v:0","-fps_mode","passthrough","-update","1",str(dest)],
                   check=True,capture_output=True,timeout=120)
    if not dest.is_file():
        raise ValueError("no decoded reference frame")


class WanBackend:
    def __init__(self,checkout,weights,weight_manifest,config,timeout):
        self.checkout=Path(checkout).resolve(strict=True)
        self.weights=Path(weights).resolve(strict=True)
        self.config=config
        self.timeout=timeout
        git=lambda *args: subprocess.check_output(["git","-C",str(self.checkout),*args],text=True).strip()
        if git("rev-parse","HEAD")!=WAN_COMMIT or git("status","--porcelain"):
            raise ValueError("Wan checkout must be exact pinned clean commit")
        self.revision=verify_weights(self.weights,weight_manifest)
        self.identity={"model":config["model"],"code_sha":WAN_COMMIT,"model_revision":self.revision,
                       "weight_manifest_sha256":sha256(weight_manifest)}
    def generate(self,shot,seed,folder,ref):
        from .v2_lab import inspect_clip
        dest=(folder/"video.mp4").resolve()
        resource=(folder/"resource.json").resolve()
        worker=Path(__file__).with_name("wan_worker.py").resolve()
        args=wan_arguments(self.config,self.weights,shot,seed,dest,ref)
        with (folder/"generation.log").open("x") as log:
            subprocess.run([sys.executable,str(worker),str(self.checkout),str(resource),*args],
                           cwd=self.checkout,stdout=log,stderr=subprocess.STDOUT,check=True,
                           timeout=self.timeout)
        stats=inspect_clip(dest)
        cfg=self.config
        if (stats["width"],stats["height"],stats["fps"],stats["frames"])!=(cfg["width"],cfg["height"],str(cfg["fps"]),cfg["frames"]):
            raise ValueError("native video shape, cadence or frame count differs")
        last=folder/"last.png"
        extract_last(dest,last)
        return last,{"video_sha256":stats["sha256"],"video":str(dest),
                    "diagnostics":stats,"resources":read_json(resource)}


def run_online(doc,backend,out):
    """Run full frozen plan. Never give a backend a story object or future shot list."""
    validate_plan(doc)
    out=fresh(out)
    write_json(out/"plan.json",doc)
    write_json(out/"backend.json",backend.identity)
    rows=[]
    for story in doc["stories"]:
        for seed in doc["seeds"]:
            for arm in doc["arms"]:
                memory=CrumbMemory()
                blocked=False
                for i,raw in enumerate(story["shots"]):
                    folder=out/story["id"]/str(seed)/arm/f"{i:02d}"
                    folder.mkdir(parents=True)
                    shot=Shot(**raw)
                    row={"story":story["id"],"seed":seed,"arm":arm,"shot":i}
                    if blocked:
                        row["status"]="blocked_after_failure"
                    else:
                        start=time.monotonic()
                        try:
                            ref=memory.retrieve(i,shot,arm)
                            row["reference"]=None if ref is None else {"index":ref.index,"sha256":ref.digest}
                            # Identical per-shot random seeds across arms.
                            last,receipt=backend.generate(shot,seed*1000+i,folder,ref)
                            memory.observe(i,shot,last)
                            row.update({"status":"generated","receipt":receipt})
                        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
                            row.update({"status":"failed","error_type":type(e).__name__,"error":str(e)})
                            blocked=True
                        row["end_to_end_seconds"]=time.monotonic()-start
                    rows.append(row)
                    write_json(folder/"receipt.json",row)
    counts={arm:{status:sum(r["arm"]==arm and r["status"]==status for r in rows)
            for status in ("generated","failed","blocked_after_failure")} for arm in doc["arms"]}
    if len(rows)!=doc["planned_shots"]:
        raise RuntimeError("planned denominator mismatch")
    result={"backend":backend.identity,"planned_shots":len(rows),"counts":counts,
            "quality_review_pending":True,"promotion":False}
    write_json(out/"result.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    fixture=sub.add_parser("fixture")
    fixture.add_argument("--out",required=True)
    pl=sub.add_parser("plan")
    pl.add_argument("--profile",choices=("smoke","development"),default="smoke")
    pl.add_argument("--out",required=True)
    snap=sub.add_parser("snapshot")
    for name in ("root","revision","out"):
        snap.add_argument("--"+name,required=True)
    wan=sub.add_parser("wan")
    for name in ("plan","checkout","weights","weight-manifest","out"):
        wan.add_argument("--"+name,required=True)
    wan.add_argument("--timeout",type=int,default=1200)
    wan.add_argument("--execute-on-authorized-conductor",action="store_true")
    wan.add_argument("--allow-full-development-budget",action="store_true")
    a=p.parse_args(argv)
    if a.command=="fixture":
        result=fixture_benchmark(a.out)
    elif a.command=="plan":
        result=plan(a.profile);write_json(a.out,result)
    elif a.command=="snapshot":
        result=snapshot_manifest(a.root,a.revision,a.out)
    else:
        if not a.execute_on_authorized_conductor or not 60<=a.timeout<=3600:
            p.error("explicit authorized conductor execution and timeout 60–3600 required")
        doc=validate_plan(read_json(a.plan))
        if doc["profile"]=="development" and not a.allow_full_development_budget:
            p.error("3456-shot development profile requires explicit separate budget approval")
        backend=WanBackend(a.checkout,a.weights,a.weight_manifest,doc["backbone"],a.timeout)
        result=run_online(doc,backend,a.out)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
