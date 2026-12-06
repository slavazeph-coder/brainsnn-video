"""Failure-aware blinded whole-story evaluation and matched VBench staging."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

from .competitive import paired_bootstrap
from .v2_lab import fresh,read_json,sha256,write_json

DIMENSIONS=("overall","identity","state","geometry","motion","prompt","visual")
VBENCH=("subject_consistency","background_consistency","motion_smoothness",
        "dynamic_degree","aesthetic_quality","imaging_quality")
VBENCH_COMMIT="fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490"


def read_arm(root,story,seed,arm,n):
    rows=[]
    for i in range(n):
        folder=root/story/str(seed)/arm/f"{i:02d}"
        row=read_json(folder/"receipt.json")
        if (row["story"],row["seed"],row["arm"],row["shot"])!=(story,seed,arm,i):
            raise ValueError("receipt identity mismatch")
        if row["status"] not in ("generated","failed","blocked_after_failure"):
            raise ValueError("invalid generation outcome")
        if row["status"]=="generated":
            path=folder/"video.mp4"
            if sha256(path)!=row["receipt"]["video_sha256"]:
                raise ValueError("video receipt hash mismatch")
            rows.append(path)
        else:
            rows.append(None)
    return rows


def stage(root,out,baseline="scene_only",candidate="crumb",random_seed=20261206):
    root=Path(root).resolve(strict=True)
    plan=read_json(root/"plan.json")
    summary=read_json(root/"result.json")
    if baseline==candidate or any(a not in plan["arms"] for a in (baseline,candidate)):
        raise ValueError("two distinct plan arms required")
    if plan.get("mode")=="native":
        raise ValueError("native continuous story has different frame accounting")
    # No missing or omitted receipts; completion must match the registered denominator.
    expected=sum(len(s["shots"]) for s in plan["stories"])*len(plan["seeds"])*len(plan["arms"])
    if summary["planned_shots"]!=expected:
        raise ValueError("incomplete generation plan")
    out=fresh(out)
    private=[];public=[];matched=[]
    rng=random.Random(random_seed)
    for story in plan["stories"]:
        for seed in plan["seeds"]:
            ident=f"{story['id']}-{seed}"
            arms={a:read_arm(root,story["id"],seed,a,len(story["shots"])) for a in (baseline,candidate)}
            complete={a:all(v is not None for v in rows) for a,rows in arms.items()}
            record={"id":ident,"story":story["id"],"seed":seed,"complete":complete}
            if all(complete.values()):
                order=[baseline,candidate];rng.shuffle(order)
                record["mapping"]={"A":order[0],"B":order[1]}
                pair=out/"blind"/ident
                for label,arm in record["mapping"].items():
                    folder=pair/label;folder.mkdir(parents=True)
                    for i,path in enumerate(arms[arm]):
                        # Standardized filenames remove model labels; video metadata can still disclose identity.
                        shutil.copyfile(path,folder/f"{i:02d}.mp4")
                        matched.append({"id":ident,"shot":i,"arm":arm,"source_sha256":sha256(path)})
                public.append({"id":ident,"prompts":[s["prompt"] for s in story["shots"]],
                               "A":f"blind/{ident}/A","B":f"blind/{ident}/B",
                               "ratings":{d:None for d in DIMENSIONS}})
            private.append(record)
    # Use fresh unpredictable storage outside shared artifacts; reviewers receive only blind and ballot.
    write_json(out/"ballot.json",{"reviewer_id":"","pairs":public,
        "allowed":["A","B","tie"],"dimensions":DIMENSIONS,
        "instructions":"Watch every shot in order, compare overall and each rubric dimension."})
    write_json(out/"private-key.json",{"baseline":baseline,"candidate":candidate,
        "plan_sha256":sha256(root/"plan.json"),"pairs":private,"dimensions":DIMENSIONS})
    write_json(out/"matched.json",matched)
    return {"planned_story_pairs":len(private),"reviewable_pairs":len(public),
        "incomplete_pairs":len(private)-len(public),"scope":"whole story; no GPU evaluation run"}


def tally(key,ballots,min_reviewers=3):
    if type(min_reviewers) is not int or min_reviewers<3:
        raise ValueError("at least three reviewers")
    key=read_json(key)
    baseline,candidate=key["baseline"],key["candidate"]
    pairs=key["pairs"]
    expected={r["id"] for r in pairs if "mapping" in r}
    reviewers=set();votes={}
    for path in ballots:
        ballot=read_json(path);rid=ballot["reviewer_id"]
        if not isinstance(rid,str) or not rid.strip() or rid in reviewers:
            raise ValueError("distinct reviewer IDs required")
        reviewers.add(rid)
        seen=set()
        for row in ballot["pairs"]:
            ident=row["id"]
            if ident not in expected or ident in seen:
                raise ValueError("unexpected or duplicate ballot pair")
            seen.add(ident)
            if set(row["ratings"])!=set(DIMENSIONS) or any(x not in ("A","B","tie") for x in row["ratings"].values()):
                raise ValueError("incomplete rubric")
            votes.setdefault(ident,[]).append(row["ratings"])
        if seen!=expected:
            raise ValueError("every reviewer must assess every complete pair")
    if expected and len(reviewers)<min_reviewers:
        raise ValueError("insufficient independent reviewers (operator attestation)")
    per_story={d:{} for d in DIMENSIONS}
    valid={d:[] for d in DIMENSIONS}
    failures={"baseline_only":0,"candidate_only":0,"both":0}
    for row in pairs:
        ident=row["id"];complete=row["complete"]
        if ident in expected:
            inverse=row["mapping"]
            for d in DIMENSIONS:
                scores=[.5 if v[d]=="tie" else float(inverse[v[d]]==candidate) for v in votes[ident]]
                value=sum(scores)/len(scores);valid[d].append(value)
                per_story[d].setdefault(row["story"],[]).append(value-.5)
        else:
            if complete[candidate]:
                failures["baseline_only"]+=1;value=1.
            elif complete[baseline]:
                failures["candidate_only"]+=1;value=0.
            else:
                failures["both"]+=1;value=0. # both failed is not a success or tie
            for d in DIMENSIONS:
                per_story[d].setdefault(row["story"],[]).append(value-.5)
    if not pairs:
        raise ValueError("no planned story pairs")
    results={}
    for d in DIMENSIONS:
        clusters=[sum(v)/len(v) for v in per_story[d].values()]
        interval=paired_bootstrap(clusters)
        results[d]={"complete_pair_preference":sum(valid[d])/len(valid[d]) if valid[d] else None,
            "failure_penalized_story_cluster_preference":interval["mean"]+.5,
            "descriptive_cluster_interval":[x+.5 for x in interval["ci95"]]}
    return {"planned_pairs":len(pairs),"complete_pairs":len(expected),"reviewers":len(reviewers),
            "failures":failures,"metrics":results,"scope":"authored development stories, not a public leaderboard",
            "reviewer_independence_operator_attested":True,"promotion":False}


def stage_vbench(root,out,baseline="scene_only",candidate="crumb"):
    root=Path(root).resolve(strict=True)
    plan=read_json(root/"plan.json")
    if baseline==candidate or not {baseline,candidate}<=set(plan["arms"]):
        raise ValueError("distinct registered arms required")
    if plan.get("mode")=="native":
        raise ValueError("native story is not matched clip benchmark")
    expected=sum(len(s["shots"]) for s in plan["stories"])*len(plan["seeds"])*len(plan["arms"])
    if read_json(root/"result.json")["planned_shots"]!=expected:
        raise ValueError("run denominator mismatch")
    out=fresh(out)
    for a in (baseline,candidate):
        (out/a).mkdir()
    included=[];failed=[]
    for story in plan["stories"]:
        for seed in plan["seeds"]:
            rows={a:read_arm(root,story["id"],seed,a,len(story["shots"])) for a in (baseline,candidate)}
            for i in range(len(story["shots"])):
                ident=f"{story['id']}-{seed}-{i:02d}"
                if not all(rows[a][i] is not None for a in rows):
                    failed.append(ident);continue
                # Both arms use identical planned settings; check observed frame metadata too.
                stats=[]
                for a in rows:
                    meta=read_json(rows[a][i].parent/"receipt.json")["receipt"]["diagnostics"]
                    stats.append(tuple(meta[k] for k in ("width","height","fps","frames")))
                if stats[0]!=stats[1]:
                    raise ValueError("unmatched native clip metadata")
                for a in rows:
                    shutil.copyfile(rows[a][i],out/a/f"{ident}.mp4")
                included.append(ident)
    result={"baseline":baseline,"candidate":candidate,"included":included,"failed_pairs":failed,
        "dimensions":VBENCH,"code_sha":VBENCH_COMMIT,
        "scope":"custom input conditional on paired successful renders, not official VBench standard score"}
    write_json(out/"stage.json",result)
    return result


def vbench_commands(stage_root,checkout):
    stage_root=Path(stage_root).resolve(strict=True)
    checkout=Path(checkout).resolve(strict=True)
    doc=read_json(stage_root/"stage.json")
    if doc["code_sha"]!=VBENCH_COMMIT or not doc["included"]:
        raise ValueError("empty or invalid stage")
    git=lambda *a:subprocess.check_output(["git","-C",str(checkout),*a],text=True).strip()
    if git("rev-parse","HEAD")!=VBENCH_COMMIT or git("status","--porcelain"):
        raise ValueError("exact clean VBench checkout required")
    commands=[]
    for arm in (doc["baseline"],doc["candidate"]):
        if sorted(p.stem for p in (stage_root/arm).glob("*.mp4"))!=sorted(doc["included"]):
            raise ValueError("staged clip list differs")
        for d in VBENCH:
            commands.append([sys.executable,str(checkout/"evaluate.py"),"--mode","custom_input",
                "--dimension",d,"--videos_path",str(stage_root/arm),
                "--load_ckpt_from_local","True","--output_path",str(stage_root/"scores"/arm/d)])
    return {"commands":commands,"cwd":str(checkout),"execution":"not run; local evaluator weights required",
            "scope":doc["scope"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for cmd in ("stage","stage-vbench"):
        s=sub.add_parser(cmd)
        s.add_argument("--root",required=True);s.add_argument("--out",required=True)
        s.add_argument("--baseline",default="scene_only");s.add_argument("--candidate",default="crumb")
    t=sub.add_parser("tally");t.add_argument("--key",required=True);t.add_argument("--ballots",nargs="+",required=True);t.add_argument("--out",required=True)
    v=sub.add_parser("vbench-plan");v.add_argument("--stage-root",required=True);v.add_argument("--checkout",required=True);v.add_argument("--out",required=True)
    a=p.parse_args()
    if a.command=="stage": result=stage(a.root,a.out,a.baseline,a.candidate)
    elif a.command=="stage-vbench": result=stage_vbench(a.root,a.out,a.baseline,a.candidate)
    elif a.command=="tally":
        result=tally(a.key,a.ballots);write_json(a.out,result)
    else:
        result=vbench_commands(a.stage_root,a.checkout);write_json(a.out,result)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
