"""Run the pinned official Wan CLI locally with per-process CUDA peak receipts."""
import json
import os
from pathlib import Path
import runpy
import sys
import time


def main():
    checkout,receipt,*args=sys.argv[1:]
    checkout=Path(checkout).resolve(strict=True)
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("single visible CUDA GPU required; use existing conductor")
    torch.cuda.reset_peak_memory_stats()
    sys.path.insert(0,str(checkout))
    script=checkout/"generate.py"
    sys.argv=[str(script),*args]
    start=time.monotonic()
    runpy.run_path(str(script),run_name="__main__")
    torch.cuda.synchronize()
    result={"wall_seconds":time.monotonic()-start,"gpu":torch.cuda.get_device_name(0),
            "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
            "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
            "torch":torch.__version__,"cuda":torch.version.cuda,
            "scope":"cold subprocess including generation and model load; torch allocator only"}
    with Path(receipt).open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
