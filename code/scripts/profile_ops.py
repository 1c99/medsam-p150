"""Per-op profile of one MedSAM stage on the device.

sim mode (now, on ttsim): wraps every ttnn op the port calls and records call count and host wall time per op.
Sim wall time measures the simulator, not a p150. It only says which ops the simulator spends time in.

hw mode (later, on a p150): runs the same stage under the tt-metal device profiler, which writes per-op
device kernel time to $TT_METAL_HOME/generated/profiler/reports/<date>/ops_perf_results_*.csv:
  TT_METAL_DEVICE_PROFILER=1 python -m tracy -r -p -v code/scripts/profile_ops.py --mode hw --stage block00
then read the DEVICE KERNEL DURATION [ns] column. Fast dispatch (unset TT_METAL_SLOW_DISPATCH_MODE) is required.

  code/scripts/sim.sh code/scripts/profile_ops.py --stage block00 --profile fast --out eval/sim_ops_block00_fast.json
"""

import argparse
import functools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import ttnn

OPS = ("linear", "matmul", "layer_norm", "softmax", "gelu", "add", "multiply", "concat", "slice", "pad",
       "permute", "reshape", "to_layout", "to_memory_config", "conv2d", "relu", "transpose")
GOLDENS = Path(__file__).resolve().parents[2] / "eval" / "goldens"


class OpRecorder:
    """Synchronizes the device after every op, so each op's time is its own and not the queue's."""

    def __init__(self, device):
        self.device = device
        self.calls = defaultdict(int)
        self.seconds = defaultdict(float)
        self._orig = {}

    def _wrap(self, owner, name, label):
        fn = getattr(owner, name)
        self._orig[(owner, name)] = fn

        @functools.wraps(fn)
        def timed(*a, **k):
            t = time.perf_counter()
            try:
                out = fn(*a, **k)
                ttnn.synchronize_device(self.device)
                return out
            finally:
                self.calls[label] += 1
                self.seconds[label] += time.perf_counter() - t

        setattr(owner, name, timed)

    def __enter__(self):
        for name in OPS:
            self._wrap(ttnn, name, name)
        self._wrap(ttnn.transformer, "scaled_dot_product_attention", "sdpa")
        return self

    def __exit__(self, *exc):
        for (owner, name), fn in self._orig.items():
            setattr(owner, name, fn)

    def report(self) -> dict:
        rows = sorted(self.calls, key=lambda k: -self.seconds[k])
        return {k: {"calls": self.calls[k], "sim_wall_s": round(self.seconds[k], 2)} for k in rows}


def main():
    from tt_medsam.reference.model import MedSAMReference
    from tt_medsam.tt.common import open_device, to_device
    from tt_medsam.tt.model import TtMedSAM
    from tt_medsam.tt.profiles import PROFILES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="block00", help="blockNN, neck, decoder")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="fast")
    ap.add_argument("--mode", choices=["sim", "hw"], default="sim")
    ap.add_argument("--sample", default="spleen_10_z026")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    g = GOLDENS / args.sample
    device = open_device()
    try:
        model = TtMedSAM(MedSAMReference(precision="fp32"), device, PROFILES[args.profile])
        if args.stage.startswith("block"):
            i = int(args.stage[5:])
            prev = "encoder.block00.in" if i == 0 else f"encoder.block{i - 1:02d}"
            x = to_device(torch.from_numpy(np.load(g / f"{prev}.npy")).reshape(1, 4096, 768), device)
            run = lambda: model.encoder.block(i, x)
        elif args.stage == "neck":
            x = to_device(torch.from_numpy(np.load(g / "encoder.block11.npy")).reshape(1, 4096, 768), device)
            run = lambda: model.encoder.run_neck(x)
        elif args.stage == "decoder":
            emb = model.upload_embedding(torch.from_numpy(np.load(g / "encoder.neck.npy")))
            boxes = torch.from_numpy(np.load(g / "input.boxes.npy"))
            run = lambda: model.decode(emb, boxes)
        else:
            raise SystemExit(f"unknown stage {args.stage}")
        run()
        with OpRecorder(device) as rec:
            t = time.perf_counter()
            run()
            total = time.perf_counter() - t
    finally:
        ttnn.close_device(device)
    report = {"stage": args.stage, "profile": args.profile, "mode": args.mode, "warm_run_sim_wall_s": round(total, 2),
              "note": "sim wall time on ttsim, not p150 latency", "ops": rec.report()}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
