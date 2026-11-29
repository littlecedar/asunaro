"""Compare the from-scratch reference against the HF oracle golden data.

Run on .35:  .venv/bin/python src/check_ref.py oracle/golden_short.pt [--steps N]
"""
import argparse, json, os, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref import Ref
import os

MODEL_DIR = os.environ.get("ASUNARO_SNAPSHOT")
if not MODEL_DIR:
    raise SystemExit("set ASUNARO_SNAPSHOT to the checkpoint snapshot directory")
CKPT = os.path.join(MODEL_DIR, os.listdir(MODEL_DIR)[0], "model-00001-of-00001.safetensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    g = torch.load(args.golden, map_location="cpu")
    ids = g["input_ids"].tolist()
    print(f"prompt tokens {len(ids)}")

    t0 = time.time()
    m = Ref(CKPT, device=args.device)
    print(f"loaded ref in {time.time()-t0:.1f}s", flush=True)

    with torch.no_grad():
        logits, hs = m.forward(ids)
        lp = logits.float().cpu()
        gold_l = g["logits_prefill_last"].float()
        print(f"prefill logits: max|d|={(lp[-1]-gold_l).abs().max():.5f} "
              f"mean|d|={(lp[-1]-gold_l).abs().mean():.6f}")
        top5 = torch.topk(lp[-1], 5)
        print("ref  top5", top5.indices.tolist(), [round(float(v), 4) for v in top5.values])
        print("gold top5", g["top5_last_prefill_ids"].tolist(), [round(float(v), 4) for v in g["top5_last_prefill_vals"]])
        gh = g["hidden_last_pos"].float()
        print(f"hidden records: ref {len(hs)} gold {gh.shape[0]}")
        n = min(len(hs), gh.shape[0])
        for i in range(n):
            d = (hs[i][-1].float().cpu() - gh[i]).abs().max()
            if i in (0, 5, 6, 18, 30, 47, n - 1):
                print(f"  layer call {i:2d}: max|d|={float(d):.5f}")

        seq = list(ids)
        got = []
        t0 = time.time()
        for _ in range(args.steps):
            lg, _ = m.forward(seq)
            nxt = int(lg[-1].argmax())
            got.append(nxt)
            seq.append(nxt)
        step_dt = (time.time() - t0) / args.steps
    want = g["continuation"].tolist()
    n = min(len(got), len(want))
    match = sum(1 for i in range(n) if got[i] == want[i])
    first_bad = next((i for i in range(n) if got[i] != want[i]), None)
    print(f"continuation match {match}/{n} first_diff={first_bad} step={step_dt:.3f}s")
    print("ref ", got)
    print("gold", want)


if __name__ == "__main__":
    main()
