import numpy as np, sys, torch, os
sys.path.insert(0, "/work/src")
from ref import Ref
CKPT = "/mnt/beegfs/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/model-00001-of-00001.safetensors"
r = Ref(CKPT, device="cpu")
for L in (0, 20):
    ref = r.EXP(L, "w13")[0].float().numpy()          # expert 0, (2304, 2304)
    eng = np.fromfile(f"/work/build/w13_L{L}_e0.bin", dtype=np.float16)
    eng = eng.view(np.uint16).astype(np.uint32) << 16
    eng = eng.view(np.float32).reshape(2304, 2304)
    d = np.abs(eng - ref)
    print(f"L{L} w13 expert0: max|d|={d.max():.6g} rms={np.sqrt((d**2).mean()):.6g} absmax_ref={np.abs(ref).max():.4g} absmax_eng={np.abs(eng).max():.4g}")
