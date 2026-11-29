import numpy as np, torch
g = torch.load("/work/oracle/golden_short.pt")
ref0 = g["logits_prefill_last"].float().numpy()
eng0 = np.fromfile("/work/build/logits_s0.bin", dtype=np.float32)
# 1. step-0 instrument
t1r, t1e = int(np.argmax(ref0)), int(np.argmax(eng0))
top20r = set(np.argsort(-ref0)[:20].tolist()); top20e = set(np.argsort(-eng0)[:20].tolist())
idx = np.argsort(-ref0)[:20]
print(f"step0 top1 ref={t1r} eng={t1e} agree={t1r==t1e}")
print(f"step0 top20 overlap={len(top20r & top20e)}/20")
print(f"step0 max|d| over ref-top20={np.abs(ref0[idx]-eng0[idx]).max():.4f}")
print(f"step0 cosine={float(np.dot(ref0,eng0)/(np.linalg.norm(ref0)*np.linalg.norm(eng0))):.6f}")
# 2. margins at diverging steps
cont = g["continuation"].tolist()
print("\nstep  ref_top1  ref_margin(ref_1 - ref_2)  engine_top1  noise(max|d| over ref-top20)")
for i in range(min(32, len(g["logits_steps"]))):
    r = g["logits_steps"][i].float().numpy()
    try:
        e = np.fromfile(f"/work/build/logits_s{i}.bin", dtype=np.float32)
    except FileNotFoundError:
        print(f"{i}: engine logits missing"); continue
    o = np.argsort(-r)
    margin = float(r[o[0]] - r[o[1]])
    idx = o[:20]
    noise = float(np.abs(r[idx]-e[idx]).max())
    et = int(np.argmax(e))
    flag = "" if et == int(o[0]) else "  <-- DIVERGES"
    print(f"{i:3d}  {int(o[0]):8d}  {margin:9.3f}  {et:10d}  {noise:8.3f}{flag}")
