import numpy as np, torch
g = torch.load("/work/oracle/golden_short.pt")
ref = g["logits_prefill_last"].float().numpy()
e = np.fromfile("/work/build/logits.bin", dtype=np.float32)
t5r = np.argsort(-ref)[:5]; t5e = np.argsort(-e)[:5]
print("ref top5", t5r.tolist(), np.round(ref[t5r],3).tolist())
print("eng top5", t5e.tolist(), np.round(e[t5e],3).tolist())
d = np.abs(e - ref)
print("logits max|d|", float(d.max()), "rms", float(np.sqrt((d**2).mean())), "corr", float(np.corrcoef(e, ref)[0,1]))
gh = torch.load("/work/oracle/golden_short.pt")["hidden_last_pos"].float().numpy()
ee = np.fromfile("/work/build/trace_engine.bin", dtype=np.float32).reshape(-1,2304)
for i in (44,45,46,47):
    dd = np.abs(gh[i+1]-ee[i]); print(f"call {i} max|d|={dd.max():.3f} rms={np.sqrt((dd**2).mean()):.4f}")
