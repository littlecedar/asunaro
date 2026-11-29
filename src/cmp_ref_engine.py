import numpy as np
e = np.fromfile("/work/build/trace_engine.bin", dtype=np.float32).reshape(-1, 2304)
r = np.fromfile("/work/build/trace_ref.bin", dtype=np.float32).reshape(-1, 2304)
n = min(e.shape[0], r.shape[0])
print("engine rows", e.shape[0], "ref rows", r.shape[0])
out=[]
for i in range(n):
    d = np.abs(e[i]-r[i]); out.append(f"{i}:{np.sqrt((d**2).mean()):.4f}/{d.max():.2f}")
print(" ".join(out))
le = np.fromfile("/work/build/logits.bin", dtype=np.float32)
lr = np.fromfile("/work/build/logits_ref.bin", dtype=np.float32)
print("logits engine-vs-ref: max|d|", float(np.abs(le-lr).max()), "corr", float(np.corrcoef(le, lr)[0,1]))
print("engine top5", np.argsort(-le)[:5].tolist())
print("ref    top5", np.argsort(-lr)[:5].tolist())
