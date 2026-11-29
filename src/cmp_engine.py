import numpy as np, torch
g = torch.load("/work/oracle/golden_short.pt")["hidden_last_pos"].float().numpy()
e = np.fromfile("/work/build/trace_engine.bin", dtype=np.float32).reshape(-1, 2304)
out=[]
for i in range(e.shape[0]):
    d = np.abs(g[i+1]-e[i]); out.append(f"{i}:{np.sqrt((d**2).mean()):.3f}")
print(" ".join(out))
