import numpy as np
e = np.fromfile("/work/build/trace_engine.bin", dtype=np.float32).reshape(-1, 2304)
r = np.fromfile("/work/build/trace_ref.bin", dtype=np.float32).reshape(-1, 2304)
n = min(e.shape[0], r.shape[0])
print("rows engine", e.shape[0], "ref", r.shape[0])
first = None
for i in range(n):
    a, b = r[i], e[i]
    cos = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
    rel = float(np.linalg.norm(a-b)/ (np.linalg.norm(a)+1e-30))
    if cos < 0.995 and first is None: first = i
    print(f"call {i:2d} cos={cos:.5f} rel_l2={rel:.5f}" + ("   <-- first below 0.995" if i == first else ""))
print("FIRST BELOW 0.995:", first)
