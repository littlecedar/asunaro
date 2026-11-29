import numpy as np, torch
g = torch.load("/work/oracle/trace_hf.pt")
m = g["msg_input@1"].float()[0, -1].numpy()   # (4,H) last token
for q in range(4):
    e = np.fromfile(f"/work/build/stage_P2_msg{q}.bin", dtype=np.float32)
    d = np.abs(e - m[q])
    print(f"msg{q}: max|d|={d.max():8.4f} rms={np.sqrt((d**2).mean()):8.5f} absmax_ref={np.abs(m[q]).max():7.3f} absmax_e={np.abs(e).max():7.3f} cos={float(np.dot(e,m[q])/(np.linalg.norm(e)*np.linalg.norm(m[q])+1e-9)):.4f}")
