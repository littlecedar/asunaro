import numpy as np, torch
g = torch.load("/work/oracle/trace_hf.pt")
def last2d(key):
    t = g[key].float()
    return t[0, -1].numpy() if t.dim() == 3 else t[0, :, -1, :].numpy().reshape(-1)
pairs = [("L5_attn_input","L5.attn_input"),("L5_q","L5.q_proj"),("L5_k","L5.k_proj"),("L5_v","L5.v_proj"),("L5_att","L5.attn")]
for tag,key in pairs:
    try:
        e = np.fromfile(f"/work/build/stage_{tag}.bin", dtype=np.float32)
    except FileNotFoundError:
        print(tag,"missing"); continue
    h = last2d(key)
    d = np.abs(e-h)
    print(f"{tag:14s} max|d|={d.max():9.4f} rms={np.sqrt((d**2).mean()):8.4f} absmax_ref={np.abs(h).max():7.3f} absmax_e={np.abs(e).max():7.3f}")
