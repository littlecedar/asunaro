import numpy as np, torch
g = torch.load("/work/oracle/trace_hf.pt")
def last(key):
    t = g[key].float()
    if t.dim() == 3: return t[0, -1].numpy()
    if t.dim() == 4: return t[0, :, -1, :].numpy().reshape(-1)
    return t.numpy()
pairs = [("P2_base","L6.attn_input@2"),("P2_msg0","L6.attn_input@2"),("P2_postgate_q","L6.qgate@2"),
         ("P2_postgate_k","L6.kgate@2"),("P2_postgate_v","L6.vgate@2"),("P2_normed_q","L6.normed_q@2")]
for tag,key in pairs:
    if key not in g: print(key,"absent"); continue
    try: e = np.fromfile(f"/work/build/stage_{tag}.bin", dtype=np.float32)
    except FileNotFoundError: print(tag,"missing"); continue
    h = last(key)
    if h.shape != e.shape: print(f"{tag}: shape ref {h.shape} eng {e.shape}"); continue
    d = np.abs(e-h)
    print(f"{tag:14s} vs {key:20s} max|d|={d.max():8.4f} rms={np.sqrt((d**2).mean()):8.5f} absmax_ref={np.abs(h).max():7.3f} absmax_e={np.abs(e).max():7.3f}")
