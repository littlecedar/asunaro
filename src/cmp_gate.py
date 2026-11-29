import numpy as np, torch
g = torch.load("/work/oracle/trace_hf.pt")
for tag,key in (("P2_g","L6.gate_down@1"),("P2_forget","L6.gate_forget@1"),("P2_gain","L6.gate_gain@1"),
                ("P2_postgate_q","L6.qgate@1"),("P2_normed_q","L6.normed_q@2")):
    if key not in g: print(key,"absent"); continue
    h = g[key].float()[0,-1].numpy()
    e = np.fromfile(f"/work/build/stage_{tag}.bin", dtype=np.float32)
    d = np.abs(e-h)
    note = " (post-tanh vs pre-tanh)" if "forget" in tag or "gain" in tag else ""
    print(f"{tag:14s} vs {key:16s} max|d|={d.max():9.4f} rms={np.sqrt((d**2).mean()):8.5f} absmax_ref={np.abs(h).max():7.3f} absmax_e={np.abs(e).max():7.3f}{note}")
