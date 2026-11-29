import numpy as np, torch
g = torch.load("/work/oracle/trace_hf.pt")
q = g["L0.attn.q_proj"].float()[0].numpy()        # (24,45,128)
k = g["L0.attn.k_proj"].float()[0].numpy()        # (8,45,128)
v = g["L0.attn.v_proj"].float()[0].numpy()
pb = g["L0.attn.relative_position_bias"].float()[0].numpy()   # (24,45,45)
snk = g["L0.attn.sink_proj"].float()[0].numpy()   # (45,24)
i = 44
out = np.zeros((24,128))
for h in range(24):
    hkv = h//3
    logits = (q[h,i] @ k[hkv,:i+1].T) / np.sqrt(128.0) + pb[h,i,:i+1]
    w = np.exp(logits - logits.max()); w /= (w.sum() + np.exp(snk[i,h]-logits.max()))
    out[h] = w @ v[hkv,:i+1]
ref = out.reshape(-1)
e = np.fromfile("/work/build/stage_04_att.bin", dtype=np.float32)
print("shape", e.shape, ref.shape)
d = np.abs(e-ref)
print("attention(last row) engine vs np-from-HF-inputs: max|d|", float(d.max()), "rms", float(np.sqrt((d**2).mean())), "ref absmax", float(np.abs(ref).max()), "engine absmax", float(np.abs(e).max()))
