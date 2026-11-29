import numpy as np, torch
g = torch.load("/work/oracle/trace_hf.pt")
def last(key):
    t = g[key].float()
    return t.reshape(-1, *t.shape[2:])[-1].reshape(-1).numpy() if t.dim() == 4 else t.reshape(t.shape[0], t.shape[1], -1)[0, -1].numpy()
pairs = [("05_oproj","L0.attn"),("06_attnconv","L0.attn_conv"),("07_mlpinput","L0.mlp_input"),
         ("08_postnorm","L0.post_norm"),("09_moe","L0.mlp")]
for tag, key in pairs:
    e = np.fromfile(f"/work/build/stage_{tag}.bin", dtype=np.float32)
    h = g[key].float()[0, -1].numpy()
    d = np.abs(e - h)
    print(f"{tag:12s} max|d|={d.max():8.4f} rms={np.sqrt((d**2).mean()):8.5f} absmax_hf={np.abs(h).max():7.3f} absmax_e={np.abs(e).max():7.3f}")
