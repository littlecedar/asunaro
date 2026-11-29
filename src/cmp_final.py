import numpy as np, torch
g = torch.load("/work/oracle/golden_short.pt")
gh = g["hidden_last_pos"].float().numpy()[48]
for tag in ("final_normed","final_pre_norm"):
    try:
        e = np.fromfile(f"/work/build/stage_{tag}.bin", dtype=np.float32)
    except FileNotFoundError:
        print(tag,"missing"); continue
    d = np.abs(gh-e)
    print(f"{tag}: max|d|={d.max():.3f} rms={np.sqrt((d**2).mean()):.4f} absmax_ref={np.abs(gh).max():.2f} absmax_e={np.abs(e).max():.2f}")
    ref = g["logits_prefill_last"].float().numpy()
    import torch as T
    # project both hidden rows through the reference logits axis is not possible; report cosine
for tag in ("final_normed",):
    try: e = np.fromfile(f"/work/build/stage_{tag}.bin", dtype=np.float32)
    except FileNotFoundError: continue
    print("cos(hidden_ref, hidden_engine)", float(np.dot(gh,e)/(np.linalg.norm(gh)*np.linalg.norm(e))))
