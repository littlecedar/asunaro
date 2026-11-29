import numpy as np, torch
g = torch.load("/work/oracle/golden_short.pt")
h = g["hidden_last_pos"].float().numpy()[48]
h.astype(np.float32).tofile("/work/oracle/final_normed_ref.bin")
ref = g["logits_prefill_last"].float().numpy()
e = np.fromfile("/work/build/logits_headtest.bin", dtype=np.float32)
print("ref top5", np.argsort(-ref)[:5].tolist(), np.round(np.sort(ref)[::-1][:5],2).tolist())
print("head top5", np.argsort(-e)[:5].tolist(), np.round(np.sort(e)[::-1][:5],2).tolist())
print("logits max|d|", float(np.abs(e-ref).max()), "corr", float(np.corrcoef(e, ref)[0,1]))
