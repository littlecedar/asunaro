"""Compare trace_hf.pt and trace_ref.pt stage by stage."""
import torch

A = torch.load("/work/oracle/trace_hf.pt")
B = torch.load("/work/oracle/trace_ref.pt")
for k in A:
    if k == "ids":
        continue
    if k not in B:
        print(f"{k:32s} missing in ref")
        continue
    a, b = A[k].float(), B[k].float()
    while a.dim() > b.dim():
        a = a.squeeze(0)
    while b.dim() > a.dim():
        b = b.squeeze(0)
    if a.shape != b.shape:
        print(f"{k:32s} shape hf {tuple(a.shape)} ref {tuple(b.shape)}")
        continue
    d = (a - b).abs()
    print(f"{k:32s} max|d|={float(d.max()):9.4f} mean|d|={float(d.mean()):10.6f} "
          f"absmax={float(a.abs().max()):8.3f} rel={float(d.max()/(a.abs().max()+1e-9)):8.5f}")
