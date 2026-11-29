import numpy as np, torch
g = torch.load("/work/oracle/trace_hf.pt")
if "L2.router" not in g:
    print("L2.router absent"); raise SystemExit
logits = g["L2.router"].float()[-1].numpy()
from safetensors import safe_open


def _ckpt():
    import os
    p = os.environ.get("ASUNARO_CKPT")
    if not p:
        raise SystemExit("set ASUNARO_CKPT to the model .safetensors path")
    return p


with safe_open(_ckpt(), "pt") as f:
    bias = f.get_tensor("model.llm.layers.2.mlp.gate.bias").float().numpy()
sc = 1/(1+np.exp(-logits)); v = sc + bias
order = np.argsort(-v)
print("top12 ids", order[:12].tolist())
print("top12 scores", np.round(v[order[:12]],4).tolist())
print("gap 8th-9th", float(v[order[7]] - v[order[8]]))
