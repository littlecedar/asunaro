import numpy as np, torch
g = torch.load("/work/oracle/trace_hf.pt")
logits = g["L0.router"].float()[-1].numpy()          # last token, 128 logits
from safetensors import safe_open
with safe_open("/mnt/beegfs/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/model-00001-of-00001.safetensors", "pt") as f:
    bias = f.get_tensor("model.llm.layers.0.mlp.gate.bias").float().numpy()
sc = 1/(1+np.exp(-logits))
sel = np.argsort(-(sc+bias))[:8]
w = sc[sel]; w = w/w.sum()*8.0
ei = np.fromfile("/work/build/stage_13_router.bin", dtype=np.int32)
ew = np.fromfile("/work/build/stage_14_wsel.bin", dtype=np.float32)
print("ref idx", sorted(sel.tolist()))
print("eng idx", sorted(ei.tolist()))
print("set match", set(sel.tolist()) == set(ei.tolist()))
print("ref w", np.round(w,4))
print("eng w", np.round(ew,4))
