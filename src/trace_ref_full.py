"""Run the Python reference on the fixed prompt and save per-call last-row hidden states."""
import numpy as np, sys, torch
sys.path.insert(0, "/work/src")
from ref import Ref
CKPT = "/mnt/beegfs/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/model-00001-of-00001.safetensors"
ids = [int(x) for x in open("/work/oracle/prompt_short.txt").read().split()]
m = Ref(CKPT, device="cuda")
with torch.no_grad():
    logits, hs = m.forward(ids)
rows = np.stack([h[-1].float().cpu().numpy() for h in hs])
rows.astype(np.float32).tofile("/work/build/trace_ref.bin")
np.asarray(logits[-1].float().cpu().numpy(), dtype=np.float32).tofile("/work/build/logits_ref.bin")
print("ref rows", rows.shape)
