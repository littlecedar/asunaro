import numpy as np, torch
g = torch.load("/work/oracle/golden_short.pt")
ref = g["logits_steps"][7].float().numpy()          # logits that produced token 8
cached = np.fromfile("/work/build/logits_step7.bin", dtype=np.float32)
fresh  = np.fromfile("/work/build/logits.bin", dtype=np.float32)
def rep(tag, a, b):
    d = np.abs(a-b)
    print(f"{tag}: max|d|={d.max():8.3f} rms={np.sqrt((d**2).mean()):7.3f} corr={np.corrcoef(a,b)[0,1]:.5f} argmax {np.argmax(a)} vs {np.argmax(b)}")
print("ref top5", np.argsort(-ref)[:5].tolist(), np.round(np.sort(ref)[::-1][:5],2).tolist())
print("cached top5", np.argsort(-cached)[:5].tolist(), np.round(np.sort(cached)[::-1][:5],2).tolist())
print("fresh  top5", np.argsort(-fresh)[:5].tolist(), np.round(np.sort(fresh)[::-1][:5],2).tolist())
rep("engine cached vs ref", cached, ref)
rep("engine fresh  vs ref", fresh, ref)
rep("cached vs fresh", cached, fresh)
