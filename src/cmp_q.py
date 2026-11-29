import numpy as np
for tag in ("02_q","03_k"):
    a = np.fromfile(f"/work/build/stage_{tag}.bin", dtype=np.float32)
    print(tag, "absmax", np.abs(a).max(), "rms", np.sqrt((a**2).mean()), "nan", np.isnan(a).sum())
