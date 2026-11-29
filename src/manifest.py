"""Emit build/manifest.txt: engine tensor list with absolute offsets into the safetensors file.

Lines:
  T <name> <dtype> <d0,d1,...> <abs_offset> <nbytes>
  E <layer> <w13|w2> <nvfp4|mxfp8> <d0,d1,d2> <off_w> <off_s> <off_a> <off_d> <nbytes_w>

dtype is one of bf16/f32. Expert rows point at the packed tensors; off_a/off_d are -1 for mxfp8.
"""
import json, os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref import hf_name  # noqa: E402

CKPT = "/mnt/beegfs/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/model-00001-of-00001.safetensors"
OUT = os.path.join(HERE, "..", "build", "manifest.txt")


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else CKPT
    with open(ckpt, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    lim = {"BF16": ("bf16", 2), "F32": ("f32", 4)}
    rows, seen = [], set()
    for name, info in hdr.items():
        if name.startswith("__"):
            continue
        if name.startswith("model.visual.") or "mtp" in name or ".mlp.experts." in name:
            continue
        dt = info["dtype"]
        if dt not in lim:
            print("skip dtype", dt, name)
            continue
        hf = hf_name(name)
        if hf in seen:
            print("dup", hf)
        seen.add(hf)
        kind, _ = lim[dt]
        off = base + info["data_offsets"][0]
        nb = info["data_offsets"][1] - info["data_offsets"][0]
        dims = ",".join(str(d) for d in info["shape"])
        rows.append(f"T\t{hf}\t{kind}\t{dims}\t{off}\t{nb}")
    for layer in range(24):
        for which, dims in (("w13_weight", None), ("w2_weight", None)):
            p = f"model.llm.layers.{layer}.mlp.experts.{which}"
            w, s = hdr[p], hdr[p + "_scale"]
            amax = hdr.get(p + "_amax")
            den = hdr.get(p + "_outer_scale_denominator")
            quant = "nvfp4" if amax is not None else "mxfp8"
            d0, d1, d2 = w["shape"]
            cols = d2 * 2 if quant == "nvfp4" else d2
            kind = "w13" if which.startswith("w13") else "w2"
            dims = f"{d0},{d1},{cols}"
            ow = base + w["data_offsets"][0]
            os_ = base + s["data_offsets"][0]
            oa = base + amax["data_offsets"][0] if amax is not None else -1
            od = base + den["data_offsets"][0] if den is not None else -1
            rows.append(f"E\t{layer}\t{kind}\t{quant}\t{dims}\t{ow}\t{os_}\t{oa}\t{od}\t{w['data_offsets'][1]-w['data_offsets'][0]}")
    with open(OUT, "w") as f:
        f.write("# tensor manifest for asunaro (offsets into model-00001-of-00001.safetensors)\n")
        f.write("\n".join(rows) + "\n")
    print(f"wrote {OUT}: {len(rows)} rows")


if __name__ == "__main__":
    main()
