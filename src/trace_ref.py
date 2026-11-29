"""Trace the from-scratch reference for the same prompt, matching trace_hf.py stage names."""
import os, sys, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref import Ref, rmsnorm, BF16, F32, H, NH, D_HEAD, NKV

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "oracle", "trace_ref.pt")
CKPT = "/mnt/beegfs/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/model-00001-of-00001.safetensors"
PROMPT = (
    "Write a short, precise explanation of why the sky is blue. "
    "Mention Rayleigh scattering and the wavelength dependence. "
    "Keep it under 120 words."
)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=True,
                                  add_generation_prompt=True, return_dict=False)
    m = Ref(CKPT, device="cuda")
    trace = {}
    S = len(ids)
    pos = torch.arange(S, device="cuda")
    ids_t = torch.tensor(ids, device="cuda")

    with torch.no_grad():
        emb = m.W("model.embed_tokens.weight")[ids_t]
        x = rmsnorm(emb, m.W("model.embed_tokens.embed_norm.weight"))
        trace["embed"] = x.float().cpu()
        blocks = torch.zeros(S, 0, H, device="cuda")
        L = 0
        p = "model.layers.0."
        pn = rmsnorm(x, m.W(p + "input_layernorm.weight"))
        trace["L0.in_norm"] = pn.float().cpu()
        a = m.attn(0, pn, pn, pn, pos)
        trace["L0.attn"] = a.float().cpu()
        # ref attn returns post o_proj; HF hook is the module output too
        ca = m.static_conv(a, m.W(p + "post_attention_convolution.conv1d.weight", F32)[:, 0, :])
        trace["L0.attn_conv"] = ca.float().cpu()
        residual = ca.float()
        blocks2 = torch.cat([blocks, x.float().unsqueeze(1)], 1)
        mi = m.block_residual(m.W(p + "mlp_input.query", F32), torch.cat([blocks2, residual.unsqueeze(1)], 1))[:, 0]
        trace["L0.mlp_input"] = mi.float().cpu()
        hn = rmsnorm(mi, m.W(p + "post_attention_layernorm.weight"))
        trace["L0.post_norm"] = hn.float().cpu()
        mo = m.moe(0, hn)
        trace["L0.mlp"] = mo.float().cpu()
        mc = m.static_conv(mo, m.W(p + "post_mlp_convolution.conv1d.weight", F32)[:, 0, :])
        trace["L0.mlp_conv"] = mc.float().cpu()
        x0 = (residual + mc.float()).to(BF16)
        trace["L0.out"] = x0.float().cpu()
        blocks = blocks2
        x1, _ = m.layer(1, x0, blocks, pos)
        trace["L1.out"] = x1.float().cpu()
    trace["ids"] = torch.tensor(ids)
    torch.save(trace, OUT)
    for k, v in trace.items():
        if isinstance(v, torch.Tensor):
            print(f"{k:28s} {str(tuple(v.shape)):16s} mean {float(v.float().mean()):8.4f} absmax {float(v.abs().max()):9.3f}")


if __name__ == "__main__":
    main()
