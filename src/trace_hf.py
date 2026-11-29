"""Trace HF internals for the fixed prompt: per-layer stage outputs at every position."""
import os, sys, torch
from transformers import AutoTokenizer, Inkling2LoopForCausalLM

MODEL = "thinkingmachines/Inkling-2-Mini"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "oracle", "trace_hf.pt")

PROMPT = (
    "Write a short, precise explanation of why the sky is blue. "
    "Mention Rayleigh scattering and the wavelength dependence. "
    "Keep it under 120 words."
)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=True,
                                  add_generation_prompt=True, return_dict=False)
    m = Inkling2LoopForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    tm = m.model
    trace = {}
    hooks = []

    def h(name):
        def fn(mod, inp, out):
            if isinstance(out, tuple):
                out = out[0]
            trace[name] = out.detach().float().cpu()
        return fn

    # embedding
    hooks.append(tm.embed_tokens.register_forward_hook(h("embed")))
    L = tm.layers[0]
    hooks.append(L.input_layernorm.register_forward_hook(h("L0.in_norm")))
    hooks.append(L.self_attn.register_forward_hook(h("L0.attn")))
    hooks.append(L.post_attention_convolution.register_forward_hook(h("L0.attn_conv")))
    hooks.append(L.mlp_input.register_forward_hook(h("L0.mlp_input")))
    hooks.append(L.post_attention_layernorm.register_forward_hook(h("L0.post_norm")))
    hooks.append(L.mlp.register_forward_hook(h("L0.mlp")))
    hooks.append(L.post_mlp_convolution.register_forward_hook(h("L0.mlp_conv")))
    hooks.append(L.register_forward_hook(h("L0.out")))
    for name, mod in L.self_attn.named_children():
        hooks.append(mod.register_forward_hook(h(f"L0.attn.{name}")))
    # router of layer 0
    L0gate = L.mlp.gate
    hooks.append(L0gate.register_forward_hook(h("L0.router")))
    # layer 1
    L1 = tm.layers[1]
    hooks.append(L1.register_forward_hook(h("L1.out")))
    counts = {}
    def hcall(name, pick):
        def fn(mod, inp, out):
            c = counts.get(name, 0) + 1
            counts[name] = c
            if c == pick:
                if isinstance(out, tuple): out = out[0]
                trace[f"{name}@{pick}"] = out.detach().float().cpu()
        return fn
    L6 = tm.layers[6]
    hooks.append(tm.message_input.register_forward_hook(hcall("msg_input", 1)))
    hooks.append(L6.register_forward_hook(hcall("L6.out", 2)))
    hooks.append(L6.attention_input.register_forward_hook(hcall("L6.attn_input", 2)))
    hooks.append(L6.q_message_gate.register_forward_hook(hcall("L6.qgate", 1)))
    hooks.append(L6.k_message_gate.register_forward_hook(hcall("L6.kgate", 1)))
    hooks.append(L6.v_message_gate.register_forward_hook(hcall("L6.vgate", 1)))
    hooks.append(L6.mlp_message_gate.register_forward_hook(hcall("L6.mlpgate", 1)))
    hooks.append(L6.input_layernorm.register_forward_hook(hcall("L6.normed_q", 2)))
    hooks.append(L6.q_message_gate.down_proj.register_forward_hook(hcall("L6.gate_down", 1)))
    hooks.append(L6.q_message_gate.forget_gate_proj.register_forward_hook(hcall("L6.gate_forget", 1)))
    hooks.append(L6.q_message_gate.message_gate_proj.register_forward_hook(hcall("L6.gate_gain", 1)))
    L2 = tm.layers[2]
    hooks.append(L2.mlp.gate.register_forward_hook(h("L2.router")))
    L5 = tm.layers[5]
    hooks.append(L5.register_forward_hook(h("L5.out")))
    hooks.append(L5.self_attn.k_proj.register_forward_hook(h("L5.k_proj")))
    hooks.append(L5.self_attn.v_proj.register_forward_hook(h("L5.v_proj")))
    hooks.append(L5.self_attn.q_proj.register_forward_hook(h("L5.q_proj")))
    hooks.append(L5.self_attn.register_forward_hook(h("L5.attn")))
    hooks.append(L5.attention_input.register_forward_hook(h("L5.attn_input")))

    with torch.no_grad():
        out = m(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
    trace["ids"] = torch.tensor(ids)
    trace["logits_last"] = out.logits[0, -1].float().cpu()
    for k in hooks:
        k.remove()
    torch.save(trace, OUT)
    for k, v in trace.items():
        if isinstance(v, torch.Tensor):
            print(f"{k:28s} {str(tuple(v.shape)):16s} mean {float(v.float().mean()):8.4f} absmax {float(v.abs().max()):9.3f}")
    print("logits last top5", torch.topk(trace["logits_last"], 5).indices.tolist())


if __name__ == "__main__":
    main()
