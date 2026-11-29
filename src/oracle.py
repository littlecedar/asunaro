"""Stage 1 oracle: golden data for a fixed prompt from the HF reference implementation.

Run: .venv/bin/python oracle/run_oracle.py [--prompt-tokens N]
Writes oracle/golden.pt and oracle/golden.json under the repo dir.
"""
import argparse, json, os, time
import torch
from transformers import AutoTokenizer, Inkling2LoopForCausalLM

MODEL = "thinkingmachines/Inkling-2-Mini"
HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = (
    "Write a short, precise explanation of why the sky is blue. "
    "Mention Rayleigh scattering and the wavelength dependence. "
    "Keep it under 120 words."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--tag", default="short")
    ap.add_argument("--append-doc", action="store_true", help="append filler to reach ~1k prompt tokens")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    msgs = [{"role": "user", "content": PROMPT}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False)
    if args.append_doc:
        filler = (
            "The following fragment is filler used only to lengthen the prompt. "
            "A copper wire carries current because free electrons drift under an applied field. "
            "Thermal noise sets a floor on measurable signal. " * 40
        )
        ids = ids[:-8] + tok.encode(filler) + ids[-8:]
    input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")

    print(f"loading model ...", flush=True)
    t0 = time.time()
    model = Inkling2LoopForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"loaded in {time.time()-t0:.1f}s, prompt tokens {input_ids.shape[1]}", flush=True)

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
        logits = out.logits.float()
        last = logits[0, -1]
        top5 = torch.topk(last, 5)
        gen = [int(top5.indices[0])]
        cache = out.cache
        hs_last = torch.stack([h[0, -1].float() for h in out.hidden_states])  # (n_calls, hidden)
        step_logits = [last.cpu()]
        # greedy continuation
        cur = torch.tensor([[gen[0]]], device="cuda")
        for _ in range(args.max_new - 1):
            o = model(input_ids=cur, cache=cache, use_cache=True)
            lg = o.logits[0, -1].float()
            gen.append(int(lg.argmax()))
            step_logits.append(lg.cpu())
            cur = torch.tensor([[gen[-1]]], device="cuda")

    gold = {
        "tag": args.tag,
        "prompt": PROMPT,
        "input_ids": input_ids[0].cpu(),
        "continuation": torch.tensor(gen),
        "top5_last_prefill_ids": top5.indices.cpu(),
        "top5_last_prefill_vals": top5.values.cpu(),
        "hidden_last_pos": hs_last.cpu(),  # per recorded layer call
        "logits_prefill_last": last.cpu(),
        "logits_steps": torch.stack(step_logits),
    }
    torch.save(gold, os.path.join(HERE, f"golden_{args.tag}.pt"))
    with open(os.path.join(HERE, f"golden_{args.tag}.json"), "w") as f:
        json.dump(
            {
                "tag": args.tag,
                "prompt_tokens": int(input_ids.shape[1]),
                "continuation": gen,
                "continuation_text": tok.decode(gen),
                "top5_ids": top5.indices.tolist(),
                "top5_vals": [round(float(v), 6) for v in top5.values],
                "n_hidden_records": int(hs_last.shape[0]),
                "hidden_dim": int(hs_last.shape[1]),
            },
            f,
            indent=1,
        )
    print(json.dumps({"prompt_tokens": int(input_ids.shape[1]), "continuation": gen,
                      "text": tok.decode(gen), "hidden_records": int(hs_last.shape[0])}, indent=1))


if __name__ == "__main__":
    main()
