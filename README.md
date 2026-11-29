# Asunaro

Asunaro is a single-node inference engine for `thinkingmachines/Inkling-2-Mini`, written in
C++ and CUDA and aimed at one NVIDIA DGX Spark (GB10). The model is a 26.4B-parameter looped
sparse mixture-of-experts network with 3.4B parameters active per token, released under
Apache-2.0. Asunaro is the sibling of Aneda, a DeepSeek engine fork; Asunaro starts from an
empty tree, not from a fork.

Status: a research spike. Nothing here is a product and there is no support commitment.
Decode is at parity with the prebuilt SGLang engine on one GB10; prefill is about four times
short of it. Both numbers are measured in this repository, on this machine, and dated.

Publication is deliberate and pending: the tree goes public once prefill has had the pass it
has not yet had. It is about four times behind the prebuilt engine on the same box, and a
repository that says so plainly is worth more than one that ships quietly and is measured
later by someone else.

## Why it exists

The baseline this project was built against was a quoted 66 tokens per second single-stream
for a prebuilt SGLang image on a GB10. **That figure did not reproduce.** Running the SGLang
arm ourselves on this box, on this checkpoint, gives about 35 tokens per second single-stream
(measured 2026-11-29, see below). The 66 is retired as a planning number; the measured
same-box comparison replaces it.

The hardware puts a ceiling above it. A GB10's LPDDR5X memory system sustains roughly
273 GB/s. At 4-bit weights a token costs on the order of 1.7 to 2 GB of weight traffic, so a
perfectly utilized memory bus would allow somewhere between 135 and 160 tokens per second.
Deducting for real utilization, attention traffic, and the looped layers issuing three passes
over the same weights without amortizing them, the plausible ceiling lands around 80 to 135
tokens per second. That range is an estimate from arithmetic on bandwidth and parameter
counts, not a measurement. This spike exists to find out where the truth falls.

## The architecture it has to implement

The model is not shaped like a stock transformer, and the engine is written against this
shape rather than around it.

| Component | Shape |
|---|---|
| Layers | 24 total, a middle block of 12 looped three times |
| Cross-pass gate | rank-64 gate carrying a message from one loop pass to the next |
| Attention | 20 sliding-window layers and 4 full-attention layers |
| KV heads | 8 KV heads against 24 query heads at head_dim 128 |
| Experts | top-8 of 128 per token, intermediate size 1152, route_scale 8.0 |
| Output | logit softcap 30 |
| Vocabulary | 201,024 tokens |
| Context | trained at 1M tokens, brought up at 8K first |

The loop is the part that matters. The same twelve layers run three times, and each pass
hands the next a message through a small rank-64 gate. A naive implementation re-reads those
weights three times per token; a good one keeps them resident and pays for routing instead.

## What the spike must prove

In this order, each one gating the next.

1. **Parity.** A fixed prompt produces a token-for-token match against a Python reference
   implementation. Bit-parity is not required and not realistic across two runtimes; the first
   gate is that greedy decoding yields the same token ids for the same prompt.
2. **Speed.** A decode rate on one GB10, measured the same way for every candidate kernel, so
   the number means something when it is quoted.
3. **Four-bit kernels.** NVFP4 with 16-value blocks, an e4m3 block scale, and an outer scale,
   covering the bulk of the weights, with MXFP8 for the last four layers, which are the ones
   most sensitive to quantization noise.

If the first gate does not pass, the other two do not count.

## Non-goals

For now, and explicitly: multi-node serving, DeepSeek models, vision input, streaming tool
calls, and session management. Asunaro serves one model on one machine to one stream. Anything
that assumes a fleet, a chat protocol, or a marketplace of models is out of scope.

## Layout

```
src/
  engine.cu           # the engine: loader, layer graph, attention, MoE, kernels
  manifest.py         # safetensors reader that emits the engine's manifest
  ref.py              # from-scratch PyTorch reference, text tower only
  oracle.py           # golden tokens from the upstream HF implementation
  check_ref.py        # agreement check between the two
  cos_table.py        # per-layer-call cosine of engine vs reference hidden states
  instrument.py       # top-k logit agreement at a given step
  trace_*.py, cmp_*.py  # one-off bisection tools from the parity hunt (kept for reruns)
docs/design.md        # components, order of work, invariants
oracle/               # generated golden data and prompts, git-ignored
```

The engine is one translation unit on purpose: the spike is bisecting kernels, and a single
file keeps the dataflow visible. The Python side is the parity gate, and it exists before the
engine does on purpose.

## Build

One GB10, CUDA 13.0, no cluster, and enough disk for the checkpoint.

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -o build/asunaro src/engine.cu -lcublas -lcublasLt
./build/asunaro --model <checkpoint.safetensors> --manifest build/manifest.txt \
               --tokens oracle/prompt_1k.txt --ctx 8192 --max-new 256
```

Flags worth knowing: `--graph 0` disables the decode CUDA graph, `--xgemv 0` falls back to
the BF16 expert path, `--moe 1` selects the cooperative MoE kernel, `--chunk N` sets the
prefill chunk, `--warm 0` keeps the cold-start in the timed region.

The engine reads its tensor layout from a manifest generated from the checkpoint, not from the
safetensors header at run time. Generate it once, and regenerate it if the checkpoint changes:

```sh
python3 src/manifest.py /path/to/model-00001-of-00001.safetensors   # writes build/manifest.txt
```

The manifest records tensor names, dtypes, offsets and the expert-block geometry, so the engine
never has to know how the checkpoint names its layers.

## Measured, 2026-11-29

Both engines, one NVIDIA DGX Spark (GB10), one checkpoint (`thinkingmachines/Inkling-2-Mini`,
NVFP4 experts with MXFP8 on the last four layers), weights on local disk, quiet node. Greedy
sampling, temperature 0. Decode/harness: 1024 prompt tokens, 256 generated, single stream.
Prefill: 1024 and 8192 prompt tokens, timed after a 64-token warm-up forward.

Asunaro: this tree at commit below, decode-step CUDA graph on, prefill chunk 1024.
SGLang: `lmsysorg/sglang:inkling-2-mini`, `--tp 1 --context-length 8192`, measured the same day
on the same node.

| | Asunaro | SGLang |
|---|---|---|
| Prefill, 1k prompt | **2155 tok/s** (median of 3; 2149.6–2163.1) | ~8,500 tok/s |
| Prefill, 8k prompt | **1542 tok/s** (median of 3; 1539.4–1542.5) | not measured |
| Decode, single stream | **34.4 tok/s** | ~35 tok/s |
| End-to-end 1k+256 | ~9 s excluding cold start, ~20 s cold | 7.3 s |
| Concurrency 2 | not supported | 58.4 tok/s aggregate |

The 66 tok/s single-stream figure this project was planned around was quoted from a third
party; running the SGLang arm ourselves on this box gives ~35, so that quote is retired.

**Decode is at parity with the prebuilt engine. Prefill is about four times short of it.**
Both are measured here, on this machine, with the same checkpoint and the same harness.

What moved prefill this round: a tiled (flash-style) attention kernel — 64 queries per block
against 64-position shared-memory K/V tiles — which took 1k from 1077 to 2155 tok/s and 8k
from 749 to 1542. What remains: the MoE still issues 256 per-expert GEMM launches per layer;
grouping them into batched calls is the next step and is not landed.

Peak memory is ~65 GB of working set (19.5 GB checkpoint mapping, ~49 GB of BF16 expert
copies, the rest dense casts and context-sized scratch). Chunk size does not change it — every
scratch buffer is sized by context, not by chunk — so 65 GB is the floor on this box whatever
chunking a caller chooses.

Two costs the table hides. The engine pays a one-time ~11 s cold start in its first layer
(cuBLASLt planning and lazy fp32 conversions) that a serving engine would move into startup;
`--warm 0` keeps it in the timed region. Prefill chunking does not help on this tree (chunk
1024 = 160.9 tok/s including warm-up, 512 = 88.7, 256 = 82.8 on the 1k prompt).

Parity holds at every step: greedy decoding matches the reference token for token (32/32 on
the fixed prompt) and per-layer hidden-state cosine against the reference never drops below
0.995 across 48 layer calls. The CUDA-graph decode path and the direct-launch path produce
byte-identical 128-token continuations.

## Reading the numbers

Three labels, used everywhere in this repository and in anything that quotes it:

- **Measured** — produced by a command in this tree, with the kernel and the date named.
- **Quoted** — taken from a third party, attributed, and never improved by rounding.
- **Estimated** — arithmetic on bandwidth, parameter counts, and assumptions, spelled out
  so a reader can disagree with the assumption rather than the result.

The 80 to 135 tok/s decode ceiling is estimated. The table above is measured. The 66 tok/s
baseline is withdrawn: it was quoted, and it does not reproduce.

## Related work

References, not dependencies. Asunaro shares no code with any of them.

- `thinkingmachines/Inkling-2-Mini`, the model itself, Apache-2.0.
- The GGUF quantisations of the model, useful for checking numerics and for a second opinion
  on which weights tolerate four bits.
- SGLang's prebuilt image, which produced the 66 tok/s baseline quoted above.
- The community ports of various engines to GB10, whose build notes are the practical record
  of what works on this chip.

## Licensing

The engine code is Apache-2.0, matching the model. `LICENSE` is the canonical text fetched
verbatim from `https://www.apache.org/licenses/LICENSE-2.0.txt`.

## The name

Aneda is a name for *Thuja occidentalis*, the northern white cedar. *Thujopsis dolabrata*, the
hiba cedar, is the sister genus; its name means "looks like Thuja," and its Japanese name,
*asunarō* (翌檜), is written "the cypress of tomorrow." The old saying is that it always looks
like it might become a cedar tomorrow. The model runs its middle twelve layers three times,
each pass handing the next a message; a runtime named for the tomorrow-cypress is both the
joke and the point.

The name is provisional. If the parity gate does not pass, this repository is a spike with a
nice name and nothing else, and the name should be reconsidered before it is used for
anything.
