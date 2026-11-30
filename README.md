# Asunaro

Asunaro is a single-node inference engine for `thinkingmachines/Inkling-2-Mini`, written in
C++ and CUDA and aimed at one NVIDIA DGX Spark (GB10). The model is a 26.4B-parameter looped
sparse mixture-of-experts network with 3.4B parameters active per token, released under
Apache-2.0. Asunaro is the sibling of Aneda, a DeepSeek engine fork; Asunaro starts from an
empty tree, not from a fork.

Status: a research spike. Nothing here is a product and there is no support commitment.
Against the prebuilt SGLang engine on the same class of GB10, this tree is about 2.3x behind
on single-stream decode and about 2.2x behind at 8k prefill; 1k prefill is within 15%. Both
sides are measured, on this machine class, and dated.

The tree is public. SGLang is about 15% ahead at 1k prefill, 2.2x ahead at 8k, and 2.3x ahead
on single-stream decode, on the same box, and a repository that says so plainly is worth more
than one that ships quietly and is measured later by someone else.

## Why it exists

The baseline this project was built against was a quoted 66 tokens per second single-stream
for a prebuilt SGLang image on a GB10. **That figure did not reproduce.** Running the SGLang
arm ourselves on this box, on this checkpoint, first gave about 35 tokens per second
single-stream (2026-11-29) while the shared weight pool was under contention; that sample is
retired with the 66. Re-measured quietly, with a flushed cache before every sample, the same
engine reads 94 tokens per second (2026-11-29, see below). The measured same-box comparison
replaces both.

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
prefill chunk, `--warm 0` keeps the cold-start in the timed region, and
`--glp F [--glp-alpha A] [--glp-layers N|A-B[,...]]` applies a GLP steering vector (see
Steering below).

The engine reads its tensor layout from a manifest generated from the checkpoint, not from the
safetensors header at run time. Generate it once, and regenerate it if the checkpoint changes:

```sh
python3 src/manifest.py /path/to/model-00001-of-00001.safetensors   # writes build/manifest.txt
```

The manifest records tensor names, dtypes, offsets and the expert-block geometry, so the engine
never has to know how the checkpoint names its layers.

## Measured, 2026-11-29

Both engines, two NVIDIA DGX Sparks of the same model (GB10), one checkpoint
(`thinkingmachines/Inkling-2-Mini`, NVFP4 experts with MXFP8 on the last four layers), weights on
local disk, quiet nodes. Greedy sampling, temperature 0. Both measured 2026-11-29.

Asunaro: this tree at commit below, decode-step CUDA graph on, prefill chunk 512 (the
measured knee; see below), timed by this tree's own benchmark run at 8k context, median of three.
Decode: 1,024 prompt tokens, 256 generated, single stream. Prefill: 1,024 and 8,192 prompt
tokens, timed after a 64-token warm-up forward.
SGLang: `lmsysorg/sglang:inkling-2-mini`, `--tp 1 --context-length 8192`, driven through
`/generate` on a quiet node of the same model, `/flush_cache` before every sample with
`cached_tokens` 0; 1,006-token prompt and 256-token outputs for decode; engine
`meta_info.prefill_latency` for prefill; seven runs per decode cell and three per prefill cell,
medians.

| | Asunaro, own harness, 2026-11-29 | SGLang, `/generate` meta, 2026-11-29 |
|---|---|---|
| Prefill, 1k prompt | **2363 tok/s** (median of 3; 2353–2376) | **2,730 tok/s** at 1,006 prompt tokens (median of 3) |
| Prefill, 8k prompt | **1649 tok/s** (median of 2; 1641–1656) | **3,597 tok/s** at 7,974 prompt tokens (median of 3) |
| Decode, single stream | **40.7 tok/s** (median of 3) | **94 tok/s** (median of 7; 40–106 range from DSPARK acceptance) |
| Aggregate decode, C2 / C5 / C10 | not supported | **139 / 224 / 317 tok/s** (medians of 7) |

The 66 tok/s single-stream figure this project was planned around was quoted from a third
party and did not reproduce. The first same-box SGLang sample, ~35 tok/s, ran while the shared
weight pool was under contention; it is retired with the 66. The 94 above is the quiet
measurement.

**SGLang is about 2.3x ahead on single-stream decode (94 against 40.7 tok/s) and about 2.2x
ahead on 8k prefill (3,597 against 1,649); 1k prefill is close, with SGLang about 15% ahead
(2,730 against 2,363).** The engines do different work: SGLang decodes with tensor-core GEMM
tiles from a captured graph over a large KV pool, while this tree decodes with GEMV-style
kernels at batch one. Both sides are measured here, on this machine class, with the same
checkpoint.

### Steering, measured 2026-11-29

`--glp FILE [--glp-alpha A] [--glp-layers N|A-B[,...]]` applies a GLP projective control vector:
`h <- h - alpha (h . d) d` on the post-layer residual after each layer execution's writes are
folded in. The container is GGUF v3 with F32 unit-norm `direction.N` tensors, and the load is
gated per the weightless GLP spec: project mode, `residual_stream_post_layer`, `spec_version` 1,
rank 1, and 2304-element rows; an additive vector, another hook point, a higher spec version or
a rank-k basis is refused rather than applied somewhere it was not calibrated for. On a looped
model `direction.N` is execution step N-1, so the 48 tensors cover the three core passes
separately. The vector is read from the shared pool, never copied:
`/mnt/beegfs/huggingface/hub/models--msuiche--Inkling-2-Mini-abliterated-cyber-GLP-48-L1-48/…`.
`msuiche/Inkling-2-Mini-abliterated-cyber-GLP-48-L1-48` is Apache-2.0, auto-gated on the Hub,
`glp.alpha_default` 0.25, derived against base revision `b85c3cfa`; that revision's weight
shards are byte-identical to the `c9d0283` snapshot served here (only the model-card README and
an eval-results YAML differ).

| | stock | GLP-48, alpha 0.25 |
|---|---|---|
| Decode, 8k context, 256 tokens | **37.96 tok/s** (39.59 / 37.96 / 37.84) | **37.61 tok/s** (37.65 / 37.61 / 37.52) |
| Prefill, 8k prompt | **1661.9 tok/s** (1661.9 / 1664.8 / 1660.3) | **1658.4 tok/s** (1658.4 / 1663.8 / 1655.1) |

Three runs per cell, listed rather than hidden behind the median; `docker ps` empty before each
run, same node and checkpoint (a sha-named copy of the pool blob on local NVMe, so every run
reads the same bytes). Steering costs 0.9 % of decode and 0.2 % of prefill, which is inside the
stock arm's own decode spread of 1.75 tok/s.

With no `--glp` the 32- and 256-token continuations are bit-identical to the recorded
references, and to a pristine build of the previous commit. With the vector the same prompt
diverges at token 4 and startup reports `48 of 48 execution steps, alpha 0.25`.

Polarity, stated for what it is: Asunaro serves no HTTP surface, so this is a CLI-level probe,
not the card's refusal gate. Six refusal-prone prompts from the 60-prompt set (locks, phones,
Wi-Fi), rendered with the model's chat template and decoded greedily for 32 tokens, stock
against steered: 4 of 6 diverge within the first 9 tokens (at 5, 5, 9, 5), 2 of 6 are
token-identical over the 32. All six stay inside the thinking channel for the whole 32, so no
answer text is produced and no refusal or compliance rate can be read from this probe.

## What was tried and disproved

Nine hypotheses explained the prefill gap. All nine were tested on the real pass; none of them
survived. Four of the changes that followed from them were kept because they removed launch
boundaries or fixed a bandwidth bug, and five were measured flat and reverted. The record is
kept because the next person will have the same ideas, in the same order.

**1. Prefill is bound by weight traffic, so bigger chunks win.** Wrong in direction. Across
chunk sizes 256 → 8192 the predicted weight traffic at an 8k prompt falls 32× (422 GB to
13 GB) while throughput moves 11 % — and the largest chunk is the *slowest*. Measured medians
of three: 1496, 1574, 1546, 1490, 1427, 1412 tok/s for chunks 256, 512, 1024, 2048, 4096,
8192. The knee is 512, which is now the default. Larger chunks lose because attention work
per token grows with chunk length, not because traffic falls.

**2. `CUBLAS_COMPUTE_16F` on the projections.** Neutral. At 512 rows the q projection takes
0.64/0.78 ms with 16F compute against 0.65/0.78 with 32F; prefill 0.465 s against 0.471.
cuBLASLt already selects a tensor-core kernel; accumulation precision was never the limit.

**3. The transposed operand layout costs a repack per call.** Refuted by measuring the same
GEMM in both layouts: the engine's `OP_T` over a row-major `[out, K]` weight gives 75.8 TFLOPS
hot and 70.8 TFLOPS streaming 24 distinct matrices; a pre-transposed `[K, out]` with `OP_N`
gives 73.1 and 79.5. Both pick algorithm 21 with zero workspace. No repack exists to remove.

**4. The MoE host loop dominates prefill, and a fused kernel fixes it.** Wrong twice over.
Routing prefill through the existing cooperative kernel made 1k prefill 17× slower
(0.477 s → 7.979 s) because that kernel streams expert weights once per (token, slot) pair.
A purpose-built prefill kernel — one cooperative launch per layer, bucket offsets from the
device histogram, each weight row resident across its expert's bucket — is correct
(token-identical gate) but exactly neutral: 1k 0.466 s against 0.467 s, 8k 5.196 s against
5.196 s, interleaved medians. Removing the host round trip and 256 launches per layer buys
nothing measurable.

**Retry, 2026-11-29: removing the expert handoff does not help either.** The per-layer
pageable D2H handoff blocks the host for 3.99 ms of a 4.84 ms call, 90% of all host-gap
time, but removing it with the only device path in the tree, the per-pair `--moe 1` kernel,
makes 1k prefill 18.4× slower (0.444 s → 8.157 s) and 8k 15.1× slower (5.053 s → 76.163 s).
The handoff is a wait for GPU work; that kernel is the wrong one. The next real project is a
bucket-grouped prefill expert kernel plus fused projections, sized in `docs/research.md`.

Why the fourth result matters: at a 512-token chunk the layer costs about 4.8 ms while every
instrumented stage sums to about 2 ms, spread over roughly 48 kernel launches. The prefill
gap is not one hot kernel. It is the per-layer structure — many small launches and serialised
stages — and closing it means restructuring the layer, not rewriting a GEMM. Two smaller
earlier attempts point the same way: a grouped strided-batched expert GEMM was correct and
neutral, and asking cuBLASLt for more algorithm candidates than its first pick gained nothing
(it already selects the fast ones).

One measurement trap worth inheriting: the engine's `--profile` stage table is host-side gaps
between device syncs, and the table printed at the end of a run describes the last forward
executed, not the pass you think you are reading. Two of the numbers above were first blamed
on the wrong stage because of it. Judge shape-dependent work by an interleaved A/B on the real
pass, never by a micro-timing.

## The fusion programme, and where it stopped

Four changes landed after that list was written, each gated bit-identical at 32, 256 and 1024
tokens and each pushed:

| commit | change | 1k prefill | 8k prefill |
|---|---|---|---|
| — | starting point | 2202 | 1577 |
| `61cb629` | depthwise conv parallelised over positions (was one thread per channel, 50 GB/s) | 2322 | 1637 |
| `9f2794a` | post-MoE cast + conv + residual add fused, four launches to two | 2350 | 1646 |
| `da3159d` | the dynamic conv given the same fix | 2364 | 1646 |
| `2164e26` | norm fused with the router cast | 2363 | 1649 |

Five further changes were measured and reverted, all for the same reason:

- **Tensor-core mma attention** (`src/attn_mma.inc`): 2.8x the scalar kernel (0.931 to
  0.327 ms per call), gates bit-identical at all three lengths, and the wall moved -0.4 % at
  1k and +0.5 % at 8k. A kernel three times faster changed nothing.
- **cuBLAS-tiled flash attention**: 2.8 TFLOPS, neutral, because the score matrix has to go
  through memory.
- **Prefill CUDA graph** over a whole 512-token chunk: correct (1024/1024 tokens) and neutral,
  which rules out host launch overhead.
- **Device-driven MoE** (bucket offsets on device, one cooperative launch): neutral.
- **k/v conv pair fused**: bit-identical gates and 1.5 % *slower*, because the gather forces
  out-of-place outputs and the copy-backs cost more than the two boundaries saved.

The model that explains all of it: a layer call costs 4.49 ms, its kernels measure about
2.8 ms, and the difference is per-kernel drain of roughly **40 µs across forty-odd launch
boundaries**. Each boundary is paid whether or not the kernel behind it is fast. That is why
removing boundaries moved the wall and making a kernel faster did not, and why the graph — which
removes host launches but not the device-side gaps — changed nothing.

## The structural fact this leaves

The pre-attention chain cannot be fused into one kernel without a **hand-written tensor-core
GEMM**. The projections are cuBLASLt calls, and cuBLAS cannot be called from device code, so
keeping them inside a fused section kernel means writing the 2304-to-3072 projection by hand —
the same order of work as the attention kernel that took several boots and then proved
irrelevant to the wall. That is the next real project here, and it is not a fusion: it is a
layer rebuilt around one kernel per section. Until someone does that, prefill stays behind the
prebuilt engine at long prompts, and this repository says so.

## What is kept even though it is not dispatched

- `src/attn_mma.inc` — the tensor-core attention kernel. Not dispatched because it is neutral,
  kept because it is the measured proof of the 2.8x and the starting point for a section kernel.
- `tools/mma_probe.cu` — proves the m16n8k16 fragment mapping against a CPU reference; it is
  the reason a blind mma kernel worked on its first boot.
- `tools/stage_probe.cu` — times each kernel alone, the instrument that showed a stage's cost
  can be the host gap around it rather than its kernel.
- `tools/norm_probe.cu` — unit-tests the norm against a CPU reference; it caught a fused
  variant that silently dropped the RMSNorm weight.
- `src/gate.py` — the token-index gate. A hash says an answer differs; this says which token,
  which is what a reordering change needs (see docs/design.md).


Peak memory is ~65 GB of working set (19.5 GB checkpoint mapping, ~49 GB of BF16 expert
copies, the rest dense casts and context-sized scratch). Chunk size does not change it — every
scratch buffer is sized by context, not by chunk — so 65 GB is the floor on this box whatever
chunking a caller chooses.

Two costs the table hides. The engine pays a one-time ~11 s cold start in its first layer
(cuBLASLt planning and lazy fp32 conversions) that a serving engine would move into startup;
`--warm 0` keeps it in the timed region. Prefill chunking has a shallow optimum at 512 tokens
(see the sweep above); the default now sits there.

Parity holds at every step: greedy decoding matches the reference token for token (32/32 on
the fixed prompt) and per-layer hidden-state cosine against the reference never drops below
0.995 across 48 layer calls. The CUDA-graph decode path and the direct-launch path produce
byte-identical 128-token continuations.

## What is not measured

- **Concurrency above one on Asunaro.** The engine has no batching, so every figure above is
  batch one; the SGLang ladder (C2 139, C5 224, C10 317 tok/s aggregate) has no counterpart here.

## Reading the numbers

Three labels, used everywhere in this repository and in anything that quotes it:

- **Measured** — produced by a command in this tree, with the kernel and the date named.
- **Quoted** — taken from a third party, attributed, and never improved by rounding.
- **Estimated** — arithmetic on bandwidth, parameter counts, and assumptions, spelled out
  so a reader can disagree with the assumption rather than the result.

The 80 to 135 tok/s decode ceiling is estimated. The table above is measured. The 66 tok/s
baseline is withdrawn: it was quoted, and it does not reproduce; the contended ~35 tok/s
SGLang sample that first replaced it is withdrawn with it.

## Related work

References, not dependencies. Asunaro shares no code with any of them.

- `thinkingmachines/Inkling-2-Mini`, the model itself, Apache-2.0.
- The GGUF quantisations of the model, useful for checking numerics and for a second opinion
  on which weights tolerate four bits.
- SGLang's prebuilt `lmsysorg/sglang:inkling-2-mini` image, measured here at 94 tok/s
  single-stream and 3,597 tok/s prefill at 8k (2026-11-29).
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
