# Prefill research: two experiments and a survey

Date: 2026-11-29. Engine: this tree at `102ad19`, measured through the build
already present on the shared node, `/work/build/asunaro` (sha256
`356b0d4f...e0883`, 2026-11-29 21:08:42 -0500). That build is the "current
build" of this note; it is not rebuilt from `102ad19` during these runs.
Hardware: `node-a` for the chunk sweep (GB10, sm_121a, CUDA 13.0 in the
`asubuild` container) and `node-b` for the synthetic chain (same GB10
generation, CUDA 13.0, idle). Node identities are deliberately omitted from this
public document; the experiments ran on GB10 nodes of the same class, and the
container and build path are the reproducible parts. Model:
`thinkingmachines/Inkling-2-Mini`, 26.4B parameters, NVFP4 experts, MXFP8 on the
last four layers. Baseline on the same class of node, same checkpoint: SGLang's
prebuilt `inkling-2-mini` image at 2,730 tok/s on a 1.006k prompt against
Asunaro's 2,363, and 3,597 against 1,649 at 8k (`README.md`, measured 2026-11-29).

The question this file answers: where the remaining 15% at 1k prefill comes from,
and what published work says about closing a gap that widens to 2.2x at 8k.

## Baseline correction: the 3.5x does not reproduce

The README's comparison once quoted SGLang at ~8,500 tok/s on a 1k prompt. That
line never reproduced: the SGLang arm of the same study ran the same checkpoint
on a quiet node of the same class on 2026-11-29, driven through `/generate` with
`/flush_cache` before every sample, and its own `meta_info.prefill_latency`
measured **2,730 tok/s on a 1.006k prompt and 3,597 tok/s on a 7.974k prompt**.
Single-stream decode measured **94 tok/s** there against Asunaro's 40.7. That
puts Asunaro's 2,363 tok/s at 1k about 15% behind SGLang, not 3.5x, 2.2x behind
at 8k where Asunaro falls from 2,363 to 1,649 tok/s, and 2.3x behind on decode.
The 8,500 figure is retired for planning; the same-recipe measurement replaces
it. The rest of this file therefore treats the prefill gap as "about 15% at 1k
on the current build, 2.2x at 8k", and the survey below is read with that size
in mind.

Attribution: the SGLang numbers are the coordinated SGLang arm's measurement in
this study, not a run in this file. The Asunaro numbers are this engine's.

## Experiment 1: the chunk knee on the current build

`tools/sweep-chunks.sh`. For each chunk size the harness first runs 32 new tokens and
records the continuation hash, so a chunk that changes the output is caught before
it is timed. It then runs three timed prefills with one new token each and takes
the median. Runs are 1024-token and 8192-token prompts, `--ctx 8192`, warmed by
the engine's own 64-token warm-up forward. The script refuses to start a run while
`nvidia-smi` reports another compute process, because this node is shared.

Status: deferred by operator priority after the host-gap experiment below. The
harness is ready in `tools/sweep-chunks.sh`; no complete chunk table is reported
in this note.

## Experiment 2: what a dependent chain of 16 KiB kernels costs

`tools/drain_chain.cu`. Each link is one kernel that reads and writes the same
4096-float (16 KiB) buffer in place, so the next link depends on what the previous
one wrote. Two modes: `gpu` enqueues the whole chain and synchronises once, which
measures device-side completion; `host` synchronises after every link, which is
the engine's per-layer-call boundary. A `fused` control runs the same total work
in one launch. Each point is the median of 200 repetitions after 10 warm-up
repetitions.

Measured on `node-b` (`/tmp/drain_chain`, GB10, CUDA 13.0):

| mode | N | total us | us per kernel |
|---|---|---|---|
| gpu (one sync) | 1 | 2.43 | 2.43 |
| gpu | 16 | 32.29 | 2.02 |
| gpu | 32 | 60.96 | 1.91 |
| gpu | 48 | 95.78 | 2.00 |
| gpu | 96 | 194.94 | 2.03 |
| host (sync each) | 1 | 5.63 | 5.63 |
| host | 16 | 85.25 | 5.33 |
| host | 32 | 170.05 | 5.31 |
| host | 48 | 254.82 | 5.31 |
| host | 96 | 509.34 | 5.31 |
| fused (one launch) | 96 | 2.82 | 0.03 |

Least squares: `T_gpu = -2.42 + 2.050 N us` with R^2 = 0.9994, and
`T_host = 0.41 + 5.301 N us` with R^2 = 1.0000. The growth is linear; there is
no sub-linear slack. The marginal kernel completion costs 2.05 us, and putting a
host synchronisation on the boundary costs another 3.25 us. Fusing the same 96
links into one kernel costs 2.82 us, against 194.94 us for the chain: the chain
spends 98.6% of its time on boundaries, not work.

The 2.05 us is the same per-launch number Hazy measured on an H100 (2.1 us on a
stream, 1.3 us with CUDA graphs), so this is a property of the launch/completion
path, not of this program. A second GB10 (`node-c`) reproduced it on the same
day: 2.01 to 2.04 us per kernel in `gpu` mode, 5.31 to 5.33 us in `host` mode,
and 2.88 us for the fused 96-link control.

Applied to one prefill layer call: the layer has 53 launch sites, of which about
20 run outside the MoE loop. At 2.05 us each that is about 0.11 ms of the
measured 4.84 ms per call, or 2.2%. The only boundary population large enough to
matter is the MoE host loop, up to five launches per active expert, about 640
when all 128 experts are active: 1.31 ms, or 27% of the call, if each is
serialised. That is an upper bound, not a measurement: the repository's own
purpose-built cooperative MoE kernel removed those launches and came out neutral
(0.466 ms against 0.467 ms at 1k), so either its kernel work replaced the
savings or the launches were not on the critical path. Either way, the chain
experiment rules out the idea that the GPU absorbs small kernels for free.

## Experiment 3: where the host gaps are

The CUDA-event instrument measures stream time, not host time: a device event
between two stages is satisfied as soon as the GPU reaches it, even if the host is
still launching the next kernel. The operator's correction from the SGLang trace
is that the 40 us boundary cost in this engine is host work, not a hardware
launch minimum (SGLang runs 95 kernels per layer with 0.48 us median gaps), so the
instrument has to stamp the host clock between launches.

A profiling patch (`tools/engine_gap.patch`, not part of the engine proper) inserts a
`HM(tag)` host stamp before every launch, memcpy, memset, stream synchronisation,
and cooperative launch in the layer body and the two message-gate helpers, and
prints the gaps between consecutive stamps aggregated by the stamp that ends the
gap. Run: 1k prompt, `--ctx 8192 --max-new 1 --chunk 512 --profile`, on
`node-c`; prefill 2406.8 tok/s, continuation `0` (matches the normal build).
Total host-gap time 425.4 ms over 8,681 stamps, against a 425 ms prefill wall.

Top five gaps by total time (tag = the stamp ending the gap; the code is the call
immediately before it):

| # | gap | location | total ms | n | avg us | max us |
|---|---|---|---|---|---|---|
| 1 | `1681:sync` | `cudaMemcpyAsync(hc, counts, D2H)` at engine.cu:1679 | 382.73 | 96 | 3986.7 | 12602.5 |
| 2 | `1688:k_swiglu` | `gemm(exp_w13 + e*..., xg, gug, ...)` at 1686 | 7.42 | 402 | 18.5 | 3274.3 |
| 3 | `1507:k_q_norm` | `gemm(q_proj.weight, xq, qb, ...)` at 1504 | 2.76 | 96 | 28.8 | 2024.6 |
| 4 | `1690:k_scatter_add` | `gemm(exp_w2 + e*..., actg, yg, ...)` at 1688 | 2.69 | 402 | 6.7 | 653.3 |
| 5 | `1439:k_attn_res_apply` | `gemm_f32(q, catn, arlogits, ...)` in `attn_res` at 1437 | 2.69 | 240 | 11.2 | 1384.0 |

Worst single gaps are the same five, led by the 12.6 ms maximum of the D2H copy.

The prediction is confirmed in location and size, with one important distinction:
the top tag is the stamp *before* `cudaStreamSynchronize`, so the 3.99 ms average
is the duration of the **pageable device-to-host `cudaMemcpyAsync`**. Because the
destination `hc` is a stack array, that copy is effectively synchronous: it waits
for the stream to reach it, so it drains the layer's whole pre-MoE prefix. The
following `cudaStreamSynchronize` is redundant and does not appear in the table.
This is not host computation. The CUDA-event table from the same run shows the
prefix it waits for: q projection 0.775 ms/call, attention 1.103 ms/call, and the
mlp-input residual plus norm (the interval before the router) 1.708 ms/call,
with the whole layer at about 5 ms of GPU time. The host is blocked on work the
GPU is doing anyway.

Subtracting the D2H copy leaves 42.7 ms of pure host work over 96 layer calls,
about 0.44 ms per call and 10% of the prefill wall. The per-launch gaps are 3 to
6 us, not 40 us: 640 all-expert launches do not happen in this run. The swiglu
count is 402 over 96 calls, so the router activated about 4.2 experts per layer
call, not 128; the expert loop is about 0.7 ms of GPU time per call, not a
640-launch stream. The old 640-launch estimate is an all-experts upper bound.

Consequences:

- **The D2H histogram copy is the largest host gap by 9x, and device-side routing
  removes it.** But the measurable recovery is the handoff (the host wake, the
  copy, and the relaunch of the expert loop), not the 3.99 ms the host spends
  blocked, because the GPU is busy for that time. The earlier neutral result for
  the device-side MoE kernel is consistent with this; it is not explained by the
  old stage timer alone.
- **The pure host overhead is 42.7 ms, 10% of the wall.** The biggest terms are
  the expert up-projection launch (18.5 us per call), the q-projection launch
  (28.8 us), the down-projection launch (6.7 us), and the `attn_res` f32 GEMM
  (11.2 us). A CUDA graph or a grouped kernel can remove these, but their ceiling
  is the 10%.
- **The wall itself is the pre-MoE GPU prefix**, dominated by the q projection,
  attention, and the mlp-input residual/norm stage. At longer contexts the
  attention term grows, which is where the gap against the SGLang arm opens.

## Experiment 4: the device-route retry

The only device-routed MoE path in the tree is `k_moe_persist`, a per-(token,
expert) pair kernel. It was enabled for prefill behind `--moe 1` in the
instrumented build (`tools/engine_gap.patch` carries that gate), and the host-gap
table and wall were re-measured on the same node at chunk 512.

| | normal | device route | delta |
|---|---|---|---|
| prefill 1k | 0.444 s / 2307 tok/s | 8.157 s (~125 tok/s) | 18.4x worse |
| prefill 8k | 5.053 s / 1621 tok/s | 76.163 s (~108 tok/s) | 15.1x worse |

The 3.99 ms pageable-D2H gap disappears. The host-gap total does not collapse; it
becomes 8157 ms at 1k and 76163 ms at 8k, because the wait moves to every other
sync point. At 1k the top gaps are `q_norm` 713 ms, `k_urms_f32` 713 ms,
`k_tail_fused` 685 ms, `vgemm` 625 ms, `k_cache_write` 536 ms; at 8k,
`k_tail_fused` 10.2 s, `q_norm` 5.76 s, `k_urms_f32` 5.75 s. The host is blocked
for the slow kernel, not for a 4 ms prefix.

Gates: 32-token MATCH; 256-token DIFF (the per-pair dot products reduce
differently from the cuBLAS GEMMs, so this is the reorder case and needs the
margin gate); 1024-token MATCH on an all-zero continuation, too weak to count.

This retry failed for a reason unrelated to serialization: the per-pair kernel is
15 to 18x slower than the host-loop GEMMs. It indicts `k_moe_persist`, not the
bucket-grouped, weight-resident kernel the README describes and that no tree
contains. The serialization hypothesis was tested; what changed was the
instrument, not the wall. The next real project is the bucket-grouped prefill
expert kernel plus fused projections, sized in the ranked list below.

## The literature

### 1. Megakernels and persistent-kernel inference

**Hazy Research, "Look Ma, No Bubbles!" (May 2025).**
<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>
Fuses an entire Llama-1B decode forward pass, about a hundred kernels, into one
persistent kernel with an on-GPU interpreter and host-side schedule. Reported:
over 1.5x faster than vLLM and SGLang on one H100 at batch 1, using 78% of HBM
bandwidth; on a B200 more than 3.5x over vLLM and more than 1.5x over SGLang.
The post also measures the boundary cost directly: about 2.1us per launch on a
stream and 1.3us with CUDA graphs, and it sizes the effect at seven launches per
layer times sixteen layers of 5us stalls, which would cut an ideal 1,350 forwards
per second to about 770. That is the strongest published evidence that kernel
completion boundaries, not arithmetic, dominate a small per-step workload.
Applicability here: the workload is decode at batch 1, which is memory-bound and
small enough for every boundary to matter. A 512-token prefill does roughly two
orders of magnitude more arithmetic per call, so the same boundary cost cannot be
3.5x of the wall by itself.

**Hazy Research, tensor-parallel Llama-70B megakernel (Sept 2025).**
<https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main>
Fuses a whole 70B forward across eight H100s, including communication, into one
kernel; reports more than 22% higher end-to-end throughput than SGLang in
Tokasaurus on 65,536 ShareGPT prompts. This is the high-throughput end of the
technique and the honest ceiling for a well-tuned baseline: once the baseline is
already fused and scheduled, the megakernel buys tens of percent, not multiples.

**Cohere, North Mini Code decode megakernel (Sept 2026).**
<https://cohere.com/blog/megakernels>
A production serving engine built around a single decode megakernel, with
continuous batching and paged attention. Reported: 1.58x over vLLM at batch 1
(292 tok/s, 62% of speed of light), 1.25x to 1.41x end-to-end for real workloads,
and 1.32x decode-only at batch 8 under real expert routing on one H100. The post
is explicit that prefill still runs as ordinary PyTorch kernels and pauses decode,
and lists prefill as open work. That is the closest industrial confirmation that
the megakernel win is a decode-shape win.

**Mirage Persistent Kernel (MPK), Dec 2025.**
<https://arxiv.org/abs/2512.22219>
A compiler and runtime that lowers a whole model into one persistent mega-kernel
with an SM-level task graph and decentralized scheduling. Reported: up to 1.7x
lower end-to-end inference latency than kernel-per-operator serving systems. It is
evaluated on A100, H100, and B200 single-GPU and multi-GPU nodes, and it still
assumes tile-level matmul primitives from those architectures. This is the
automation path, not a hand-written kernel.

**FlashAttention-4, March 2026.**
<https://arxiv.org/abs/2603.05451>
The Blackwell-specific attention rebuild: fully asynchronous MMA pipelines, larger
tiles, emulated exponentials, TMEM, and 2-CTA MMA. Reported: up to 1.3x over
cuDNN 9.13 and 2.7x over Triton on B200 BF16, 1,613 TFLOP/s (71% utilization).
The persistent-kernel variant of the same idea is "Efficient FlashAttention on
Blackwell via Fixed-Shift Softmax and Persistent Scheduling":
<https://arxiv.org/abs/2610.02229>. It reports 7.3% geometric-mean throughput
over FA4 across 24 B200 cases, and 13.0% and 10.4% for dense forward and
backward. Both depend on `tcgen05`, TMEM, and 2-CTA MMA, none of which exist on
sm_121.

**"One Megakernel is Not Enough", Oct 2026 (NVIDIA).**
<https://arxiv.org/abs/2610.35336>
Argues from a streaming TTS case study that the best decomposition is several
megakernels or a fully conventional graph, not one monolith, and gives a
profile-driven method for choosing boundaries. Relevant as a warning: the number
of boundaries that should be removed is a per-workload measurement, and the
answer is not always "all of them".

**Together Compiler, Nov 2026.**
<https://www.together.ai/blog/road-to-together-compiler>
Together deleted its hand-written megakernels and replaced them with per-model
compiled fusion, reporting 28% higher throughput than the megakernel on a B200
for Llama 3.2 1B (2,118 against 1,649 tok/s). The post's own diagnosis is that
megakernel rigidity across model architectures and routing distributions costs
more than the boundaries it removes once the kernels themselves are good.

**ThunderKittens, ICLR 2025 and 2.0.** <https://github.com/HazyResearch/ThunderKittens>
Tile primitives for hand-written kernels; its FlashAttention-3 implementation is
the reference use. The README reports about 855 TFLOP/s for its H100 GEMM example
(86% of peak), and TK 2.0 adds Blackwell support through `tcgen05` and NVFP4.
Applicability here is bounded by hardware, not by the idea: `tcgen05` does not
exist on sm_121 (see section 2), so the Blackwell and Hopper fast paths in TK do
not run on a GB10.

**TileLang, ICLR 2026.** <https://arxiv.org/abs/2504.17577>
A tiled kernel DSL that decouples dataflow from scheduling. Reported on H100:
1.36x over FlashAttention-3, 1.41x over Triton, and 1.70x over PyTorch for
attention-shaped kernels, 98% of FlashMLA for MLA, and 1.10x over vendor GEMM on
an RTX 4090. It is a way to write the fused section kernels a megakernel needs;
it is not itself a prefill engine, and its Blackwell fast paths use the same
sm_100 features the GB10 does not expose.

**CUDA cooperative groups and PDL.** <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups>
Cooperative launch plus `grid.sync()` is the vendor-supported way to keep a grid
resident across a phase boundary; Programmatic Dependent Launch lets the next
kernel start its prologue early. Hazy measured PDL as too coarse for its
per-instruction schedule, but it is the cheap option for an existing kernel
sequence.

### 2. Blackwell `tcgen05`/TMA guidance, and what a GB10 actually has

NVIDIA's datacenter-Blackwell guidance is in the CUTLASS SM100 documentation:
<https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html>.
It describes `tcgen05.mma` with block-scaled `mxf8f6f4`, `mxf4`, and `nvf4mxf4`
formats, TMA-fed warp-specialized kernels, and 128x128x256-class MMA tiles, with
CUTLASS 3.x/4.x collective builders and the Operator API. The grouped-GEMM
Operator API tutorial is at
<https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/005_grouped_gemm_contiguous_offset.html>.

That guidance does not execute on this box. The DGX Spark GB10 is sm_121, and
NVIDIA's own issue tracker records the difference:
<https://github.com/NVIDIA/dgx-spark-playbooks/issues/22> (GB10 lacks `tcgen05`,
TMEM, and NoC multicast; warp-level `mma` with block-scaled FP4 exists) and
<https://github.com/NVIDIA/cutlass/issues/2947> (a CUTLASS maintainer: "The
`tcgen05` instructions do not exist for SM121, so this is not possible to fix.
The `mma` instructions with FP4 precision do, however, exist"; better sm_12x
support was still being added in PR #3030). The engine's own attention kernel
uses `mma.sync.aligned.m16n8k16` (`src/attn_mma.inc`), which is the instruction
class that does exist here.

NVIDIA's Blackwell attention guidance separates prefill and decode for the same
reason. Its decode-phase note says the prefill kernel gives each CTA two 128-row
Q blocks to match `tcgen05.mma`'s M dimension, and that specializing the kernel
for the decode shape raises GB200 HBM throughput from 60% to about 94% of peak:
<https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_blackwell_attention_decode.html>.
That is a datacenter-Blackwell design; the same 128-row tile does not map onto a
card without `tcgen05`.

What follows for the projections: at 512 rows the engine already gets 71 to 95
TFLOP/s from cuBLASLt with algorithm 21 and zero workspace (`README.md`, measured
on this node), so the vendor library is doing the right thing at these shapes.
cuBLASLt's epilogue set is fixed: default, bias, ReLU, GELU, and auxiliary-output
variants of those, as listed in the API reference's `cublasLtEpilogue_t`:
<https://docs.nvidia.com/cuda/cublas/index.html#cublasltepilogue-t>. Anything
past that list, a norm folded into the projection or a grouped expert GEMM,
leaves the library. NVIDIA's reason to reach for CUTLASS instead is epilogue
fusion and grouped or persistent execution, not raw single-GEMM throughput; on
sm_121 the sm_100 CUTLASS kernels are unavailable, so any fused epilogue has to
be written against warp-level `mma.sync` by hand. That is exactly the structural
limit the README names: cuBLASLt cannot be called from device code, and the
projections are nine of the layer's operations.

### 3. MoE grouped GEMM

**CUTLASS grouped GEMM.** The Operator API's `IndexPtrGroupedGemmArguments` takes
a single contiguous token matrix plus per-expert offsets along M and runs the
whole batch of expert GEMMs as one kernel:
<https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/005_grouped_gemm_contiguous_offset.html>.
The block-scaled variant for NVFP4/MXFP8 experts is documented at
<https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/010_moe_grouped_gemm.html>.
One launch replaces 128 launches, the tile scheduler can spread expert problems
across SMs, and expert weights can stay in a streaming order. It does not make
each expert's M larger: with 512 tokens, top-8 routing, and 128 experts, the
average bucket is 32 rows.

**vLLM fused MoE.** A single Triton kernel consumes `sorted_token_ids` (tokens
sorted by expert, padded to the M block), `expert_ids` (one expert per M block),
and the stacked expert weights, and maps program ids to `(expert, M block, N
block)` triples with a grouped ordering for L2 reuse:
<https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py>.
Relative to a host loop of 128 per-expert GEMMs, the differences are one launch,
device-side routing and padding, block-granular expert selection, and a
cache-friendly order over the weight matrix. The per-expert arithmetic is the
same.

**TensorRT-LLM.** Its MoE developer guide splits backends by hardware: the
CUTLASS family is the SM80+ fallback, FP8 block scales run DeepGEMM on SM90 and a
Triton GEMM on SM120/121, the `tcgen05` CuTe DSL grouped-GEMM leaves cover
SM100/103/107 only, and the SM120/121-specific path is the B12x CuTe DSL family
(RTX PRO 6000 and DGX Spark):
<https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md>.
Even NVIDIA's engine does not run its datacenter grouped-GEMM kernel on a GB10.

**DeepGEMM.** M-axis contiguous grouped GEMM, a masked variant for decode, and a
fused dispatch+GEMM+activation+GEMM+combine "Mega MoE" kernel; the README reports
matching or beating tuned libraries and 1,550 TFLOP/s on an H800, with SM90/SM100
as the supported targets: <https://github.com/deepseek-ai/DeepGEMM>.

Asunaro already tested the cheap version of this idea. A purpose-built prefill
MoE kernel, one cooperative launch per layer with bucket offsets from the device
histogram and each weight row resident across its expert's bucket, was
token-identical and neutral: 0.466 s against 0.467 s at 1k, 5.196 s against
5.196 s at 8k (README, "What was tried and disproved", item 4). So on this model
the host loop's launches are not where its prefill time goes; a grouped GEMM
would have to win on per-kernel efficiency, and at 32 rows per expert the shapes
are the same.

**Sizing the weight stream from the manifest.** The manifest has 48 expert rows,
128 experts each: `w13` at 128x2304x2304 and `w2` at 128x2304x1152, NVFP4 for
layers 0 to 19 and MXFP8 for 20 to 23. The loader dequantizes every row to BF16
once (`src/engine.cu`, `k_deq_nvfp4` and `k_deq_mxfp8`), so the all-experts upper
bound for one prefill MoE call is 2.04 GB of BF16 expert weights: 1.36 GB for
`w13` and 0.68 GB for `w2`. Stored quantized, the same rows are about 0.34 plus
0.17 GB for NVFP4 and 0.68 plus 0.34 GB for MXFP8. That bound does not describe
this prompt: the host-gap run counted 402 expert iterations over 96 layer calls,
about 4.2 active experts per call, so the actual stream is about 64 MB per call
and the MoE is not the wall. The manifest arithmetic still explains why keeping
the experts quantized would bound the worst case, but it is not the measured
cost here.

### 4. Case studies of closing a multi-x gap

The measured gap in this study is about 15% at 1k and 2.2x at 8k, not the 3.5x
the README once quoted. The case studies below are still the right reference for
the size of win a kernel rebuild can produce, but they should be read as upper
bounds for a decode-shaped or training-shaped workload, not as the size of the
job here.

**Cursor, custom MXFP8 kernels (Aug 2025).**
<https://cursor.com/blog/kernels>
Reports a 3.5x faster MoE layer and 1.5x faster end-to-end training after a
complete rebuild of the kernel for Blackwell: `tcgen05` MXFP8 block-scaled MMA,
keeping dequantization on chip, and fusing quantization into the epilogue. The
change that did it was kernel structure and data movement, not launch merging.
The hardware features it relies on are the ones sm_121 does not have.

**Hazy megakernel and Cohere megakernel.** Above: 3.5x over vLLM on a B200 and
1.58x at batch 1 on an H100, both decode, both by replacing the kernel-per-layer
sequence with one persistent kernel. The shared precondition is that the baseline
spends a large fraction of each step in boundaries, which is true for decode and
is not established for a 512-token prefill.

**Together Compiler.** Above: 28% over a hand-written megakernel by compiling
and fusing per model rather than by removing more boundaries.

**FlashAttention-3.** <https://arxiv.org/abs/2407.08608> 1.5x to 2.0x over
FlashAttention-2 on an H100, 740 TFLOP/s FP16 and close to 1.2 PFLOP/s FP8, from
warp specialization, TMA, and softmax/matmul interleaving. This is the size of
win available from rebuilding one kernel, and it applies only where attention is
a meaningful share of the wall. In this engine attention is measured at about
0.07 ms of a 4.84 ms layer call, so even a perfect attention kernel moves
single-digit percent.

**SGLang.** <https://arxiv.org/abs/2312.07104> reports up to 6.4x higher
throughput from RadixAttention prefix reuse. That is a scheduling and cache win,
not a raw single-stream prefill win, and it is not what separates the two engines
on a cold 1k prompt. No published decomposition of SGLang's raw prefill advantage
on this checkpoint exists that this survey could find.

### What the literature does not show

No published engine closes a 2x single-stream prefill gap on a small batch by
merging launches alone. The large published multiples are decode megakernels at
batch 1, a training MoE rebuild on hardware with `tcgen05`, or attention kernels
where attention dominates. The consistent pattern is that a multiple-sized win
comes from changing execution granularity, and that its size is set by how much
of the baseline is boundary time. That is why experiment 2 exists: it measures
that share for the shapes this engine actually runs.

## Ranked changes

The gap this study actually has is about 15% at 1k and 2.2x at 8k. The host-gap
table rules out host launch overhead as the explanation: the
pure-host total is 42.7 ms of a 425 ms prefill, 10%, and the single largest host
gap is a wait for GPU work. The changes below are ranked by the measured GPU time
they can reach, not by how often they are proposed.

1. **Dispatch the tensor-core attention kernel and rebuild the long-context
   attention path.** Evidence: the event table puts attention at 1.103 ms per
   layer call at 1k, the second-largest GPU interval, and it grows with KV length;
   the SGLang arm is 2,730 tok/s at 1.006k and 3,597 at 7.974k while Asunaro
   falls from 2,363 to 1,649 tok/s at 8k, so the gap is context-shaped. `src/attn_mma.inc`
   already measures 2.8x over the scalar kernel and is gate-clean at 32 and 256
   tokens; it waits on the reorder gate at 1024. The instruction class it uses
   (`mma.sync.m16n8k16`) is the one sm_121 actually has.
2. **Collapse the mlp-input residual and norm stage, and the q projection, into
   tensor-core kernels.** Evidence: the `pre-router` event interval is 1.708 ms
   per call, the largest single GPU interval, and it contains the only f32
   GEMM of full hidden size in the layer (`attn_res` at 1437) plus two
   normalisations; the q projection (`gemm` at 1504) is 0.775 ms per call. Both
   are ordinary BF16-able work running outside tensor cores or with a launch
   prologue, and together they are about half the 4.84 ms call. A fused
   norm-plus-projection epilogue is exactly what the cuBLASLt epilogue set cannot
   express (section 2), so this is the hand-written-GEMM project the README names.
3. **Move the expert histogram to the device and delete the per-layer D2H copy.**
   Evidence: `cudaMemcpyAsync(hc, counts, D2H)` at engine.cu:1679 is the top host
   gap, 382.7 ms total and 3.99 ms per layer call, 90% of all host-gap time. It is
   a pageable copy, so it waits for the layer's pre-MoE GPU prefix; the win is the
   handoff and the removal of the host's 4 ms block, not 383 ms of recovered GPU
   time. The device-side routing exists (`k_moe_bucket`, the cooperative MoE); the
   measured expert population is about 4.2 experts per call for this prompt, so a
   grouped kernel or persistent MoE buys at most the expert loop's 0.7 ms per
   call. This is worth doing for the overlap and for the 5k-plus case where the
   prefix is longer, but its ceiling is the 10% pure-host share.

Deferred by operator priority: the chunk re-sweep (Experiment 1). The harness is
in `tools/sweep-chunks.sh` and was not run to completion; it waits on the
instrument findings above.

## Sources

- Hazy, Look Ma, No Bubbles: <https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>
- Hazy, tensor-parallel Llama-70B: <https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main>
- Cohere, megakernel serving engine: <https://cohere.com/blog/megakernels>
- MPK: <https://arxiv.org/abs/2512.22219>
- One Megakernel is Not Enough: <https://arxiv.org/abs/2610.35336>
- Together Compiler: <https://www.together.ai/blog/road-to-together-compiler>
- ThunderKittens: <https://github.com/HazyResearch/ThunderKittens>
- TileLang: <https://arxiv.org/abs/2504.17577>
- CUTLASS SM100 functionality: <https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html>
- CUTLASS grouped GEMM, contiguous offsets: <https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/005_grouped_gemm_contiguous_offset.html>
- CUTLASS block-scaled grouped GEMM: <https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/010_moe_grouped_gemm.html>
- GB10 missing instructions: <https://github.com/NVIDIA/dgx-spark-playbooks/issues/22>
- CUTLASS sm_121: <https://github.com/NVIDIA/cutlass/issues/2947>
- TensorRT-LLM MoE developer guide: <https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md>
- vLLM fused MoE: <https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py>
- DeepGEMM: <https://github.com/deepseek-ai/DeepGEMM>
- Cursor MXFP8 kernels: <https://cursor.com/blog/kernels>
- FlashAttention-3: <https://arxiv.org/abs/2407.08608>
- FlashAttention-4: <https://arxiv.org/abs/2603.05451>
- Blackwell persistent attention: <https://arxiv.org/abs/2610.02229>
- CUTLASS Blackwell attention, decode phase: <https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_blackwell_attention_decode.html>
- cuBLASLt epilogues: <https://docs.nvidia.com/cuda/cublas/index.html#cublasltepilogue-t>
- SGLang: <https://arxiv.org/abs/2312.07104>
- CUDA cooperative groups and PDL: <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups>
