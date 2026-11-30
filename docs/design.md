# Design

A plan, not a promise. Steps are ordered so that each one produces something measurable, and
so that a wrong turn costs one step rather than the whole spike.

## Components

- **Oracle.** A Python reference that loads the checkpoint and generates a fixed prompt. It is
  the only source of truth on what the model is supposed to do. Generated into `oracle/`,
  git-ignored.
- **Loader.** Reads safetensors, maps names onto the C++ graph, and records which tensors are
  quantized and how. One place decides layout; nothing downstream guesses.
- **Graph.** Layer descriptors for the 24 layers: attention kind (sliding or full), expert
  count, and which of the middle twelve loop. The loop and its rank-64 cross-pass gate are
  first-class, not special cases in a loop body.
- **Attention.** One kernel family, two modes: a sliding window for 20 layers and full context
  for 4. Start at 8K context, since that is where the oracle runs.
- **MoE.** Router over 128 experts, top-8 selection, route_scale 8.0, intermediate 1152. A
  grouped GEMM comes after the naive path works.
- **Sampler.** Greedy only, until parity passes. Logit softcap 30 sits in the model, not the
  sampler.
- **Kernels.** BF16 first, so numerics can be compared without quantization in the way.
  NVFP4 and MXFP8 come last.

## Order of work

1. **Oracle.** Get the reference generating, pin the prompt and the reference token stream.
2. **Loader.** Load every tensor, assert shapes and dtypes, report the memory plan.
3. **BF16 forward.** Naive, slow, correct. One token at a time is acceptable.
4. **Parity gate.** Token-for-token match against the oracle on the fixed prompt. This is the
   gate the rest of the project stands on.
5. **Speed.** Continuous batching is out of scope; single-stream decode, measured, profiled,
   then optimized where the profile says. Every speed claim names the kernel and the day.
6. **4-bit kernels.** NVFP4 with 16-value blocks and an e4m3 block scale plus outer scale, and
   MXFP8 for the last four layers. Re-run the parity gate after each kernel swap; speed only
   counts once parity still holds.

## Invariants

- The oracle is never edited to match the engine. If they disagree, the engine is wrong until
  proven otherwise.
- Every optimization keeps a switch back to the BF16 path, so a regression can be bisected to
  a kernel instead of a commit range.
- **A helper must never use a caller's output buffer as scratch.** One instance of this cost a
  full day: `msg_gate` used `tmpA`/`tmpB` as working space while its caller, the full-attention
  loop layers, stored the q-gate and k-gate results in those same buffers. The k and v gate
  calls silently destroyed the q and k outputs, corrupting every full-attention layer inside the
  loop in passes 2 and 3 while pass 1 and all sliding layers stayed clean. Nothing crashed and
  the first tokens still matched; only a per-call cosine table located it (0.9994 through call
  22, 0.859 at call 23 — layer 11). Give every helper private scratch, and check each new kernel's
  scratch against its callers' outputs.
- **Every kernel addition gets a cosine check, not only a token check.** A token gate can pass
  on luck when the logit margin is wide. Compare the engine's hidden states against the
  reference call by call; a drop below 0.995 names the layer before any token diverges.
- Numbers quoted outside this repository state whether they are measured, quoted, or
  estimated.

## The prefill layer: a rewrite sketch, 2026-11-29

Prefill is the only place the engine is behind (decode 40.7 against ~35 on the same box;
prefill 2202/1577 against ~8500). Four kernel-level hypotheses were measured and disproved
(see the README section of that name). What follows is the sizing for the alternative — a
restructured layer — written so the decision is arithmetic rather than appetite.

### What a layer costs, measured

A 1024-token prompt at chunk 512 is 2 chunks x 48 layer calls = 96 calls in 465 ms, so
**4.84 ms per layer call**. At 8192 tokens it is 768 calls in 5196 ms, or **6.8 ms per call**
(the difference is attention growing with KV length).

The instrumented stages inside one call sum to about 2.0 ms at a 512-token chunk: q projection
0.13-0.19 ms, k and v 0.05 each, attention 0.07, router 0.14-0.24, and roughly a dozen
elementwise passes in the 0.02-0.20 ms band. That leaves **~2.8 ms per call unattributed**.
That remainder is an upper bound on launch and serialisation slack, not a measurement of it:
the profiler derives stage times from host gaps between device syncs, so it cannot separate
"the GPU was busy" from "the GPU was waiting".

### The calls, and which can merge

The layer body has 53 launch sites; a typical sliding-window prefill call executes about 20 of
them outside MoE, plus up to five per expert inside the host MoE loop (about 640 when all 128
experts are active), and it takes one device round trip per call for the expert histogram.

| group | launches | mergeable | how |
|---|---|---|---|
| RMSNorm and casts | 5-6 | yes | fold the norm and the bf16 conversion into the prologue of the projection that consumes them |
| post-attention chain | 4 (gate mul, conv, final add, cast) | yes | one elementwise kernel per layer instead of four passes |
| block bookkeeping (build/put/move/append) | 4 | partly | the ones touching the same buffer fold into one |
| projections | 9 cuBLAS calls | no | leave to cuBLASLt; measured at 71-95 TFLOPS, already the fast part |
| MoE host loop | 1 histogram + up to 640 | yes, and proven | one cooperative kernel exists and is gate-correct; it was neutral, so this merge buys nothing by itself |
| attention | 1 | no | already one kernel per call |

The MoE merge being neutral is the important negative: removing 640 launches and the per-call
device round trip changed prefill by 0.2 %. So the launch count is not what the 2.8 ms is made
of, and a rewrite that only merges MoE will not pay.

### Arithmetic for the elementwise merge

A full-tensor elementwise pass at a 512-token chunk moves 512 x 2304 x 2 bytes out and the
same back, 4.7 MB, which at the box's ~250 GB/s costs about 19 µs. Folding six such passes
into two removes roughly four round trips, ~0.16 ms per call, or 3 % of 4.84 ms. Real, but
small — the merge is worth doing as part of a rewrite, never as the reason for one.

### The sizing

The whole opportunity sits in the 2.8 ms remainder:

- If it is launch and tail latency — each small kernel finishing before the next starts, with
  the GPU idle in between — then a restructured layer that keeps work resident should recover
  half to most of it: 1k prefill from 2202 to roughly **2900-3800 tok/s** (a 30-70 % gain).
- If it is real time in kernels whose occupancy is poor at 512 rows, the fix is per-kernel
  tiling, not launch merging, and the expected win is smaller and unknown until measured.

The two plans differ, so **the first step is not a kernel**: replace the stage timer with
per-stage CUDA events (recorded on the stream, no per-stage sync) and re-measure one prefill
call. That is an hour of work and one boot, and it decides between the two plans. Everything
above is sized on an instrument that cannot yet answer the question it poses.

## The gate for numerical changes

The engine's gates have been bit-identity: same prompt, same token ids, at 32, 256 and 1024
tokens, with `src/gate.py` naming the first token that differs rather than reporting a hash
mismatch. That is the right gate for most work and the wrong gate for one class of it. Any
change that reorders a reduction — fusing two kernels that each accumulate in a different
order, moving a dot product from a warp shuffle onto tensor cores, replacing a block reduction
with a different block shape — changes the floating-point result by construction. Bit-identity
would reject a mathematically sound change every time. The rule below splits the two cases
instead of weakening either.

### 1. Reference-first

A change that does not reorder any reduction must be **bit-identical** at 32, 256 and 1024
tokens against the recorded references, and the harness must say so:

```sh
python3 src/gate.py --container asubuild --model M \
    --prompt oracle/prompt_short.txt --max-new 256 --ref oracle/gate_short_256.txt
python3 src/gate.py --container asubuild --model M \
    --prompt oracle/prompt_1k.txt   --max-new 1024 --ref oracle/gate_1k_1024.txt
```

Plus the 32-token oracle golden (`oracle/golden_short_ids.txt`) and the cosine table. Exit
status is 0 only on a full match. Divergence at any length is a defect: hunt it, do not argue
with it.

### 2. Reorder changes

A change known to reorder a reduction may diverge, but it must be *shown* to diverge for the
right reason. For each length, record:

- the first differing token index and both ids (the harness already reports this);
- the oracle's logit margin at that token — the gap between its top-1 and top-2 logits;
- the cosine between the engine's and the reference hidden state at that step;
- the largest absolute difference in logits across all compared steps, which is the number
  that stands in for "this engine's noise floor" and has to be named in the change.

Adopt the change only when the divergence sits where the margin is **below that measured
noise**: the token was not decided by more than the reordering can move. The divergence must
also be bounded — a second or later token that differs within the same run, or a cosine that
falls materially below the 0.995 invariant, means the change is a defect and gets hunted, not
excused.

### 3. The worked example

A fused block-residual kernel replaced a three-pass sequence (RMS normalisation, an fp32
GEMV, and an apply pass) with one kernel doing all three, and cut the stage from 1.015 to
0.165 ms per call — 84 %. It passed the 32-token gate, and it failed the 256-token gate:
differing token **100**, reference `149884` against engine `150787`, identical prefix 100/256,
reproduced on repeat runs of both builds. The 1024-token continuation on the second prompt was
bit-identical, so the change was not systematically wrong; it tipped one near-tie.

It was reverted, and that was correct at the time, because **the margin at token 100 was never
measured** — nobody could say whether that token was decided by more than the reordering could
move. That measurement is now mandatory before a reorder change is judged. A reverted 84 %
stage win is the price of not having it, and a shipped token flip would have been the price of
the opposite mistake.

The same discipline applies to the tensor-core attention kernel waiting in `src/attn_mma.inc`:
it is 2.8x the scalar kernel and gate-clean at 32 and 256, and it still has to pass the
reorder gate at all three lengths with margins measured before it may be dispatched.


