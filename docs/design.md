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
