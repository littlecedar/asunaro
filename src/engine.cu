// Asunaro: single-rank CUDA inference engine for thinkingmachines/Inkling-2-Mini.
// Stage 3: BF16-dequantized weights, greedy decode, token gate against the HF oracle.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <array>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <functional>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(1);} } while (0)

using bf16 = __nv_bfloat16;
static constexpr int H = 2304, NH = 24, NKV = 8, DH = 128, DREL = 16, RELX = 1024,
                     SWA = 1024, VOCAB = 201024, UNP = 200058, NEXP = 128, TOPK = 8, INTER = 1152,
                     NLAYERS = 24, NLOOP = 12, PASSES = 3;
static constexpr float EPS = 1e-6f, QK_CLIP = 22.627416997969522f, REL_CLIP = 8.0f,
                       LOG_FLOOR = 8192.f, LOG_ALPHA = 0.1f, ROUTE_SCALE = 8.0f,
                       GATE_SOFT = 4.0f, UP_SOFT = 25.0f, FINAL_SOFT = 30.0f;

__device__ __constant__ float c_e4m3[256];
__device__ __constant__ float c_e2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                            -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
static bool is_full(int L) { return L == 5 || L == 11 || L == 17 || L == 23; }
static int cache_set(int L, int pass) { return pass == 0 ? L : NLAYERS + (pass - 1) * NLOOP + (L - 6); }
// execution step of a layer call, 0..47: prelude 0-5, core 6-17 x3, finale 18-23
static int exec_step(int L, int pass) {
  if (pass) return 6 + pass * NLOOP + (L - 6);
  return L < 18 ? L : L + 24;
}

// ------------------------------------------------------------------ kernels
__global__ void k_embed_norm(const int* ids, const bf16* emb, const bf16* w, bf16* out, int S) {
  int s = blockIdx.x, t = threadIdx.x;
  extern __shared__ float sh[];
  const bf16* e = emb + (size_t)ids[s] * H;
  float acc = 0.f;
  for (int i = t; i < H; i += blockDim.x) { float v = __bfloat162float(e[i]); acc += v * v; }
  sh[t] = acc; __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  float rstd = rsqrtf(sh[0] / H + EPS);
  for (int i = t; i < H; i += blockDim.x)
    out[(size_t)s * H + i] = __float2bfloat16(__bfloat162float(e[i]) * rstd * __bfloat162float(w[i]));
}

__global__ void k_norm_cast(const float* x, const bf16* w, bf16* y, float* yf, int n) {
  int r = blockIdx.x, t = threadIdx.x;
  extern __shared__ float sh[];
  const float* p = x + (size_t)r * n;
  float acc = 0.f;
  for (int i = t; i < n; i += blockDim.x) acc += p[i] * p[i];
  sh[t] = acc; __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  float rstd = rsqrtf(sh[0] / n + EPS);
  for (int i = t; i < n; i += blockDim.x) {
    float v = p[i] * rstd * __bfloat162float(w[i]);
    y[(size_t)r * n + i] = __float2bfloat16(v);
    yf[(size_t)r * n + i] = __bfloat162float(__float2bfloat16(v));
  }
}
__global__ void k_rmsnorm(const float* x, const bf16* w, bf16* y, int n) {
  int r = blockIdx.x, t = threadIdx.x;
  extern __shared__ float sh[];
  const float* p = x + (size_t)r * n;
  float acc = 0.f;
  for (int i = t; i < n; i += blockDim.x) acc += p[i] * p[i];
  sh[t] = acc; __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  float rstd = rsqrtf(sh[0] / n + EPS);
  for (int i = t; i < n; i += blockDim.x)
    y[(size_t)r * n + i] = __float2bfloat16(p[i] * rstd * __bfloat162float(w[i]));
}

__global__ void k_urms_f32(const float* x, float* y, int n) {
  int r = blockIdx.x, t = threadIdx.x;
  extern __shared__ float sh[];
  const float* p = x + (size_t)r * n;
  float acc = 0.f;
  for (int i = t; i < n; i += blockDim.x) acc += p[i] * p[i];
  sh[t] = acc; __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  float rstd = rsqrtf(sh[0] / n + EPS);
  for (int i = t; i < n; i += blockDim.x) y[(size_t)r * n + i] = p[i] * rstd;
}

// q heads: scale, L2 clip, optional log scale. blockDim 128.
__global__ void k_q_norm(bf16* q, const bf16* scale, const int* pos, int logsc) {
  int row = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
  bf16* p = q + (size_t)row * NH * DH + h * DH;
  extern __shared__ float sh[];
  float v = __bfloat162float(p[t]) * __bfloat162float(scale[h * DH + t]);
  sh[t] = v * v; __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  float f = fminf(QK_CLIP / (sqrtf(sh[0]) + 1e-6f), 1.f);
  float ls = 1.f;
  if (logsc) ls = 1.f + LOG_ALPHA * logf(fmaxf((pos[row] + 1.f) / LOG_FLOOR, 1.f));
  p[t] = __float2bfloat16(v * f * ls);
}

// k/v post-conv norm, blockDim 128, grid (S, NKV)
__global__ void k_kv_norm(bf16* x, int is_key) {
  int row = blockIdx.x, hkv = blockIdx.y, t = threadIdx.x;
  bf16* p = x + (size_t)row * NKV * DH + hkv * DH;
  extern __shared__ float sh[];
  float v = __bfloat162float(p[t]);
  sh[t] = v * v; __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  float f = is_key ? fminf(QK_CLIP / (sqrtf(sh[0]) + 1e-6f), 1.f) : rsqrtf(sh[0] / DH + EPS);
  p[t] = __float2bfloat16(v * f);
}

// depthwise causal conv k=4, fp32 weights, 3-deep history per channel; (conv+x)/sqrt(5)
// one thread per (position, channel): the 4 taps are a gather, so the position loop
// parallelises. The old version ran one thread per channel and serialised S steps, which
// used 9 blocks of 48 SMs and measured 50 GB/s against 570 for its sibling passes.
__global__ void k_sconv(const bf16* x, const bf16* w, float* hist, bf16* y, int S, int C) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * C) return;
  int s = (int)(i / C), c = (int)(i % C);
  float xin = __bfloat162float(x[i]);
  // hist holds x[s-3], x[s-2], x[s-1] for the first position, so each tap falls back into it
  float h2 = s >= 1 ? __bfloat162float(x[i - C]) : hist[c * 3 + 2];
  float h1 = s >= 2 ? __bfloat162float(x[i - 2 * C]) : (s == 1 ? hist[c * 3 + 2] : hist[c * 3 + 1]);
  float h0 = s >= 3 ? __bfloat162float(x[i - 3 * C])
                    : (s == 2 ? hist[c * 3 + 2] : (s == 1 ? hist[c * 3 + 1] : hist[c * 3 + 0]));
  float acc = __bfloat162float(w[c * 4 + 3]) * xin + __bfloat162float(w[c * 4 + 2]) * h2 +
              __bfloat162float(w[c * 4 + 1]) * h1 + __bfloat162float(w[c * 4 + 0]) * h0;
  y[i] = __float2bfloat16((acc + xin) * 0.4472135955f);
}

// history shift after the conv: the last three inputs, or the tail of old hist ++ x when S < 3
__global__ void k_sconv_hist(const bf16* x, float* hist, int S, int C) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  if (S >= 3) {
    for (int k = 0; k < 3; k++) hist[c * 3 + k] = __bfloat162float(x[(size_t)(S - 3 + k) * C + c]);
    return;
  }
  float v[3] = {hist[c * 3 + 0], hist[c * 3 + 1], hist[c * 3 + 2]};
  for (int s = 0; s < S; s++) { v[0] = v[1]; v[1] = v[2]; v[2] = __bfloat162float(x[(size_t)s * C + c]); }
  for (int k = 0; k < 3; k++) hist[c * 3 + k] = v[k];
}

// dynamic conv (full layers): taps static + per-token, divisor 3
__global__ void k_dyn_sconv(const bf16* x, const bf16* statw, const float* dyn, float* hist, bf16* y, int S, int C) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * C) return;
  int s = (int)(i / C), c = (int)(i % C);
  int hkv = c / DH;
  float xin = __bfloat162float(x[i]);
  float h2 = s >= 1 ? __bfloat162float(x[i - C]) : hist[c * 3 + 2];
  float h1 = s >= 2 ? __bfloat162float(x[i - 2 * C]) : (s == 1 ? hist[c * 3 + 2] : hist[c * 3 + 1]);
  float h0 = s >= 3 ? __bfloat162float(x[i - 3 * C])
                    : (s == 2 ? hist[c * 3 + 2] : (s == 1 ? hist[c * 3 + 1] : hist[c * 3 + 0]));
  float st[4];
  for (int q = 0; q < 4; q++) st[q] = __bfloat162float(statw[q * C + c]);
  const float* dy = dyn + (size_t)s * NKV * 4 + hkv * 4;
  float acc = (st[0] + dy[0]) * xin + (st[1] + dy[1]) * h2 + (st[2] + dy[2]) * h1 + (st[3] + dy[3]) * h0;
  y[i] = __float2bfloat16((acc + xin) / 3.0f);
}

// relative states: scale, clip, optional log scale. blockDim 16, grid (S, NH)
__global__ void k_rel_prep(bf16* rs, const bf16* scale, const int* pos, int logsc) {
  int row = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
  bf16* p = rs + (size_t)row * NH * DREL + h * DREL;
  __shared__ float sh[16];
  float v = __bfloat162float(p[t]) * __bfloat162float(scale[h * DREL + t]);
  sh[t] = v * v; __syncthreads();
  for (int off = 8; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  float f = fminf(REL_CLIP / (sqrtf(sh[0]) + 1e-6f), 1.f);
  float ls = 1.f;
  if (logsc) ls = 1.f + LOG_ALPHA * logf(fmaxf((pos[row] + 1.f) / LOG_FLOOR, 1.f));
  p[t] = __float2bfloat16(v * f * ls);
}

// flash causal attention with sink and rel bias. one warp per (query, head).
__global__ void k_attn(const bf16* q, const bf16* kc, const bf16* vc, const bf16* bias, const bf16* sink,
                       bf16* out, int S, const int* qs, int window) {
  int qstart = qs[0];
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int qi = blockIdx.x * (blockDim.x / 32) + warp;
  int h = blockIdx.y;
  if (qi >= S) return;
  int i = qstart + qi;
  const bf16* qp = q + (size_t)qi * NH * DH + h * DH;
  float qreg[4];
  for (int d = 0; d < 4; d++) qreg[d] = __bfloat162float(qp[lane + d * 32]);
  float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  int lo = window > 0 ? max(0, i - window + 1) : 0;
  int hkv = h / (NH / NKV);
  const bf16* biasrow = bias + ((size_t)qi * NH + h) * RELX;
  const bf16* kbase = kc + hkv * DH;
  const bf16* vbase = vc + hkv * DH;
  for (int j = lo; j <= i; j++) {
    const bf16* kp = kbase + (size_t)j * NKV * DH;
    float dot = 0.f;
    for (int d = 0; d < 4; d++) dot += qreg[d] * __bfloat162float(kp[lane + d * 32]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
    dot = __shfl_sync(0xffffffff, dot, 0);
    float l1 = __bfloat162float(__float2bfloat16(dot)) * (1.f / 11.313708498984761f);
    l1 = __bfloat162float(__float2bfloat16(l1));
    int d = i - j;
    if (d < RELX) l1 += __bfloat162float(biasrow[d]);
    l1 = __bfloat162float(__float2bfloat16(l1));
    float newm = fmaxf(m, l1);
    float alpha = expf(m - newm);
    float p = expf(l1 - newm);
    l = l * alpha + p;
    const bf16* vp = vbase + (size_t)j * NKV * DH;
    for (int dd = 0; dd < 4; dd++) acc[dd] = acc[dd] * alpha + p * __bfloat162float(vp[lane + dd * 32]);
    m = newm;
  }
  float sinkv = __bfloat162float(sink[(size_t)qi * NH + h]);
  float denom;
  if (sinkv > m) {
    float f = expf(m - sinkv);
    denom = l * f + 1.f;
    for (int dd = 0; dd < 4; dd++) acc[dd] *= f;
  } else {
    denom = l + expf(sinkv - m);
  }
  bf16* op = out + (size_t)qi * NH * DH + h * DH;
  for (int dd = 0; dd < 4; dd++) op[lane + dd * 32] = __float2bfloat16(acc[dd] / denom);
}

// S==1 decode path: 8 warps split the KV window of one head, then merge
// tiled prefill attention: 32 queries x 64-position shared K/V tiles, one head per block
__global__ void k_attn_tiled(const bf16* q, const bf16* kc, const bf16* vc, const bf16* bias, const bf16* sink,
                             bf16* out, int S, const int* qs, int window) {
  const int TQ = 64, TK = 64;
  __shared__ bf16 sk[TK * DH], sv[TK * DH];  // 32KB
  int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int base = qs[0];
  int hkv = h / (NH / NKV);
  int blocklo = 1 << 30, hiq = -1;
  float qreg[8][4];
  int qi[8], iq[8], lo[8];
  for (int t = 0; t < 4; t++) {
    qi[t] = blockIdx.x * TQ + warp * 8 + t;
    iq[t] = base + qi[t];
    lo[t] = window > 0 ? max(0, iq[t] - window + 1) : 0;
    if (qi[t] < S) { blocklo = min(blocklo, lo[t]); hiq = max(hiq, iq[t]); }
    const bf16* qp = q + (size_t)qi[t] * NH * DH + h * DH;
    for (int d = 0; d < 4; d++) qreg[t][d] = qi[t] < S ? __bfloat162float(qp[lane + d * 32]) : 0.f;
  }
  if (hiq < 0) return;
  float m[8], l[8], acc[8][4];
  for (int t = 0; t < 8; t++) m[t] = -INFINITY, l[t] = 0.f, acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
  const bf16* biasrow0 = bias + ((size_t)0 * NH + h) * RELX;
  for (int j0 = blocklo; j0 <= hiq; j0 += TK) {
    int nt = min(TK, hiq - j0 + 1);
    for (int idx = threadIdx.x; idx < nt * DH; idx += blockDim.x) {
      int j = idx / DH, d = idx % DH;
      sk[idx] = kc[((size_t)(j0 + j) * NKV + hkv) * DH + d];
      sv[idx] = vc[((size_t)(j0 + j) * NKV + hkv) * DH + d];
    }
    __syncthreads();
    for (int t = 0; t < 8; t++) {
      if (qi[t] >= S) continue;
      const bf16* biasrow = bias + ((size_t)qi[t] * NH + h) * RELX;
      for (int jj = 0; jj < nt; jj++) {
        int j = j0 + jj;
        if (j < lo[t] || j > iq[t]) continue;
        const bf16* kp = sk + (size_t)jj * DH;
        float dot = 0.f;
        for (int d = 0; d < 4; d++) dot += qreg[t][d] * __bfloat162float(kp[lane + d * 32]);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        dot = __shfl_sync(0xffffffff, dot, 0);
        float l1 = __bfloat162float(__float2bfloat16(dot)) * (1.f / 11.313708498984761f);
        l1 = __bfloat162float(__float2bfloat16(l1));
        int d = iq[t] - j;
        if (d < RELX) l1 += __bfloat162float(biasrow[d]);
        l1 = __bfloat162float(__float2bfloat16(l1));
        float newm = fmaxf(m[t], l1);
        float alpha = expf(m[t] - newm);
        float p = expf(l1 - newm);
        l[t] = l[t] * alpha + p;
        const bf16* vp = sv + (size_t)jj * DH;
        for (int dd = 0; dd < 4; dd++) acc[t][dd] = acc[t][dd] * alpha + p * __bfloat162float(vp[lane + dd * 32]);
        m[t] = newm;
      }
    }
    __syncthreads();
  }
  for (int t = 0; t < 8; t++) {
    if (qi[t] >= S) continue;
    float sinkv = __bfloat162float(sink[(size_t)qi[t] * NH + h]);
    float denom;
    if (sinkv > m[t]) {
      float f = expf(m[t] - sinkv);
      denom = l[t] * f + 1.f;
      for (int dd = 0; dd < 4; dd++) acc[t][dd] *= f;
    } else {
      denom = l[t] + expf(sinkv - m[t]);
    }
    bf16* op = out + (size_t)qi[t] * NH * DH + h * DH;
    for (int dd = 0; dd < 4; dd++) op[lane + dd * 32] = __float2bfloat16(acc[t][dd] / denom);
  }
  (void)biasrow0;
}

#include "attn_mma.inc"

__global__ void k_attn_dec(const bf16* q, const bf16* kc, const bf16* vc, const bf16* bias, const bf16* sink,
                           bf16* out, const int* qs, int window) {
  int i = qs[0];
  int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int hkv = h / (NH / NKV);
  const bf16* qp = q + h * DH;
  float qreg[4];
  for (int d = 0; d < 4; d++) qreg[d] = __bfloat162float(qp[lane + d * 32]);
  int lo = window > 0 ? max(0, i - window + 1) : 0;
  const bf16* biasrow = bias + h * RELX;
  const bf16* kbase = kc + (size_t)hkv * DH;
  const bf16* vbase = vc + (size_t)hkv * DH;
  float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = lo + warp; j <= i; j += 32) {
    const bf16* kp = kbase + (size_t)j * NKV * DH;
    float dot = 0.f;
    for (int d = 0; d < 4; d++) dot += qreg[d] * __bfloat162float(kp[lane + d * 32]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
    dot = __shfl_sync(0xffffffff, dot, 0);
    float l1 = __bfloat162float(__float2bfloat16(dot)) * (1.f / 11.313708498984761f);
    l1 = __bfloat162float(__float2bfloat16(l1));
    int d = i - j;
    if (d < RELX) l1 += __bfloat162float(biasrow[d]);
    l1 = __bfloat162float(__float2bfloat16(l1));
    float newm = fmaxf(m, l1);
    float alpha = expf(m - newm);
    float p = expf(l1 - newm);
    l = l * alpha + p;
    const bf16* vp = vbase + (size_t)j * NKV * DH;
    for (int dd = 0; dd < 4; dd++) acc[dd] = acc[dd] * alpha + p * __bfloat162float(vp[lane + dd * 32]);
    m = newm;
  }
  __shared__ float sh[32 * (2 + 32 * 4)];
  float* sw = sh + warp * (2 + 32 * 4);
  if (!lane) { sw[0] = m; sw[1] = l; }
  for (int dd = 0; dd < 4; dd++) sw[2 + lane * 4 + dd] = acc[dd];
  __syncthreads();
  if (warp) return;
  float M = sh[0], L = sh[1];
  float A[4] = {sh[2 + lane * 4], sh[3 + lane * 4], sh[4 + lane * 4], sh[5 + lane * 4]};
  for (int w = 1; w < 32; w++) {
    float* ow = sh + w * (2 + 32 * 4);
    float mw = ow[0], lw = ow[1];
    float newm = fmaxf(M, mw);
    float a1 = expf(M - newm), a2 = expf(mw - newm);
    L = L * a1 + lw * a2;
    for (int dd = 0; dd < 4; dd++) A[dd] = A[dd] * a1 + ow[2 + lane * 4 + dd] * a2;
    M = newm;
  }
  float sinkv = __bfloat162float(sink[h]);
  float denom;
  if (sinkv > M) {
    float f = expf(M - sinkv);
    denom = L * f + 1.f;
    for (int dd = 0; dd < 4; dd++) A[dd] *= f;
  } else {
    denom = L + expf(sinkv - M);
  }
  bf16* op = out + h * DH;
  for (int dd = 0; dd < 4; dd++) op[lane + dd * 32] = __float2bfloat16(A[dd] / denom);
}

__global__ void k_gate_mul(bf16* x, const bf16* gate, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = __float2bfloat16(__bfloat162float(x[i]) * (1.f / (1.f + expf(-__bfloat162float(gate[i])))));
}

// block attention residual over n states, Q queries; blockDim 256, one block per token
__global__ void k_attn_res(const float* q, const float* states, float* out, int n, int Q) {
  int s = blockIdx.x, t = threadIdx.x;
  extern __shared__ float sh[];
  float* sm = sh;            // Q * n
  float* rstd = sh + Q * n;  // n
  const float* st = states + (size_t)s * n * H;
  for (int j = t; j < n; j += blockDim.x) rstd[j] = 1.f;
  __syncthreads();
  for (int qi = 0; qi < Q; qi++) {
    const float* qp = q + qi * H;
    for (int j = t; j < n; j += blockDim.x) {
      float acc = 0.f;
      float rj = rstd[j];
      for (int d = 0; d < H; d++) acc += qp[d] * st[(size_t)j * H + d] * rj;
      sm[qi * n + j] = acc * 0.02083333333f;
    }
    __syncthreads();
    if (t == 0) {
      float mx = -INFINITY;
      for (int j = 0; j < n; j++) mx = fmaxf(mx, sm[qi * n + j]);
      float sum = 0.f;
      for (int j = 0; j < n; j++) { sm[qi * n + j] = expf(sm[qi * n + j] - mx); sum += sm[qi * n + j]; }
      for (int j = 0; j < n; j++) sm[qi * n + j] /= sum;
    }
    __syncthreads();
    for (int d = t; d < H; d += blockDim.x) {
      float acc = 0.f;
      for (int j = 0; j < n; j++) acc += sm[qi * n + j] * st[(size_t)j * H + d] * rstd[j];
      out[((size_t)qi * gridDim.x + s) * H + d] = acc;
    }
    __syncthreads();
  }
}

// states (S*n,H) fp32 already normalised per row? no: kernel normalises. logits (S*n,Q) from a GEMM.
__global__ void k_attn_res_apply(const float* logits, const float* states, float* out, int n, int Q) {
  int s = blockIdx.x, t = threadIdx.x;
  extern __shared__ float sh[];
  float* sm = sh;            // Q*n
  float* rstd = sh + Q * n;  // n
  const float* st = states + (size_t)s * n * H;
  for (int j = t; j < n; j += blockDim.x) rstd[j] = 1.f;
  __syncthreads();
  if (t == 0) {
    for (int qi = 0; qi < Q; qi++) {
      float mx = -INFINITY;
      for (int j = 0; j < n; j++) {
        float a = logits[((size_t)s * n + j) * Q + qi] * 0.02083333333f;
        sm[qi * n + j] = a;
        mx = fmaxf(mx, a);
      }
      float sum = 0.f;
      for (int j = 0; j < n; j++) { sm[qi * n + j] = expf(sm[qi * n + j] - mx); sum += sm[qi * n + j]; }
      for (int j = 0; j < n; j++) sm[qi * n + j] /= sum;
    }
  }
  __syncthreads();
  for (int d = t; d < H; d += blockDim.x) {
    for (int qi = 0; qi < Q; qi++) {
      float acc = 0.f;
      for (int j = 0; j < n; j++) acc += sm[qi * n + j] * st[(size_t)j * H + d] * rstd[j];
      out[((size_t)qi * gridDim.x + s) * H + d] = acc;
    }
  }
}

__global__ void k_router_logits(const bf16* x, const float* w, float* out, int S) {
  int e = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
  const bf16* xp = x + (size_t)s * H;
  const float* wp = w + (size_t)e * H;
  extern __shared__ float sh[];
  float acc = 0.f;
  for (int i = t; i < H; i += blockDim.x) acc += __bfloat162float(xp[i]) * wp[i];
  sh[t] = acc; __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  if (t == 0) out[(size_t)s * NEXP + e] = sh[0];
}

__global__ void k_router_topk(const float* logits, const float* bias, int* idx, float* w, int S) {
  int s = blockIdx.x;
  if (threadIdx.x != 0) return;
  __shared__ float sc[NEXP];
  for (int e = 0; e < NEXP; e++) sc[e] = 1.f / (1.f + expf(-logits[(size_t)s * NEXP + e]));
  int sel[TOPK];
  bool used[NEXP];
  for (int e = 0; e < NEXP; e++) used[e] = false;
  for (int k = 0; k < TOPK; k++) {
    int best = -1; float bv = -INFINITY;
    for (int e = 0; e < NEXP; e++) {
      if (used[e]) continue;
      float v = sc[e] + bias[e];
      if (v > bv) { bv = v; best = e; }
    }
    sel[k] = best; used[best] = true;
  }
  float sum = 0.f;
  for (int k = 0; k < TOPK; k++) sum += sc[sel[k]];
  for (int k = 0; k < TOPK; k++) {
    idx[(size_t)s * TOPK + k] = sel[k];
    w[(size_t)s * TOPK + k] = sc[sel[k]] / (sum + 1e-20f) * ROUTE_SCALE;
  }
}

__global__ void k_moe_bucket(const int* idx, int* counts, int* order, int S, int maxcnt) {
  int s = blockIdx.x, k = threadIdx.x;
  if (k >= TOPK) return;
  int e = idx[(size_t)s * TOPK + k];
  int pos = atomicAdd(counts + e, 1);
  order[(size_t)e * maxcnt + pos] = s * TOPK + k;
}

__global__ void k_gather(const bf16* x, const int* order, int cnt, int e, int maxcnt, bf16* out) {
  int r = blockIdx.x, t = threadIdx.x;
  if (r >= cnt) return;
  int tok = order[(size_t)e * maxcnt + r] / TOPK;
  for (int i = t; i < H; i += blockDim.x) out[(size_t)r * H + i] = x[(size_t)tok * H + i];
}

// packed NVFP4 expert GEMV: same pair mapping as k_exp_gemv, weights read as stored
__global__ void k_exp_gemv_q(const uint8_t* W, const uint8_t* Sc, const float* A, const float* D,
                             const bf16* x, const int* idx, bf16* y,
                             int rows, int C, int half, int bypair) {
  int p = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bf16* xp = x + (size_t)(bypair ? p : p / TOPK) * C;
  int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  int src = half ? (row < half ? 2 * row : 2 * (row - half) + 1) : row;
  int e = idx[p];
  const uint8_t* wr = W + ((size_t)e * rows + src) * (C / 2);
  const uint8_t* sr = Sc + ((size_t)e * rows + src) * (C / 16);
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = c_e2m1[threadIdx.x];
  __syncthreads();
  float g = A[e] / D[0];
  float acc = 0.f;
  for (int k = lane; k < C / 8; k += 32) {
    unsigned n = *(const unsigned*)(wr + 4 * k);
    float part = 0.f;
    for (int j = 0; j < 8; j++) part = fmaf(lut[(n >> (4 * j)) & 0xF], __bfloat162float(xp[8 * k + j]), part);
    unsigned sc = sr[k / 2];
    int ex = (sc >> 3) & 0xF, mant = sc & 7;
    float sv = ex == 0 ? (mant / 8.f) * 0.015625f : (1.f + mant / 8.f) * exp2f((float)(ex - 7));
    acc = fmaf(part * g, sv, acc);
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (!lane) y[(size_t)p * rows + row] = __float2bfloat16(acc);
}

// packed MXFP8 expert GEMV (layers 20-23): e4m3 values, e8m0 scale per 32
__global__ void k_exp_gemv_mx(const uint8_t* W, const uint8_t* Sc, const bf16* x, const int* idx, bf16* y,
                              int rows, int C, int half, int bypair) {
  __shared__ float elut[256];
  if (threadIdx.x < 256) elut[threadIdx.x] = c_e4m3[threadIdx.x];
  int p = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bf16* xp = x + (size_t)(bypair ? p : p / TOPK) * C;
  __syncthreads();
  int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  int src = half ? (row < half ? 2 * row : 2 * (row - half) + 1) : row;
  int e = idx[p];
  const uint8_t* wr = W + ((size_t)e * rows + src) * C;
  const uint8_t* sr = Sc + ((size_t)e * rows + src) * (C / 32);
  float acc = 0.f;
  for (int k = lane; k < C / 8; k += 32) {
    const uint8_t* wp = wr + 8 * k;
    float s = exp2f((float)sr[k / 4] - 127.f);
    float part = 0.f;
    for (int j = 0; j < 8; j++) part = fmaf(elut[wp[j]], __bfloat162float(xp[8 * k + j]), part);
    acc = fmaf(part, s, acc);
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (!lane) y[(size_t)p * rows + row] = __float2bfloat16(acc);
}

// dense single-row GEMV: y[row] = W[row,:] . x, same load pattern as k_exp_gemv
__global__ void k_gemv_bf16(const bf16* W, const bf16* x, bf16* y, int rows, int K) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  const bf16* wp = W + (size_t)row * K;
  float a0 = 0.f, a1 = 0.f;
  int kv = K / 8;
  const uint4* wv = (const uint4*)wp;
  const int4* xv = (const int4*)x;
  for (int k = lane; k < kv; k += 32) {
    uint4 v = wv[k];
    const unsigned* u = (const unsigned*)&v;
    int4 p = xv[k];
    const unsigned* xa = (const unsigned*)&p;
    a0 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[0] & 0xffff)), __bfloat162float(__ushort_as_bfloat16(xa[0] & 0xffff)), a0);
    a0 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[0] >> 16)), __bfloat162float(__ushort_as_bfloat16(xa[0] >> 16)), a0);
    a0 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[1] & 0xffff)), __bfloat162float(__ushort_as_bfloat16(xa[1] & 0xffff)), a0);
    a0 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[1] >> 16)), __bfloat162float(__ushort_as_bfloat16(xa[1] >> 16)), a0);
    a1 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[2] & 0xffff)), __bfloat162float(__ushort_as_bfloat16(xa[2] & 0xffff)), a1);
    a1 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[2] >> 16)), __bfloat162float(__ushort_as_bfloat16(xa[2] >> 16)), a1);
    a1 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[3] & 0xffff)), __bfloat162float(__ushort_as_bfloat16(xa[3] & 0xffff)), a1);
    a1 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[3] >> 16)), __bfloat162float(__ushort_as_bfloat16(xa[3] >> 16)), a1);
  }
  float acc = a0 + a1;
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (!lane) y[row] = __float2bfloat16(acc);
}

// bf16 -> NVFP4 encode: per 16 values, scale = 2^e >= blockmax/6 (exact in e4m3), g=1
__global__ void k_enc_q(const bf16* W, uint8_t* out, uint8_t* scl, int nblk) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblk) return;
  const bf16* w = W + (size_t)b * 16;
  float m = 0.f;
  for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(__bfloat162float(w[i])));
  int e = -6;
  if (m > 0.f) { e = (int)ceilf(log2f(m / 6.f)); if (e < -6) e = -6; if (e > 8) e = 8; }
  scl[b] = (uint8_t)((e + 7) << 3);
  float s = ldexpf(1.f, e);
  unsigned lo = 0, hi = 0;
  for (int i = 0; i < 16; i++) {
    float v = __bfloat162float(w[i]) / s;
    float a = fabsf(v);
    int idx = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4
            : a < 3.5f ? 5 : a < 5.f ? 6 : 7;
    unsigned code = (unsigned)idx | (v < 0.f ? 8u : 0u);
    if (i < 8) lo |= code << (4 * i); else hi |= code << (4 * (i - 8));
  }
  uint2* o = (uint2*)(out + (size_t)b * 8);
  o->x = lo; o->y = hi;
}

// dense packed NVFP4 GEMV (g folded into the encoder: scale byte carries magnitude)
__global__ void k_noop() {}
__global__ void k_gemv_q(const uint8_t* W, const uint8_t* Sc, const bf16* x, bf16* y, int rows, int C) {
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = c_e2m1[threadIdx.x];
  __syncthreads();
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  const uint8_t* wr = W + (size_t)row * (C / 2);
  const uint8_t* sr = Sc + (size_t)row * (C / 16);
  float acc = 0.f;
  for (int k = lane; k < C / 8; k += 32) {
    unsigned n = *(const unsigned*)(wr + 4 * k);
    float part = 0.f;
    for (int j = 0; j < 8; j++) part = fmaf(lut[(n >> (4 * j)) & 0xF], __bfloat162float(x[8 * k + j]), part);
    unsigned sc = sr[k / 2];
    int ex = (sc >> 3) & 0xF, mant = sc & 7;
    float sv = ex == 0 ? (mant / 8.f) * 0.015625f : (1.f + mant / 8.f) * exp2f((float)(ex - 7));
    acc = fmaf(part, sv, acc);
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (!lane) y[row] = __float2bfloat16(acc);
}

// persistent MoE: one cooperative launch for all pairs (up -> swiglu -> down -> epilogue)
namespace cg = cooperative_groups;
__device__ __forceinline__ float e4m3_of(unsigned sc) {
  int ex = (sc >> 3) & 0xF, mant = sc & 7;
  return ex == 0 ? (mant / 8.f) * 0.015625f : (1.f + mant / 8.f) * exp2f((float)(ex - 7));
}
__device__ __forceinline__ float row_dot_q(const uint8_t* wr, const uint8_t* sr, const bf16* x,
                                           const float* lut, int C, int lane) {
  float acc = 0.f;
  for (int k = lane; k < C / 8; k += 32) {
    unsigned n = *(const unsigned*)(wr + 4 * k);
    float part = 0.f;
    for (int j = 0; j < 8; j++) part = fmaf(lut[(n >> (4 * j)) & 0xF], __bfloat162float(x[8 * k + j]), part);
    acc = fmaf(part, e4m3_of(sr[k / 2]), acc);
  }
  return acc;
}
__device__ __forceinline__ float row_dot_mx(const uint8_t* wr, const uint8_t* sr, const bf16* x,
                                            const float* elut, int C, int lane) {
  float acc = 0.f;
  for (int k = lane; k < C / 8; k += 32) {
    const uint8_t* wp = wr + 8 * k;
    float part = 0.f;
    for (int j = 0; j < 8; j++) part = fmaf(elut[wp[j]], __bfloat162float(x[8 * k + j]), part);
    acc = fmaf(part, exp2f((float)sr[k / 4] - 127.f), acc);
  }
  return acc;
}
__global__ void k_moe_persist(const uint8_t* W13, const uint8_t* S13, const float* A13, const float* D13,
                              const uint8_t* W2, const uint8_t* S2, const float* A2, const float* D2,
                              const bf16* x, const int* idx, const float* wsel,
                              bf16* gug, bf16* act, bf16* y2, float* out, int S, int fmt) {
  __shared__ float lut[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = c_e4m3[i];
  __syncthreads();
  __shared__ float lut2[16];  // e2m1 values
  if (threadIdx.x < 16) lut2[threadIdx.x] = lut[0] * 0.f + c_e2m1[threadIdx.x];
  __syncthreads();
  cg::grid_group grid = cg::this_grid();
  int P = S * TOPK;
  int lane = threadIdx.x & 31;
  int gw = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  int nw = gridDim.x * (blockDim.x / 32);
  // phase 1: gate/up rows (2*INTER per pair), one row per warp
  for (int t = gw; t < P * (2 * INTER); t += nw) {
    int p = t / (2 * INTER), row = t % (2 * INTER);
    int e = idx[p];
    int src = row < INTER ? 2 * row : 2 * (row - INTER) + 1;
    int ss1 = fmt == 0 ? H / 16 : H / 32;
    const uint8_t* wr = W13 + ((size_t)e * 2 * INTER + src) * (fmt == 0 ? H / 2 : H);
    const uint8_t* sr = S13 + ((size_t)e * 2 * INTER + src) * ss1;
    const bf16* xp = x + (size_t)(p / TOPK) * H;
    float acc = fmt == 0 ? row_dot_q(wr, sr, xp, lut2, H, lane) : row_dot_mx(wr, sr, xp, lut, H, lane);
    if (fmt == 0) acc *= A13[e] / D13[0];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (!lane) gug[(size_t)p * (2 * INTER) + row] = __float2bfloat16(acc);
  }
  grid.sync();
  // phase 2: swiglu
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P * INTER; i += gridDim.x * blockDim.x) {
    int p = i / INTER, c = i % INTER;
    float g = __bfloat162float(gug[(size_t)p * 2 * INTER + c]);
    float u = __bfloat162float(gug[(size_t)p * 2 * INTER + INTER + c]);
    float a = tanhf(g / GATE_SOFT) * GATE_SOFT * (1.f / (1.f + expf(-g)));
    float b = tanhf(u / UP_SOFT) * UP_SOFT;
    act[i] = __float2bfloat16(a * b);
  }
  grid.sync();
  // phase 3: down rows (H per pair)
  for (int t = gw; t < P * H; t += nw) {
    int p = t / H, row = t % H;
    int e = idx[p];
    int ss2 = fmt == 0 ? INTER / 16 : INTER / 32;
    const uint8_t* wr = W2 + ((size_t)e * H + row) * (fmt == 0 ? INTER / 2 : INTER);
    const uint8_t* sr = S2 + ((size_t)e * H + row) * ss2;
    const bf16* xp = act + (size_t)p * INTER;
    float acc = fmt == 0 ? row_dot_q(wr, sr, xp, lut2, INTER, lane) : row_dot_mx(wr, sr, xp, lut, INTER, lane);
    if (fmt == 0) acc *= A2[e] / D2[0];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (!lane) y2[(size_t)p * H + row] = __float2bfloat16(acc);
  }
  grid.sync();
  // phase 4: weighted accumulate
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < S * H; i += gridDim.x * blockDim.x) {
    int s = i / H, d = i % H;
    float acc = 0.f;
    for (int j = 0; j < TOPK; j++) acc = fmaf(wsel[s * TOPK + j], __bfloat162float(y2[(size_t)(s * TOPK + j) * H + d]), acc);
    out[i] = acc;
  }
}

// ---- grouped expert GEMV: one block-row-tile per (token, expert) pair; no host syncs
__global__ void k_exp_gemv(const bf16* Wexp, const bf16* x, const int* idx, bf16* y,
                           int rows, int K, int bypair) {
  extern __shared__ float sx[];
  int p = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bf16* xp = x + (size_t)(bypair ? p : p / TOPK) * K;
  for (int k = threadIdx.x; k < K; k += blockDim.x) sx[k] = __bfloat162float(xp[k]);
  __syncthreads();
  int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  // 8 warps per block, one row each; K=2304 -> 72 weights per lane
  const bf16* wp = Wexp + ((size_t)idx[p] * rows + row) * (size_t)K;
  // 8 bf16 per lane per iteration: K is a multiple of 256 for both (2304, 512)
  float a0 = 0.f, a1 = 0.f;
  int kv = K / 8, k = lane;
  const uint4* wv = (const uint4*)wp;
  const float4* xv = (const float4*)sx;
  for (; k < kv; k += 32) {
    uint4 v = wv[k];
    const unsigned* u = (const unsigned*)&v;
    float4 x0 = xv[2 * k], x1 = xv[2 * k + 1];
    a0 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[0] & 0xffff)), x0.x, a0);
    a0 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[0] >> 16)), x0.y, a0);
    a0 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[1] & 0xffff)), x0.z, a0);
    a0 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[1] >> 16)), x0.w, a0);
    a1 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[2] & 0xffff)), x1.x, a1);
    a1 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[2] >> 16)), x1.y, a1);
    a1 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[3] & 0xffff)), x1.z, a1);
    a1 = fmaf(__bfloat162float(__ushort_as_bfloat16(u[3] >> 16)), x1.w, a1);
  }
  float acc = a0 + a1;
  int kt = (K / 8) * 8;  // K%8 == 0 for all H/INTER shapes here
  for (int k2 = kt + lane; k2 < K; k2 += 32) acc = fmaf(__bfloat162float(wp[k2]), sx[k2], acc);
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (!lane) y[(size_t)p * rows + row] = __float2bfloat16(acc);
}

// epilogue: out[s][d] = sum_j wsel[s][j] * y[s*TOPK+j][d]; also replaces the memset
__global__ void k_moe_accum_pairs(float* out, const bf16* y, const float* wsel, int S) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)S * H) return;
  int s = (int)(i / H), d = (int)(i % H);
  float acc = 0.f;
  for (int j = 0; j < TOPK; j++) acc = fmaf(wsel[s * TOPK + j], __bfloat162float(y[((size_t)s * TOPK + j) * H + d]), acc);
  out[i] = acc;
}

__global__ void k_swiglu(const bf16* gu, bf16* act, int rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)rows * INTER) return;
  size_t r = i / INTER, c = i % INTER;
  float g = __bfloat162float(gu[r * 2 * INTER + c]);
  float u = __bfloat162float(gu[r * 2 * INTER + INTER + c]);
  float a = tanhf(g / GATE_SOFT) * GATE_SOFT * (1.f / (1.f + expf(-g)));
  float b = tanhf(u / UP_SOFT) * UP_SOFT;
  act[i] = __float2bfloat16(a * b);
}

__global__ void k_scatter_add(float* out, const bf16* y, const int* order, const float* w, int cnt, int e, int maxcnt) {
  int r = blockIdx.x, t = threadIdx.x;
  if (r >= cnt) return;
  int flat = order[(size_t)e * maxcnt + r];
  int tok = flat / TOPK, slot = flat % TOPK;
  float ww = w[(size_t)tok * TOPK + slot];
  float* o = out + (size_t)tok * H;
  const bf16* yp = y + (size_t)r * H;
  for (int i = t; i < H; i += blockDim.x) o[i] += ww * __bfloat162float(yp[i]);
}

__global__ void k_cast(const bf16* x, float* y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __bfloat162float(x[i]);
}
__global__ void k_cast(const float* x, bf16* y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16(x[i]);
}

__global__ void k_softcap_logits(float* logits, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) logits[i] = tanhf(logits[i] / FINAL_SOFT) * FINAL_SOFT;
}

__global__ void k_build_states_b(const bf16* blocks, int b0, const bf16* x, float* out, int S, int nb, int n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)S * n * H;
  if (i >= total) return;
  int c = i % H, j = (i / H) % n, s = i / ((size_t)H * n);
  out[i] = j < nb ? __bfloat162float(blocks[((size_t)s * 5 + b0 + j) * H + c]) : __bfloat162float(x[(size_t)s * H + c]);
}

__global__ void k_build_states_f(const bf16* blocks, int b0, const float* x, float* out, int S, int nb, int n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)S * n * H;
  if (i >= total) return;
  int c = i % H, j = (i / H) % n, s = i / ((size_t)H * n);
  out[i] = j < nb ? __bfloat162float(blocks[((size_t)s * 5 + b0 + j) * H + c]) : x[(size_t)s * H + c];
}

__global__ void k_concat_bf16(const float* a, const float* b, bf16* out, size_t S) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= S * 2 * H) return;
  int c = i % H, half = (i / H) % 2, s = i / ((size_t)H * 2);
  out[i] = __float2bfloat16(half == 0 ? a[(size_t)s * H + c] : b[(size_t)s * H + c]);
}

__global__ void k_tanh(float* x, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tanhf(x[i]);
}

__global__ void k_msg_combine(float* out, const float* forget, const float* gain, const float* h,
                              const float* msg, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (1.f - forget[i]) * h[i] + gain[i] * msg[i];
}

__global__ void k_cache_write(bf16* dst, const bf16* src, const int* qs, int S, int C) {
  int qstart = qs[0];
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * C) return;
  int c = i % C, s = i / C;
  dst[(size_t)(qstart + s) * C + c] = src[i];
}

__global__ void k_resid_conv(float* res, const bf16* conv, int S) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)S * H) res[i] = __bfloat162float(conv[i]);
}

__global__ void k_resid_block(float* res, const bf16* blk, const bf16* conv, int S) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)S * H) res[i] = __bfloat162float(blk[i]) + __bfloat162float(conv[i]);
}

__global__ void k_final_add(bf16* hid, const float* res, const bf16* conv, int S) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)S * H) hid[i] = __float2bfloat16(res[i] + __bfloat162float(conv[i]));
}

// GLP projection on the post-layer residual: h <- h - alpha (h.d) d, one block per token.
// Only launched when a direction is active for this execution step, so an unsteered run
// touches nothing. d is fp32 [H]; hid is the same bf16 the next layer reads.
__global__ void k_glp_project(bf16* hid, const float* d, float alpha, int S) {
  int s = blockIdx.x, t = threadIdx.x;
  __shared__ float sh[256];
  bf16* row = hid + (size_t)s * H;
  float acc = 0.f;
  for (int i = t; i < H; i += blockDim.x) acc += __bfloat162float(row[i]) * d[i];
  sh[t] = acc; __syncthreads();
  for (int off = 128; off > 0; off >>= 1) { if (t < off) sh[t] += sh[t + off]; __syncthreads(); }
  float c = alpha * sh[0];
  for (int i = t; i < H; i += blockDim.x) row[i] = __float2bfloat16(__bfloat162float(row[i]) - c * d[i]);
}

// blocks[s][5][H] -> contiguous dst[s][cnt][H] starting at block b0
// fused post-MoE tail: float->bf16 cast, 4-tap depthwise conv, and the residual add in one
// sweep. Replaces k_cast + k_sconv + k_final_add, three launch boundaries on the same data.
__global__ void k_tail_fused(const float* moe_out, const bf16* w, float* hist, const float* res,
                             bf16* hid, int S, int C) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * C) return;
  int s = (int)(i / C), c = (int)(i % C);
  float xin = __bfloat162float(__float2bfloat16(moe_out[i]));
  float h2 = s >= 1 ? __bfloat162float(__float2bfloat16(moe_out[i - C])) : hist[c * 3 + 2];
  float h1 = s >= 2 ? __bfloat162float(__float2bfloat16(moe_out[i - 2 * C]))
                    : (s == 1 ? hist[c * 3 + 2] : hist[c * 3 + 1]);
  float h0 = s >= 3 ? __bfloat162float(__float2bfloat16(moe_out[i - 3 * C]))
                    : (s == 2 ? hist[c * 3 + 2] : (s == 1 ? hist[c * 3 + 1] : hist[c * 3 + 0]));
  float acc = __bfloat162float(w[c * 4 + 3]) * xin + __bfloat162float(w[c * 4 + 2]) * h2 +
              __bfloat162float(w[c * 4 + 1]) * h1 + __bfloat162float(w[c * 4 + 0]) * h0;
  hid[i] = __float2bfloat16(res[i] + __bfloat162float(__float2bfloat16((acc + xin) * 0.4472135955f)));
}
__global__ void k_tail_hist(const float* moe_out, float* hist, int S, int C) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  if (S >= 3) {
    for (int k = 0; k < 3; k++)
      hist[c * 3 + k] = __bfloat162float(__float2bfloat16(moe_out[(size_t)(S - 3 + k) * C + c]));
    return;
  }
  float v[3] = {hist[c * 3 + 0], hist[c * 3 + 1], hist[c * 3 + 2]};
  for (int s = 0; s < S; s++) {
    v[0] = v[1]; v[1] = v[2];
    v[2] = __bfloat162float(__float2bfloat16(moe_out[(size_t)s * C + c]));
  }
  for (int k = 0; k < 3; k++) hist[c * 3 + k] = v[k];
}

__global__ void k_blocks_slice(bf16* dst, const bf16* blocks, int b0, int cnt, int S) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * cnt * H) return;
  int c = i % H, j = (i / H) % cnt, s = i / ((size_t)H * cnt);
  dst[i] = blocks[((size_t)s * 5 + b0 + j) * H + c];
}

// move blocks[s][5][H] slices between block offsets, keeping the token-major stride
__global__ void k_blocks_move(bf16* dst, const bf16* src, int src_b0, int dst_b0, int cnt, int S) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * cnt * H) return;
  int c = i % H, j = (i / H) % cnt, s = i / ((size_t)H * cnt);
  dst[((size_t)s * 5 + dst_b0 + j) * H + c] = src[((size_t)s * 5 + src_b0 + j) * H + c];
}

// contiguous src[s][cnt][H] -> blocks[s][5][H] starting at block b0
__global__ void k_blocks_put(bf16* blocks, const bf16* src, int b0, int cnt, int S) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * cnt * H) return;
  int c = i % H, j = (i / H) % cnt, s = i / ((size_t)H * cnt);
  blocks[((size_t)s * 5 + b0 + j) * H + c] = src[i];
}

__global__ void k_block_append(bf16* blocks, const bf16* src, int nb, int S) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * H) return;
  int c = i % H, s = i / H;
  blocks[((size_t)s * 5 + nb) * H + c] = src[i];
}

__global__ void k_argmax(const float* x, int n, int* out) {
  __shared__ float sh[1024];
  __shared__ int shi[1024];
  int t = threadIdx.x;
  float best = -INFINITY; int bi = 0;
  for (int i = t; i < n; i += blockDim.x) if (x[i] > best) { best = x[i]; bi = i; }
  sh[t] = best; shi[t] = bi; __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (t < off && sh[t + off] > sh[t]) { sh[t] = sh[t + off]; shi[t] = shi[t + off]; }
    __syncthreads();
  }
  if (t == 0) *out = shi[0];
}

__global__ void k_deq_nvfp4(const uint8_t* w, const uint8_t* scale, const float* amax, const float* den,
                            bf16* out, int E, int R, int C, int half_rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)E * R * C) return;
  int c = i % C, r = (i / C) % R, e = i / ((size_t)C * R);
  int src_r = r;
  if (half_rows) src_r = (r < half_rows) ? 2 * r : 2 * (r - half_rows) + 1;
  uint8_t byte = w[((size_t)e * R + src_r) * (C / 2) + c / 2];
  int code = (c & 1) ? (byte >> 4) : (byte & 0xF);
  float s = c_e4m3[scale[((size_t)e * R + src_r) * (C / 16) + c / 16]];
  out[i] = __float2bfloat16(c_e2m1[code] * s * (amax[e] / den[0]));
}

__global__ void k_deq_mxfp8(const uint8_t* w, const uint8_t* scale, bf16* out, int E, int R, int C, int half_rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)E * R * C) return;
  int c = i % C, r = (i / C) % R, e = i / ((size_t)C * R);
  int src_r = r;
  if (half_rows) src_r = (r < half_rows) ? 2 * r : 2 * (r - half_rows) + 1;
  float v = c_e4m3[w[((size_t)e * R + src_r) * C + c]];
  float s = exp2f((float)scale[((size_t)e * R + src_r) * (C / 32) + c / 32] - 127.f);
  out[i] = __float2bfloat16(v * s);
}

// ------------------------------------------------------------------ manifest
struct Dense { std::string name; int dt; size_t off, bytes, numel; };
struct Expert { int layer; bool w13, nvfp4; int E, R, C; size_t off_w, off_s, off_a, off_d; };
struct Manifest {
  std::vector<Dense> dense;
  std::vector<Expert> experts;
  int expert_ix[24][2];
};

static Manifest load_manifest(const char* path) {
  Manifest m;
  std::memset(m.expert_ix, -1, sizeof(m.expert_ix));
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "cannot open manifest %s\n", path); exit(1); }
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string kind;
    std::getline(ss, kind, '\t');
    std::vector<std::string> c;
    std::string tok;
    while (std::getline(ss, tok, '\t')) c.push_back(tok);
    if (kind == "T") {
      Dense d;
      d.name = c[0];
      d.dt = c[1] == "bf16" ? 0 : 1;
      d.off = std::stoull(c[3]);
      d.bytes = std::stoull(c[4]);
      std::istringstream ds(c[2]);
      std::string t2;
      d.numel = 1;
      while (std::getline(ds, t2, ',')) d.numel *= (size_t)std::atoi(t2.c_str());
      m.dense.push_back(d);
    } else if (kind == "E") {
      Expert e;
      e.layer = std::atoi(c[0].c_str());
      e.w13 = c[1] == "w13";
      e.nvfp4 = c[2] == "nvfp4";
      std::istringstream ds(c[3]);
      std::string t2;
      std::vector<int> dv;
      while (std::getline(ds, t2, ',')) dv.push_back(std::atoi(t2.c_str()));
      e.E = dv[0]; e.R = dv[1]; e.C = dv[2];
      e.off_w = std::stoull(c[4]);
      e.off_s = std::stoull(c[5]);
      e.off_a = e.nvfp4 ? std::stoull(c[6]) : 0;
      e.off_d = e.nvfp4 ? std::stoull(c[7]) : 0;
      m.expert_ix[e.layer][e.w13 ? 0 : 1] = (int)m.experts.size();
      m.experts.push_back(e);
    }
  }
  return m;
}

static inline unsigned grid1(size_t n) { return (unsigned)((n + 255) / 256); }
static std::chrono::steady_clock::time_point g_ts;
static cudaStream_t g_stream = nullptr;
// stage timer: one event per stage boundary, no per-stage device sync, so the stream runs the
// way it does unprofiled. Intervals are GPU-timeline durations, not host gaps.
struct StageEv { const char* tag; cudaEvent_t e; };
static std::vector<StageEv> g_evs;
static cudaEvent_t g_pool[16384];
static int g_pooln = 0;
#define SYNC(tag) do { \
  if (profile) { \
    if (!g_pooln) for (int i_ = 0; i_ < 16384; i_++) cudaEventCreateWithFlags(&g_pool[i_], cudaEventDefault); \
    cudaEvent_t e_ = g_pool[g_pooln++ & 16383]; \
    cudaEventRecord(e_, g_stream); \
    g_evs.push_back({tag, e_}); \
  } } while (0)

// ------------------------------------------------------------------ engine
struct Engine {
  Manifest mf;
  cublasHandle_t h;
  std::map<std::string, bf16*> W;
  std::map<std::string, float*> Wf;
  std::vector<bf16*> exp_w13, exp_w2;
  int ctx = 8192;
  std::vector<float> trace;  // optional per-layer-call last-row hidden states
  bool profile = false;
  bool xgemv = true;
  int extra_launches = 0;  // --extra N: N empty launches per layer, to price a launch
  bool moe_persist = false;  // 4-kernel path is faster end-to-end on this box; --moe 1 for the cooperative kernel
  const uint8_t* base_ = nullptr;
  int exp_fmt[24][2] = {};
  std::vector<int> pv_host;
  int* qs_dev = nullptr;
  int qs_host = 0;
  struct Pack { const uint8_t* w; const uint8_t* s; };
  std::map<bf16*, Pack> qpack;

  bf16 *hid, *normed, *n3, *projb, *tmp_bf, *qb, *kb, *vb, *att, *gateb, *blocks, *rsbf,
       *bias_bf, *sinkb, *xg, *gug, *actg, *yg, *dw16, *pre_x, *pre_b, *prev_blocks, *msgb16, *logits_bf;
  float *res, *h1, *h2, *h3, *tmpA, *tmpB, *tmpC, *sg1, *sg2, *cat, *msg, *dynw, *moe_out, *logits, *rlogits,
        *gbuf, *pre_x_f, *arlogits, *catn, *sens;
  int *ids, *pos, *idx, *order, *counts, *d_argmax;
  float *wsel;
  std::vector<bf16*> kcache, vcache;
  std::vector<float*> convhist;
  std::vector<bf16*> dummy_unused;

  void init(const char* model, const char* manifest_path);
  void alloc_scratch();
  bf16* w(const std::string& n) { return W.at(n); }
  float* wf(const std::string& n);
  cublasLtHandle_t lt = nullptr;
  void gemm(bf16* Wp, bf16* x, bf16* y, int out, int rows, int K);
  void gemm_lt(bf16* Wp, bf16* x, bf16* y, int out, int rows, int K);
  void pack_w(bf16* Wp, int rows, int C);

  struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t Ad = nullptr, Bd = nullptr, Cd = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t ws = 0;
    int half = 0;
  };
  std::map<std::array<int, 4>, LtPlan> lt_cache;
  void* ws_buf = nullptr;
  size_t ws_cap = 0;
  LtPlan& lt_plan(int out, int rows, int K, int f32);
  void set_step_pos(int start) { pv_host[0] = start; qs_host = start; }
  void gemm_f32(float* Wp, float* x, float* y, int out, int rows, int K);
  void forward(const int* host_ids, int S, int qstart, bool record);
  int argmax_logits();
  void dump_last_row();
};

static void* file_map(const char* path, size_t* size) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
  *size = (size_t)lseek(fd, 0, SEEK_END);
  void* p = mmap(nullptr, *size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (p == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
  return p;
}

// ------------------------------------------------------------------ GLP steering
// GLP spec_version 1 (docs/spec/GLP.md): GGUF v3, F32 `direction.N` (N = execution step + 1),
// project mode on the post-layer residual. Additive files, other hook points, spec_version > 1
// and rank-k bases are refused rather than applied somewhere they were not calibrated for.
struct Glp {
  std::vector<float> dir;  // [48][H]; steps without a direction stay zero
  bool have[48] = {}, on[48] = {};
  float alpha = 0.f, alpha_default = 0.f;
  int n_present = 0, n_active = 0;
  std::string base_rev;
};
static Glp g_glp;
static float* d_glp = nullptr;

static bool load_glp(const char* path, Glp& g) {
  FILE* f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "glp: cannot open %s\n", path); return false; }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<char> buf((size_t)sz);
  bool ok = fread(buf.data(), 1, buf.size(), f) == buf.size();
  fclose(f);
  if (!ok) { fprintf(stderr, "glp: short read %s\n", path); return false; }
  const char* p = buf.data();
  const char* end = p + buf.size();
  auto take = [&](size_t n) {
    if ((size_t)(end - p) < n) { fprintf(stderr, "glp: truncated %s\n", path); exit(1); }
    const char* q = p; p += n; return q;
  };
  auto u32 = [&]() { uint32_t v; memcpy(&v, take(4), 4); return v; };
  auto u64 = [&]() { uint64_t v; memcpy(&v, take(8), 8); return v; };
  auto f32 = [&]() { float v; memcpy(&v, take(4), 4); return v; };
  auto str = [&]() { uint64_t n = u64(); return std::string(take((size_t)n), (size_t)n); };

  if (std::string(take(4), 4) != "GGUF") { fprintf(stderr, "glp: %s is not a GGUF file\n", path); return false; }
  uint32_t ver = u32();
  uint64_t nt = u64(), nkv = u64();
  if (ver != 3) { fprintf(stderr, "glp: GGUF v%u, need v3\n", ver); return false; }

  std::map<std::string, std::string> ks;
  std::map<std::string, double> kn;
  std::function<void(uint32_t)> skip;
  skip = [&](uint32_t t) {
    if (t == 8) { str(); return; }
    if (t == 9) {
      uint32_t at = u32();
      uint64_t n = u64();
      for (uint64_t i = 0; i < n; i++) skip(at);
      return;
    }
    size_t n = t == 0 || t == 1 || t == 7 ? 1 : t == 2 || t == 3 ? 2 : t == 4 || t == 5 || t == 6 ? 4 : 8;
    if (t > 12) { fprintf(stderr, "glp: bad GGUF value type %u\n", t); exit(1); }
    take(n);
  };
  for (uint64_t i = 0; i < nkv; i++) {
    std::string k = str();
    uint32_t t = u32();
    if (t == 8) ks[k] = str();
    else if (t == 6) kn[k] = f32();
    else if (t == 4) kn[k] = (double)u32();
    else if (t == 10) kn[k] = (double)u64();
    else skip(t);
  }
  struct Ten { std::string name; uint64_t off, dim0; uint32_t nd, dt; };
  std::vector<Ten> tens;
  for (uint64_t i = 0; i < nt; i++) {
    Ten t{str(), 0, 0, 0, 0};
    t.nd = u32();
    for (uint32_t d = 0; d < t.nd; d++) {
      uint64_t v = u64();
      if (d == 0) t.dim0 = v;
    }
    t.dt = u32();
    t.off = u64();
    tens.push_back(t);
  }
  size_t data_off = ((size_t)(p - buf.data()) + 7) & ~(size_t)7;

  auto mode = ks.find("glp.mode");
  if (mode == ks.end()) {
    fprintf(stderr, "glp: %s carries no glp.mode (additive control vector); refusing it\n", path);
    return false;
  }
  if (mode->second != "project") {
    fprintf(stderr, "glp: glp.mode '%s' is not implemented (only 'project')\n", mode->second.c_str());
    return false;
  }
  if (!kn.count("glp.spec_version") || (int)kn["glp.spec_version"] != 1) {
    fprintf(stderr, "glp: glp.spec_version %g is not implemented (only 1)\n", kn.count("glp.spec_version") ? kn["glp.spec_version"] : 0.0);
    return false;
  }
  auto hook = ks.find("glp.hook_point");
  if (hook == ks.end() || hook->second != "residual_stream_post_layer") {
    fprintf(stderr, "glp: hook_point '%s' is not residual_stream_post_layer; refusing\n",
            hook == ks.end() ? "(absent)" : hook->second.c_str());
    return false;
  }
  int rank = kn.count("glp.rank") ? (int)kn["glp.rank"] : 1;
  if (rank != 1) { fprintf(stderr, "glp: rank %d is not implemented (only 1)\n", rank); return false; }
  if (!kn.count("glp.alpha_default")) { fprintf(stderr, "glp: no glp.alpha_default\n"); return false; }
  g.alpha_default = (float)kn["glp.alpha_default"];
  auto dat = ks.find("glp.derived_at");
  if (dat != ks.end() && dat->second != hook->second)
    fprintf(stderr, "glp: warning: derived_at %s != hook_point %s\n", dat->second.c_str(), hook->second.c_str());
  auto bre = ks.find("glp.base_revision");
  if (bre == ks.end()) bre = ks.find("general.base_model.0.version");
  if (bre != ks.end()) g.base_rev = bre->second;

  for (auto& t : tens) {
    int n = 0;
    char extra = 0;
    if (sscanf(t.name.c_str(), "direction.%d%c", &n, &extra) != 1 || t.name != "direction." + std::to_string(n)) {
      fprintf(stderr, "glp: unexpected tensor '%s' (rank-k bases are not implemented)\n", t.name.c_str());
      return false;
    }
    if (n < 1 || n > 48) { fprintf(stderr, "glp: direction.%d out of range 1..48\n", n); return false; }
    if (t.dt != 0 || t.nd != 1 || t.dim0 != H) {
      fprintf(stderr, "glp: %s is dtype %u shape (%llu,), need F32 1-D (%d,)\n", t.name.c_str(), t.dt,
              (unsigned long long)t.dim0, H);
      return false;
    }
    if (data_off + t.off + (size_t)H * 4 > buf.size()) { fprintf(stderr, "glp: %s past end of file\n", t.name.c_str()); return false; }
    memcpy(g.dir.data() + (size_t)(n - 1) * H, buf.data() + data_off + t.off, (size_t)H * 4);
    if (!g.have[n - 1]) g.n_present++;
    g.have[n - 1] = true;
  }
  if (!g.n_present) { fprintf(stderr, "glp: no direction tensors\n"); return false; }
  fprintf(stderr, "glp: %s: project, residual_stream_post_layer, %d/48 directions, alpha_default %.3g, base %s\n",
          path, g.n_present, g.alpha_default, g.base_rev.empty() ? "(unrecorded)" : g.base_rev.c_str());
  return true;
}

void Engine::init(const char* model, const char* manifest_path) {
  mf = load_manifest(manifest_path);
  size_t fsize;
  void* base = file_map(model, &fsize);
  fprintf(stderr, "model mapped %.1f GB, %zu dense + %zu expert rows\n", fsize / 1e9, mf.dense.size(),
          mf.experts.size());
  for (auto& d : mf.dense) {
    if (d.dt == 0) {
      bf16* p; CUDA_CHECK(cudaMalloc(&p, d.bytes));
      CUDA_CHECK(cudaMemcpy(p, (char*)base + d.off, d.bytes, cudaMemcpyHostToDevice));
      W[d.name] = p;
    } else {
      float* p; CUDA_CHECK(cudaMalloc(&p, d.bytes));
      CUDA_CHECK(cudaMemcpy(p, (char*)base + d.off, d.bytes, cudaMemcpyHostToDevice));
      Wf[d.name] = p;
    }
  }
  float lut[256];
  for (int b = 0; b < 256; b++) {
    float sign = (b & 0x80) ? -1.f : 1.f;
    int ex = (b >> 3) & 0xF, mant = b & 7;
    lut[b] = ex == 0 ? sign * (mant / 8.f) * powf(2.f, -6.f) : sign * (1.f + mant / 8.f) * powf(2.f, ex - 7);
  }
  CUDA_CHECK(cudaMemcpyToSymbol(c_e4m3, lut, sizeof(lut)));
  CUDA_CHECK(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
  CUBLAS_CHECK(cublasCreate(&h));
  CUBLAS_CHECK(cublasSetStream(h, g_stream));
  CUBLAS_CHECK(cublasLtCreate(&lt));


  {  // merge the two (24,H) cross-pass query tensors into (12,4,H): [q, k, v, mlp]
    auto itq = Wf.find("model.middle_cycle_cross_pass_queries");
    auto itkv = Wf.find("model.middle_cycle_cross_pass_kv_queries");
    if (itq != Wf.end() && itkv != Wf.end()) {
      size_t n = (size_t)24 * H;
      std::vector<float> q(n), kv(n);
      CUDA_CHECK(cudaMemcpy(q.data(), itq->second, n * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(kv.data(), itkv->second, n * 4, cudaMemcpyDeviceToHost));
      std::vector<float> merged((size_t)NLOOP * 4 * H);
      for (int li = 0; li < NLOOP; li++) {
        std::memcpy(&merged[((size_t)li * 4 + 0) * H], &q[(size_t)(2 * li) * H], H * 4);
        std::memcpy(&merged[((size_t)li * 4 + 1) * H], &kv[(size_t)(2 * li) * H], H * 4);
        std::memcpy(&merged[((size_t)li * 4 + 2) * H], &kv[(size_t)(2 * li + 1) * H], H * 4);
        std::memcpy(&merged[((size_t)li * 4 + 3) * H], &q[(size_t)(2 * li + 1) * H], H * 4);
      }
      float* p; CUDA_CHECK(cudaMalloc(&p, merged.size() * 4));
      CUDA_CHECK(cudaMemcpy(p, merged.data(), merged.size() * 4, cudaMemcpyHostToDevice));
      Wf["model.llm.message_input.query"] = p;
    }
  }

  base_ = (const uint8_t*)base;
  auto P2 = [&](const std::string& n, int rows, int C) { auto it = W.find(n); if (it == W.end()) { fprintf(stderr, "pack miss %s\n", n.c_str()); return; } pack_w(it->second, rows, C); };
  for (int L = 0; L < 24; L++) {
    std::string pre = "model.layers." + std::to_string(L) + ".";
    P2(pre + "self_attn.q_proj.linear.weight", NH * DH, H);
    P2(pre + "self_attn.k_proj.linear.weight", NKV * DH, H);
    P2(pre + "self_attn.v_proj.linear.weight", NKV * DH, H);
    P2(pre + "self_attn.o_proj.linear.weight", H, NH * DH);
  }
  P2("lm_head.weight", UNP, H);
  exp_w13.resize(24); exp_w2.resize(24);
  const uint8_t* ub = (const uint8_t*)base;
  for (int L = 0; L < 24; L++) {
    for (int which = 0; which < 2; which++) {
      Expert& e = mf.experts[mf.expert_ix[L][which]];
      size_t out_n = (size_t)e.E * e.R * e.C;
      bf16* out; CUDA_CHECK(cudaMalloc(&out, out_n * 2));
      int half = which == 0 ? e.R / 2 : 0;
      int blocks = (int)((out_n + 255) / 256);
      exp_fmt[L][which] = e.nvfp4 ? 0 : 1;
      if (e.nvfp4) {
        k_deq_nvfp4<<<blocks, 256, 0, g_stream>>>(ub + e.off_w, ub + e.off_s, (const float*)(ub + e.off_a),
                                     (const float*)(ub + e.off_d), out, e.E, e.R, e.C, half);
      } else {
        k_deq_mxfp8<<<blocks, 256, 0, g_stream>>>(ub + e.off_w, ub + e.off_s, out, e.E, e.R, e.C, half);
      }
      CUDA_CHECK(cudaGetLastError());
      (which == 0 ? exp_w13 : exp_w2)[L] = out;
    }
    fprintf(stderr, "\rdequant layer %d/24", L + 1);
    fflush(stderr);
  }
  alloc_scratch();
}

void Engine::alloc_scratch() {
  size_t S = (size_t)ctx, N = S * H, G = S * TOPK;
  CUDA_CHECK(cudaMalloc(&hid, N * 2));
  CUDA_CHECK(cudaMalloc(&normed, N * 2));
  CUDA_CHECK(cudaMalloc(&n3, 3 * N * 2));
  CUDA_CHECK(cudaMalloc(&projb, N * 2));
  CUDA_CHECK(cudaMalloc(&tmp_bf, N * 2));
  CUDA_CHECK(cudaMalloc(&qb, S * NH * DH * 2));
  CUDA_CHECK(cudaMalloc(&kb, S * NKV * DH * 2));
  CUDA_CHECK(cudaMalloc(&vb, S * NKV * DH * 2));
  CUDA_CHECK(cudaMalloc(&att, S * NH * DH * 2));
  CUDA_CHECK(cudaMalloc(&gateb, S * NH * DH * 2));
  CUDA_CHECK(cudaMalloc(&blocks, 5 * N * 2));
  CUDA_CHECK(cudaMalloc(&rsbf, S * NH * DREL * 2));
  CUDA_CHECK(cudaMalloc(&bias_bf, S * NH * RELX * 2));
  CUDA_CHECK(cudaMalloc(&sinkb, S * NH * 2));
  CUDA_CHECK(cudaMalloc(&res, N * 4));
  CUDA_CHECK(cudaMalloc(&h1, N * 4));
  CUDA_CHECK(cudaMalloc(&h2, N * 4));
  CUDA_CHECK(cudaMalloc(&h3, 3 * N * 4));
  CUDA_CHECK(cudaMalloc(&tmpA, N * 4));
  CUDA_CHECK(cudaMalloc(&tmpB, N * 4));
  CUDA_CHECK(cudaMalloc(&tmpC, N * 4));
  CUDA_CHECK(cudaMalloc(&sg1, N * 4));
  CUDA_CHECK(cudaMalloc(&sg2, N * 4));
  CUDA_CHECK(cudaMalloc(&cat, 5 * N * 4));
  CUDA_CHECK(cudaMalloc(&msg, 4 * N * 4));
  CUDA_CHECK(cudaMalloc(&dynw, S * 32 * 4));
  CUDA_CHECK(cudaMalloc(&moe_out, N * 4));
  CUDA_CHECK(cudaMalloc(&logits, (size_t)UNP * 4));
  CUDA_CHECK(cudaMalloc(&logits_bf, (size_t)UNP * 2));
  CUDA_CHECK(cudaMalloc(&pre_x_f, N * 4));
  CUDA_CHECK(cudaMalloc(&arlogits, (size_t)S * 5 * 4 * 4));
  CUDA_CHECK(cudaMalloc(&catn, (size_t)S * 5 * H * 4));
  CUDA_CHECK(cudaMalloc(&xg, G * H * 2));
  CUDA_CHECK(cudaMalloc(&gug, G * 2 * INTER * 2));
  CUDA_CHECK(cudaMalloc(&actg, G * INTER * 2));
  CUDA_CHECK(cudaMalloc(&yg, G * H * 2));
  CUDA_CHECK(cudaMalloc(&dw16, S * 32 * 2));
  CUDA_CHECK(cudaMalloc(&pre_x, N * 2));
  CUDA_CHECK(cudaMalloc(&pre_b, 5 * N * 2));
  CUDA_CHECK(cudaMalloc(&prev_blocks, 5 * N * 2));
  CUDA_CHECK(cudaMalloc(&msgb16, 4 * N * 2));
  CUDA_CHECK(cudaMalloc(&ids, S * 4));
  CUDA_CHECK(cudaMalloc(&pos, S * 4));
  CUDA_CHECK(cudaMalloc(&idx, G * 4));
  CUDA_CHECK(cudaMalloc(&wsel, G * 4));
  CUDA_CHECK(cudaMalloc(&counts, NEXP * 4));
  CUDA_CHECK(cudaMalloc(&order, (size_t)NEXP * G * 4));
  CUDA_CHECK(cudaMalloc(&d_argmax, 4));
  CUDA_CHECK(cudaMalloc(&qs_dev, 4));
  CUDA_CHECK(cudaMalloc(&rlogits, S * NEXP * 4));
  CUDA_CHECK(cudaMalloc(&gbuf, S * 64 * 4));
  kcache.resize(48); vcache.resize(48); convhist.resize(48);
  for (int i = 0; i < 48; i++) {
    CUDA_CHECK(cudaMalloc(&kcache[i], S * NKV * DH * 2));
    CUDA_CHECK(cudaMalloc(&vcache[i], S * NKV * DH * 2));
    CUDA_CHECK(cudaMalloc(&convhist[i], (size_t)4 * H * 3 * 4));
    CUDA_CHECK(cudaMemset(convhist[i], 0, (size_t)4 * H * 3 * 4));
  }
}

float* Engine::wf(const std::string& n) {
  auto it = Wf.find(n);
  if (it != Wf.end()) return it->second;
  auto it2 = W.find(n);
  if (it2 == W.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); }
  size_t numel = 0;
  for (auto& d : mf.dense) if (d.name == n) { numel = d.numel; break; }
  float* p; CUDA_CHECK(cudaMalloc(&p, numel * 4));
  k_cast<<<grid1(numel), 256, 0, g_stream>>>(it2->second, p, numel);
  CUDA_CHECK(cudaGetLastError());
  Wf[n] = p;
  return p;
}

Engine::LtPlan& Engine::lt_plan(int out, int rows, int K, int f32) {
  std::array<int, 4> key{out, rows, K, f32};
  auto it = lt_cache.find(key);
  if (it != lt_cache.end()) return it->second;
  LtPlan p;
  cudaDataType_t dt = f32 ? CUDA_R_32F : CUDA_R_16BF;
  CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t opT = CUBLAS_OP_T;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.Ad, dt, K, out, K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.Bd, dt, K, rows, K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.Cd, dt, out, rows, out));
  cublasLtMatmulPreference_t pref;
  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  size_t limit = (size_t)64 << 20;
  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &limit, sizeof(limit)));
  cublasLtMatmulHeuristicResult_t heur;
  int nres = 0;
  CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.Ad, p.Bd, p.Cd, p.Cd, pref, 1, &heur, &nres));
  CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
  if (nres < 1) {
    fprintf(stderr, "no cublasLt algo for out=%d rows=%d k=%d f32=%d\n", out, rows, K, f32);
    exit(1);
  }
  p.algo = heur.algo;
  p.ws = heur.workspaceSize;
  if (p.ws > ws_cap) {
    if (ws_buf) CUDA_CHECK(cudaFree(ws_buf));
    CUDA_CHECK(cudaMalloc(&ws_buf, p.ws));
    ws_cap = p.ws;
  }
  auto ins = lt_cache.emplace(key, p);
  return ins.first->second;
}

void Engine::pack_w(bf16* Wp, int rows, int C) {
  int nb = (int)((size_t)rows * C / 16);
  uint8_t *w8, *s8;
  CUDA_CHECK(cudaMalloc(&w8, (size_t)rows * C / 2));
  CUDA_CHECK(cudaMalloc(&s8, (size_t)nb));
  k_enc_q<<<(nb + 255) / 256, 256, 0, g_stream>>>(Wp, w8, s8, nb);
  CUDA_CHECK(cudaGetLastError());
  qpack[Wp] = Pack{w8, s8};
}

void Engine::gemm_lt(bf16* Wp, bf16* x, bf16* y, int out, int rows, int K) {
  LtPlan& p = lt_plan(out, rows, K, 0);
  if (p.half) {
    __half alpha = __float2half(1.f), beta = __float2half(0.f);
    CUBLAS_CHECK(cublasLtMatmul(lt, p.op, &alpha, Wp, p.Ad, x, p.Bd, &beta, y, p.Cd, y, p.Cd,
                                &p.algo, ws_buf, p.ws, g_stream));
  } else {
    float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasLtMatmul(lt, p.op, &alpha, Wp, p.Ad, x, p.Bd, &beta, y, p.Cd, y, p.Cd,
                                &p.algo, ws_buf, p.ws, g_stream));
  }
}

void Engine::gemm(bf16* Wp, bf16* x, bf16* y, int out, int rows, int K) {
  if (xgemv && rows == 1 && (K % 8) == 0) {
    auto it = qpack.find(Wp);
    if (it != qpack.end()) {
      k_gemv_q<<<(out + 7) / 8, 256, 0, g_stream>>>(it->second.w, it->second.s, x, y, out, K);
      return;
    }
    k_gemv_bf16<<<(out + 7) / 8, 256, 0, g_stream>>>(Wp, x, y, out, K);
    return;
  }
  gemm_lt(Wp, x, y, out, rows, K);
}

void Engine::gemm_f32(float* Wp, float* x, float* y, int out, int rows, int K) {
  LtPlan& p = lt_plan(out, rows, K, 1);
  float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasLtMatmul(lt, p.op, &alpha, Wp, p.Ad, x, p.Bd, &beta, y, p.Cd, y, p.Cd,
                              &p.algo, ws_buf, p.ws, g_stream));
}

int Engine::argmax_logits() {
  int r;
  k_argmax<<<1, 1024, 0, g_stream>>>(logits, UNP, d_argmax);
  CUDA_CHECK(cudaMemcpyAsync(&r, d_argmax, 4, cudaMemcpyDeviceToHost, g_stream));
  CUDA_CHECK(cudaStreamSynchronize(g_stream));
  return r;
}

void Engine::dump_last_row() {}

void Engine::forward(const int* host_ids, int S, int qstart, bool record) {
  if ((int)pv_host.size() < S) pv_host.resize(S);
  for (int i = 0; i < S; i++) pv_host[i] = qstart + i;
  CUDA_CHECK(cudaMemcpyAsync(ids, host_ids, (size_t)S * 4, cudaMemcpyHostToDevice, g_stream));
  CUDA_CHECK(cudaMemcpyAsync(pos, pv_host.data(), (size_t)S * 4, cudaMemcpyHostToDevice, g_stream));
  qs_host = qstart;
  CUDA_CHECK(cudaMemcpyAsync(qs_dev, &qs_host, 4, cudaMemcpyHostToDevice, g_stream));
  k_embed_norm<<<S, 256, 256 * 4, g_stream>>>(ids, w("model.embed_tokens.weight"),
                                    w("model.embed_tokens.embed_norm.weight"), hid, S);

  size_t N = (size_t)S * H;
  int nb = 0;
  auto t_last = std::chrono::steady_clock::now();
  g_ts = t_last;

  auto record_row = [&]() {
    if (!record) return;
    CUDA_CHECK(cudaStreamSynchronize(g_stream));
    std::vector<bf16> tmp(H);
    CUDA_CHECK(cudaMemcpy(tmp.data(), hid + (size_t)(S - 1) * H, H * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < H; i++) trace.push_back(__bfloat162float(tmp[i]));
  };
  auto dump_row = [&](const char* tag, const void* src, int is_float, int count = H) {
    if (!record) return;
    CUDA_CHECK(cudaStreamSynchronize(g_stream));
    std::vector<float> row(count);
    if (is_float) {
      CUDA_CHECK(cudaMemcpy(row.data(), src, count * 4, cudaMemcpyDeviceToHost));
    } else {
      std::vector<bf16> tmp(count);
      CUDA_CHECK(cudaMemcpy(tmp.data(), src, count * 2, cudaMemcpyDeviceToHost));
      for (int i = 0; i < count; i++) row[i] = __bfloat162float(tmp[i]);
    }
    std::string p2 = std::string("build/stage_") + tag + ".bin";
    FILE* f = fopen(p2.c_str(), "wb");
    fwrite(row.data(), 4, count, f);
    fclose(f);
  };
  auto attn_res = [&](const float* q, const float* states, float* out, int n, int Q) {
    k_urms_f32<<<S * n, 256, 256 * 4, g_stream>>>(states, catn, H);
    gemm_f32(const_cast<float*>(q), catn, arlogits, Q, S * n, H);
    k_attn_res_apply<<<S, 256, (size_t)(Q + 1) * n * 4, g_stream>>>(arlogits, catn, out, n, Q);
  };
  auto msg_gate = [&](const std::string& pre, const float* hsrc, const float* m, float* out) {
    k_urms_f32<<<S, 256, 256 * 4, g_stream>>>(hsrc, sg1, H);
    k_urms_f32<<<S, 256, 256 * 4, g_stream>>>(m, sg2, H);
    k_concat_bf16<<<grid1(2 * N), 256, 0, g_stream>>>(sg1, sg2, msgb16, S);
    gemm(w(pre + "down_proj.weight"), msgb16, dw16, 64, S, 2 * H);
    k_cast<<<grid1((size_t)S * 64), 256, 0, g_stream>>>(dw16, gbuf, (size_t)S * 64);
    gemm_f32(wf(pre + "forget_gate_proj.weight"), gbuf, sg1, H, S, 64);
    gemm_f32(wf(pre + "message_gate_proj.weight"), gbuf, sg2, H, S, 64);
    k_tanh<<<grid1(N), 256, 0, g_stream>>>(sg1, N);
    k_tanh<<<grid1(N), 256, 0, g_stream>>>(sg2, N);
    k_msg_combine<<<grid1(N), 256, 0, g_stream>>>(out, sg1, sg2, hsrc, m, N);
  };

  const float* mq_all = wf("model.llm.message_input.query");

  auto layer = [&](int L, int pass, bool has_msg, int li, const bf16* msg_blocks, int msg_nb, const float* msg_x) {
    std::string pre = "model.layers." + std::to_string(L) + ".";
    bool full = is_full(L);
    int set = cache_set(L, pass);
    const float *qh, *kh, *vh;
    if (L == 0) {
      k_cast<<<grid1(N), 256, 0, g_stream>>>(hid, h1, N);
      qh = kh = vh = h1;
      if (L == 0) dump_row("00_input", hid + (size_t)(S - 1) * H, 0);
    } else {
      int n = nb + 1;
      k_build_states_b<<<grid1((size_t)S * n * H), 256, 0, g_stream>>>(blocks, 0, hid, cat, S, nb, n);
      if (full) {
        attn_res(wf(pre + "attention_input.query"), cat, h3, n, 3);
        if (L == 5) dump_row("L5_attn_input", h3 + (size_t)(S - 1) * H, 1);
        qh = h3; kh = h3 + N; vh = h3 + 2 * N;
      } else {
        attn_res(wf(pre + "attention_input.query"), cat, h1, n, 1);
        qh = kh = vh = h1;
      }
    }
    if (has_msg) {
      k_build_states_f<<<grid1((size_t)S * (msg_nb + 1) * H), 256, 0, g_stream>>>(msg_blocks, 0, msg_x, cat, S, msg_nb,
                                                                    msg_nb + 1);
      attn_res(mq_all + (size_t)li * 4 * H, cat, msg, msg_nb + 1, 4);
      if (full) {
        msg_gate(pre + "q_message_gate.", qh, msg + 0 * N, tmpA);
        msg_gate(pre + "k_message_gate.", kh, msg + 1 * N, tmpB);
        msg_gate(pre + "v_message_gate.", vh, msg + 2 * N, tmpC);
        qh = tmpA; kh = tmpB; vh = tmpC;
      } else {
        msg_gate(pre + "k_message_gate.", qh, msg + 1 * N, h2);
        msg_gate(pre + "v_message_gate.", qh, msg + 2 * N, h3);
        msg_gate(pre + "q_message_gate.", qh, msg + 0 * N, h1);
        kh = h2; vh = h3;
      }
    }
    if (full) {
      k_rmsnorm<<<S, 256, 256 * 4, g_stream>>>(qh, w(pre + "q_input_layernorm.weight"), n3, H);
      k_rmsnorm<<<S, 256, 256 * 4, g_stream>>>(kh, w(pre + "k_input_layernorm.weight"), n3 + N, H);
      k_rmsnorm<<<S, 256, 256 * 4, g_stream>>>(vh, w(pre + "v_input_layernorm.weight"), n3 + 2 * N, H);
    } else {
      k_rmsnorm<<<S, 256, 256 * 4, g_stream>>>(qh, w(pre + "input_layernorm.weight"), n3, H);
    }
    if (L == 0) dump_row("01_normed", n3 + (size_t)(S - 1) * H, 0);
    bf16* xq = n3;
    bf16* xk = full ? n3 + N : n3;
    bf16* xv = full ? n3 + 2 * N : n3;

    gemm(w(pre + "self_attn.q_proj.linear.weight"), xq, qb, NH * DH, S, H);
    if (profile) SYNC("qgemm");
    k_q_norm<<<dim3(S, NH), 128, 128 * 4, g_stream>>>(qb, w(pre + "self_attn.q_proj.norm.scale"), pos, full);
    if (profile) SYNC("qnorm");
    gemm(w(pre + "self_attn.k_proj.linear.weight"), xk, kb, NKV * DH, S, H);
    if (profile) SYNC("kgemm");
    gemm(w(pre + "self_attn.v_proj.linear.weight"), xv, vb, NKV * DH, S, H);
    if (profile) SYNC("vgemm");
    if (full) {
      gemm(w(pre + "self_attn.k_proj.sconv.weight_proj.weight"), xk, dw16, 32, S, H);
      k_cast<<<grid1((size_t)S * 32), 256, 0, g_stream>>>(dw16, dynw, (size_t)S * 32);
      k_dyn_sconv<<<grid1((size_t)S * NKV * DH), 256, 0, g_stream>>>(kb, w(pre + "self_attn.k_proj.sconv.static_weight"), dynw,
                                            convhist[set] + 0, tmp_bf, S, NKV * DH);
      k_sconv_hist<<<grid1(NKV * DH), 256, 0, g_stream>>>(kb, convhist[set] + 0, S, NKV * DH);
      CUDA_CHECK(cudaMemcpyAsync(kb, tmp_bf, (size_t)S * NKV * DH * 2, cudaMemcpyDeviceToDevice, g_stream));
    if (profile) SYNC("kconv");
      gemm(w(pre + "self_attn.v_proj.sconv.weight_proj.weight"), xv, dw16, 32, S, H);
      k_cast<<<grid1((size_t)S * 32), 256, 0, g_stream>>>(dw16, dynw, (size_t)S * 32);
      k_dyn_sconv<<<grid1((size_t)S * NKV * DH), 256, 0, g_stream>>>(vb, w(pre + "self_attn.v_proj.sconv.static_weight"), dynw,
                                            convhist[set] + H * 3, tmp_bf, S, NKV * DH);
      k_sconv_hist<<<grid1(NKV * DH), 256, 0, g_stream>>>(vb, convhist[set] + H * 3, S, NKV * DH);
      CUDA_CHECK(cudaMemcpyAsync(vb, tmp_bf, (size_t)S * NKV * DH * 2, cudaMemcpyDeviceToDevice, g_stream));
    if (profile) SYNC("vconv");
    } else {
      // the conv gathers from neighbouring positions, so an in-place pass would race itself
      k_sconv<<<grid1((size_t)S * NKV * DH), 256, 0, g_stream>>>(kb, w(pre + "self_attn.k_proj.sconv.conv1d.weight"),
                                        convhist[set] + 0, tmp_bf, S, NKV * DH);
      k_sconv_hist<<<grid1(NKV * DH), 256, 0, g_stream>>>(kb, convhist[set] + 0, S, NKV * DH);
      CUDA_CHECK(cudaMemcpyAsync(kb, tmp_bf, (size_t)S * NKV * DH * 2, cudaMemcpyDeviceToDevice, g_stream));
      k_sconv<<<grid1((size_t)S * NKV * DH), 256, 0, g_stream>>>(vb, w(pre + "self_attn.v_proj.sconv.conv1d.weight"),
                                        convhist[set] + H * 3, tmp_bf, S, NKV * DH);
      k_sconv_hist<<<grid1(NKV * DH), 256, 0, g_stream>>>(vb, convhist[set] + H * 3, S, NKV * DH);
      CUDA_CHECK(cudaMemcpyAsync(vb, tmp_bf, (size_t)S * NKV * DH * 2, cudaMemcpyDeviceToDevice, g_stream));
    }
    if (L == 5) dump_row("L5_q", qb + (size_t)(S - 1) * NH * DH, 0, NH * DH);
    k_kv_norm<<<dim3(S, NKV), 128, 128 * 4, g_stream>>>(kb, 1);
    if (profile) SYNC("kvn");
    k_kv_norm<<<dim3(S, NKV), 128, 128 * 4, g_stream>>>(vb, 0);
    if (L == 5) {
      dump_row("L5_k", kb + (size_t)(S - 1) * NKV * DH, 0, NKV * DH);
      dump_row("L5_v", vb + (size_t)(S - 1) * NKV * DH, 0, NKV * DH);
    }

    gemm(w(pre + "self_attn.relative_position_bias.linear.weight"), xq, rsbf, NH * DREL, S, H);
    if (profile) SYNC("rel");
    k_rel_prep<<<dim3(S, NH), 16, 0, g_stream>>>(rsbf, w(pre + "self_attn.relative_position_bias.norm.scale"), pos, full);
    {
      float one = 1.f, zero = 0.f;
      cublasLtMatmulDesc_t op;
      cublasLtMatrixLayout_t Ad, Bd, Cd;
      CUBLAS_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16BF, RELX, DREL, RELX));
      CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16BF, DREL, S * NH, DREL));
      CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16BF, RELX, S * NH, RELX));
      CUBLAS_CHECK(cublasLtMatmul(lt, op, &one, w(pre + "self_attn.relative_position_bias.proj"), Ad,
                                  rsbf, Bd, &zero, bias_bf, Cd, bias_bf, Cd, nullptr, nullptr, 0, g_stream));
      cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
      cublasLtMatmulDescDestroy(op);
    }
    gemm(w(pre + "self_attn.sink_proj.weight"), xq, sinkb, NH, S, H);
    if (L == 0) { dump_row("11_sink", sinkb + (size_t)(S - 1) * NH, 0, NH); dump_row("10_bias", bias_bf + (size_t)((S - 1) * NH) * RELX, 0, RELX); dump_row("02_q", qb + (size_t)(S - 1) * NH * DH, 0, NH * DH); dump_row("03_k", kb + (size_t)(S - 1) * NKV * DH, 0, NKV * DH); dump_row("03_v", vb + (size_t)(S - 1) * NKV * DH, 0, NKV * DH); }
    if (profile) SYNC("sink");
    k_cache_write<<<grid1((size_t)S * NKV * DH), 256, 0, g_stream>>>(kcache[set], kb, qs_dev, S, NKV * DH);
    k_cache_write<<<grid1((size_t)S * NKV * DH), 256, 0, g_stream>>>(vcache[set], vb, qs_dev, S, NKV * DH);
    if (profile) SYNC("pre-attn");
    if (S == 1)
      k_attn_dec<<<NH, 1024, 0, g_stream>>>(qb, kcache[set], vcache[set], bias_bf, sinkb, att, qs_dev, full ? 0 : SWA);
    else if (S >= 64)
      k_attn_tiled<<<dim3((S + 63) / 64, NH), 256, 0, g_stream>>>(qb, kcache[set], vcache[set], bias_bf, sinkb, att, S,
                                                  qs_dev, full ? 0 : SWA);
    else
      k_attn<<<dim3((S + 7) / 8, NH), 256, 0, g_stream>>>(qb, kcache[set], vcache[set], bias_bf, sinkb, att, S, qs_dev,
                                             full ? 0 : SWA);
    if (profile) SYNC("attn");
    gemm(w(pre + "self_attn.o_proj.gate_proj.weight"), xq, gateb, NH * DH, S, H);
    if (L == 0) dump_row("04_att", att + (size_t)(S - 1) * NH * DH, 0, NH * DH);
    if (L == 0) dump_row("12_gate", gateb + (size_t)(S - 1) * NH * DH, 0, NH * DH);
    k_gate_mul<<<grid1((size_t)S * NH * DH), 256, 0, g_stream>>>(att, gateb, (size_t)S * NH * DH);
    gemm(w(pre + "self_attn.o_proj.linear.weight"), att, projb, H, S, NH * DH);
    if (L == 5) dump_row("L5_att", projb + (size_t)(S - 1) * H, 0);
    if (L == 0) dump_row("05_oproj", projb + (size_t)(S - 1) * H, 0);
    k_sconv<<<grid1((size_t)S * H), 256, 0, g_stream>>>(projb, w(pre + "post_attention_convolution.conv1d.weight"),
                               convhist[set] + 2 * H * 3, tmp_bf, S, H);
    k_sconv_hist<<<grid1(H), 256, 0, g_stream>>>(projb, convhist[set] + 2 * H * 3, S, H);
    if (L % 6 == 0) {
      k_block_append<<<grid1(N), 256, 0, g_stream>>>(blocks, hid, nb, S);
      nb++;
      k_resid_conv<<<grid1(N), 256, 0, g_stream>>>(res, tmp_bf, S);
    } else {
      k_resid_block<<<grid1(N), 256, 0, g_stream>>>(res, hid, tmp_bf, S);
    }
    if (L == 0) dump_row("06_attnconv", tmp_bf + (size_t)(S - 1) * H, 0);
    k_build_states_f<<<grid1((size_t)S * (nb + 1) * H), 256, 0, g_stream>>>(blocks, 0, res, cat, S, nb, nb + 1);
    if (profile) SYNC("pre-mlp_input");
    attn_res(wf(pre + "mlp_input.query"), cat, h1, nb + 1, 1);
    if (has_msg) msg_gate(pre + "mlp_message_gate.", h1, msg + 3 * N, h1);
    if (L == 0) dump_row("07_mlpinput", h1 + (size_t)(S - 1) * H, 1);
    k_norm_cast<<<S, 256, 256 * 4, g_stream>>>(h1, w(pre + "post_attention_layernorm.weight"), normed, tmpA, H);
    if (L == 0) dump_row("08_postnorm", normed + (size_t)(S - 1) * H, 0);
    // ---- MoE
    if (profile) SYNC("pre-router");
    gemm_f32(wf(pre + "mlp.gate.weight"), tmpA, rlogits, NEXP, S, H);
    k_router_topk<<<S, 1, 0, g_stream>>>(rlogits, wf(pre + "mlp.gate.e_score_correction_bias"), idx, wsel, S);
    if (profile) SYNC("router");
    if (L == 0 && record) {
      CUDA_CHECK(cudaStreamSynchronize(g_stream));
      std::vector<int> hi(TOPK);
      std::vector<float> hw(TOPK);
      CUDA_CHECK(cudaMemcpy(hi.data(), idx + (size_t)(S - 1) * TOPK, TOPK * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hw.data(), wsel + (size_t)(S - 1) * TOPK, TOPK * 4, cudaMemcpyDeviceToHost));
      FILE* fr = fopen("build/stage_13_router.bin", "wb");
      fwrite(hi.data(), 4, TOPK, fr);
      fclose(fr);
      fr = fopen("build/stage_14_wsel.bin", "wb");
      fwrite(hw.data(), 4, TOPK, fr);
      fclose(fr);
    }
    if (xgemv && S <= 8 && moe_persist) {
      const Expert& xe = mf.experts[mf.expert_ix[L][0]];
      const Expert& ye = mf.experts[mf.expert_ix[L][1]];
      static int nblk = 0;
      if (!nblk) {
        int per = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, (const void*)k_moe_persist, 256, 0);
        int sm = 0;
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
        nblk = max(1, per * sm);
      }
      const uint8_t* w13 = base_ + xe.off_w;
      const uint8_t* s13 = base_ + xe.off_s;
      const float* a13 = (const float*)(base_ + xe.off_a);
      const float* d13 = (const float*)(base_ + xe.off_d);
      const uint8_t* w2 = base_ + ye.off_w;
      const uint8_t* s2 = base_ + ye.off_s;
      const float* a2 = (const float*)(base_ + ye.off_a);
      const float* d2 = (const float*)(base_ + ye.off_d);
      int fmt = exp_fmt[L][0];
      void* args[] = {(void*)&w13, (void*)&s13, (void*)&a13, (void*)&d13,
                      (void*)&w2, (void*)&s2, (void*)&a2, (void*)&d2,
                      (void*)&normed, (void*)&idx, (void*)&wsel,
                      (void*)&gug, (void*)&actg, (void*)&yg, (void*)&moe_out, (void*)&S, (void*)&fmt};
      CUDA_CHECK(cudaLaunchCooperativeKernel((const void*)k_moe_persist, dim3(nblk), dim3(256), args, 0, g_stream));
      if (profile) SYNC("moe");
    } else if (xgemv && S <= 8) {
      int P = S * TOPK;
      const Expert& xe = mf.experts[mf.expert_ix[L][0]];
      const Expert& ye = mf.experts[mf.expert_ix[L][1]];
      if (exp_fmt[L][0] == 0) {
        k_exp_gemv_q<<<dim3(2 * INTER / 8, P), 256, 0, g_stream>>>(
            base_ + xe.off_w, base_ + xe.off_s, (const float*)(base_ + xe.off_a), (const float*)(base_ + xe.off_d),
            normed, idx, gug, 2 * INTER, H, INTER, 0);
        if (profile) SYNC("moe_up");
        k_swiglu<<<grid1((size_t)P * INTER), 256, 0, g_stream>>>(gug, actg, P);
        if (profile) SYNC("moe_sw");
        k_exp_gemv_q<<<dim3(H / 8, P), 256, 0, g_stream>>>(
            base_ + ye.off_w, base_ + ye.off_s, (const float*)(base_ + ye.off_a), (const float*)(base_ + ye.off_d),
            actg, idx, yg, H, INTER, 0, 1);
        if (profile) SYNC("moe_dn");
      } else {
        k_exp_gemv_mx<<<dim3(2 * INTER / 8, P), 256, 0, g_stream>>>(
            base_ + xe.off_w, base_ + xe.off_s, normed, idx, gug, 2 * INTER, H, INTER, 0);
        k_swiglu<<<grid1((size_t)P * INTER), 256, 0, g_stream>>>(gug, actg, P);
        k_exp_gemv_mx<<<dim3(H / 8, P), 256, 0, g_stream>>>(
            base_ + ye.off_w, base_ + ye.off_s, actg, idx, yg, H, INTER, 0, 1);
      }
      k_moe_accum_pairs<<<grid1((size_t)S * H), 256, 0, g_stream>>>(moe_out, yg, wsel, S);
      if (profile) SYNC("moe_acc");
    } else if (xgemv && S <= 8 && false) {
      int P = S * TOPK;
      k_exp_gemv<<<dim3(2 * INTER / 8, P), 256, (size_t)H * 4, g_stream>>>(exp_w13[L], normed, idx, gug, 2 * INTER, H, 0);
      k_swiglu<<<grid1((size_t)P * INTER), 256, 0, g_stream>>>(gug, actg, P);
      k_exp_gemv<<<dim3(H / 8, P), 256, (size_t)INTER * 4, g_stream>>>(exp_w2[L], actg, idx, yg, H, INTER, 1);
      k_moe_accum_pairs<<<grid1((size_t)S * H), 256, 0, g_stream>>>(moe_out, yg, wsel, S);
    } else {
    CUDA_CHECK(cudaMemsetAsync(counts, 0, NEXP * 4, g_stream));
    k_moe_bucket<<<S, TOPK, 0, g_stream>>>(idx, counts, order, S, S * TOPK);
    int hc[NEXP];
    CUDA_CHECK(cudaMemcpyAsync(hc, counts, NEXP * 4, cudaMemcpyDeviceToHost, g_stream));
    CUDA_CHECK(cudaStreamSynchronize(g_stream));
    CUDA_CHECK(cudaMemsetAsync(moe_out, 0, N * 4, g_stream));
    for (int e = 0; e < NEXP; e++) {
      if (!hc[e]) continue;
      int cnt = hc[e];
      k_gather<<<cnt, 256, 0, g_stream>>>(normed, order, cnt, e, S * TOPK, xg);
      gemm(exp_w13[L] + (size_t)e * 2 * INTER * H, xg, gug, 2 * INTER, cnt, H);
      k_swiglu<<<grid1((size_t)cnt * INTER), 256, 0, g_stream>>>(gug, actg, cnt);
      gemm(exp_w2[L] + (size_t)e * H * INTER, actg, yg, H, cnt, INTER);
      k_scatter_add<<<cnt, 256, 0, g_stream>>>(moe_out, yg, order, wsel, cnt, e, S * TOPK);
    }
    }
    if (profile) SYNC("moe_ep");
    if (record) {
      k_cast<<<grid1(N), 256, 0, g_stream>>>(moe_out, tmp_bf, N);
      if (L == 0) dump_row("09_moe", tmp_bf + (size_t)(S - 1) * H, 0);
      k_sconv<<<grid1((size_t)S * H), 256, 0, g_stream>>>(tmp_bf, w(pre + "post_mlp_convolution.conv1d.weight"),
                                 convhist[set] + 3 * H * 3, projb, S, H);
      k_sconv_hist<<<grid1(H), 256, 0, g_stream>>>(tmp_bf, convhist[set] + 3 * H * 3, S, H);
      k_final_add<<<grid1(N), 256, 0, g_stream>>>(hid, res, projb, S);
    } else {
      k_tail_fused<<<grid1(N), 256, 0, g_stream>>>(moe_out, w(pre + "post_mlp_convolution.conv1d.weight"),
                                   convhist[set] + 3 * H * 3, res, hid, S, H);
      k_tail_hist<<<grid1(H), 256, 0, g_stream>>>(moe_out, convhist[set] + 3 * H * 3, S, H);
    }
    for (int x_ = 0; x_ < extra_launches; x_++) k_noop<<<1, 32, 0, g_stream>>>();
    {
      int step = exec_step(L, pass);
      if (g_glp.on[step])
        k_glp_project<<<S, 256, 0, g_stream>>>(hid, d_glp + (size_t)step * H, g_glp.alpha, S);
    }
    if (profile) SYNC("final_add");
    if (profile && getenv("ASUNARO_LAYER_TRACE")) {
      CUDA_CHECK(cudaDeviceSynchronize());
      auto t = std::chrono::steady_clock::now();
      fprintf(stderr, "  L%d pass%d %6.1f ms\n", L, pass,
              std::chrono::duration<double, std::milli>(t - t_last).count());
      t_last = t;
    }
    record_row();
  };

  for (int L = 0; L < 6; L++) layer(L, 0, false, 0, nullptr, 0, nullptr);
  CUDA_CHECK(cudaMemcpyAsync(pre_x, hid, N * 2, cudaMemcpyDeviceToDevice, g_stream));
  int n_pre = nb;
  k_blocks_slice<<<grid1((size_t)S * n_pre * H), 256, 0, g_stream>>>(pre_b, blocks, 0, n_pre, S);
  for (int L = 6; L < 18; L++) layer(L, 0, false, 0, nullptr, 0, nullptr);
  for (int pass = 1; pass < PASSES; pass++) {
    int b0 = n_pre + 1, cnt_prev = nb - b0;
    k_blocks_move<<<grid1((size_t)S * cnt_prev * H), 256, 0, g_stream>>>(prev_blocks, blocks, b0, 0, cnt_prev, S);
    k_cast<<<grid1(N), 256, 0, g_stream>>>(hid, pre_x_f, N);
    k_blocks_put<<<grid1((size_t)S * n_pre * H), 256, 0, g_stream>>>(blocks, pre_b, 0, n_pre, S);
    CUDA_CHECK(cudaMemcpyAsync(hid, pre_x, N * 2, cudaMemcpyDeviceToDevice, g_stream));
    nb = n_pre;
    const float* px = pre_x_f;
    for (int li = 0; li < NLOOP; li++)
      layer(6 + li, pass, true, li, prev_blocks, cnt_prev, px);
  }
  for (int L = 18; L < 24; L++) layer(L, 0, false, 0, nullptr, 0, nullptr);

  fprintf(stderr, "final: nb=%d S=%d\n", nb, S);
  k_build_states_b<<<grid1((size_t)S * (nb + 1) * H), 256, 0, g_stream>>>(blocks, 0, hid, cat, S, nb, nb + 1);
  fprintf(stderr, "final: states built\n");
  attn_res(wf("model.final_input.query"), cat, h1, nb + 1, 1);
  fprintf(stderr, "final: attn_res done\n");
  if (record) dump_row("final_pre_norm", h1 + (size_t)(S - 1) * H, 1);
  k_rmsnorm<<<S, 256, 256 * 4, g_stream>>>(h1, w("model.norm.weight"), normed, H);
  fprintf(stderr, "final: normed\n");
  if (record) dump_row("final_normed", normed + (size_t)(S - 1) * H, 0);
  if (record) dump_row("final_pre_norm", h1 + (size_t)(S - 1) * H, 1);
  fprintf(stderr, "final: dumps done\n");
  gemm(w("lm_head.weight"), normed + (size_t)(S - 1) * H, logits_bf, UNP, 1, H);
  k_cast<<<grid1((size_t)UNP), 256, 0, g_stream>>>(logits_bf, logits, (size_t)UNP);
  k_softcap_logits<<<grid1((size_t)UNP), 256, 0, g_stream>>>(logits, UNP);
  if (record) {
    std::vector<float> lg(UNP);
    CUDA_CHECK(cudaMemcpy(lg.data(), logits, (size_t)UNP * 4, cudaMemcpyDeviceToHost));
    FILE* fl = fopen("build/logits.bin", "wb");
    fwrite(lg.data(), 4, UNP, fl);
    fclose(fl);
  }
}

// ------------------------------------------------------------------ main
int main(int argc, char** argv) {
  std::string model, manifest, tokens_path, expect_path, dump_path;
  int maxnew = 32, ctx = 8192;
  bool use_trace = false, dump_only = false;
  std::string headtest;
  int logitsat = -1;
  bool logitsall = false;
  bool prof_flag = false, xg_flag = true, graph_flag = true, mp_flag = false;
  int extra_launches = 0;
  int chunk_flag = 512;  // sweep knee at both 1k and 8k on this box
  bool warm_flag = true;
  std::string glp_path, glp_layers;
  float glp_alpha = -1.f;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--manifest") manifest = nx();
    else if (a == "--tokens") tokens_path = nx();
    else if (a == "--expect") expect_path = nx();
    else if (a == "--dump") dump_path = nx();
    else if (a == "--max-new") maxnew = std::atoi(nx().c_str());
    else if (a == "--ctx") ctx = std::atoi(nx().c_str());
    else if (a == "--profile") prof_flag = true;
    else if (a == "--graph") graph_flag = std::atoi(nx().c_str()) != 0;
    else if (a == "--xgemv") xg_flag = std::atoi(nx().c_str()) != 0;
    else if (a == "--moe") mp_flag = std::atoi(nx().c_str()) != 0;
    else if (a == "--chunk") chunk_flag = std::atoi(nx().c_str());
    else if (a == "--warm") warm_flag = std::atoi(nx().c_str()) != 0;
    else if (a == "--dumponly") dump_only = true;
    else if (a == "--glp") glp_path = nx();
    else if (a == "--glp-alpha") glp_alpha = (float)atof(nx().c_str());
    else if (a == "--glp-layers") glp_layers = nx();
    else if (a == "--headtest") headtest = nx();
    else if (a == "--logitsat") logitsat = std::atoi(nx().c_str());
    else if (a == "--logitsall") logitsall = true;
  }
  if (model.empty() || manifest.empty() || tokens_path.empty()) {
    fprintf(stderr, "usage: asunaro --model F --manifest F --tokens F [--max-new N] [--expect F] [--dump F]\n"
                    "               [--glp FILE --glp-alpha A --glp-layers N|A-B[,..]]\n");
    return 1;
  }
  auto read_ints = [](const std::string& path) {
    std::vector<int> v;
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    int x;
    while (f >> x) v.push_back(x);
    return v;
  };
  std::vector<int> prompt = read_ints(tokens_path);
  std::vector<int> expect;
  if (!expect_path.empty()) expect = read_ints(expect_path);
  use_trace = !dump_path.empty();

  Engine e;
  e.ctx = ctx;
  e.profile = prof_flag;
  e.xgemv = xg_flag;
  e.moe_persist = mp_flag;
  e.extra_launches = extra_launches;
  if (!glp_path.empty()) {
    g_glp.dir.assign((size_t)48 * H, 0.f);
    if (!load_glp(glp_path.c_str(), g_glp)) return 1;
    for (int s = 0; s < 48; s++) g_glp.on[s] = g_glp.have[s];
    if (!glp_layers.empty()) {
      for (int s = 0; s < 48; s++) g_glp.on[s] = false;
      std::stringstream ls(glp_layers);
      std::string item;
      while (std::getline(ls, item, ',')) {
        int a0 = 0, b0 = 0;
        char extra = 0;
        if (sscanf(item.c_str(), "%d-%d%c", &a0, &b0, &extra) == 2) {
          if (a0 < 1 || b0 > 48 || a0 > b0) { fprintf(stderr, "glp: bad --glp-layers %s\n", item.c_str()); return 1; }
          for (int n = a0; n <= b0; n++) g_glp.on[n - 1] = g_glp.have[n - 1];
        } else if (sscanf(item.c_str(), "%d%c", &a0, &extra) == 1) {
          if (a0 < 1 || a0 > 48) { fprintf(stderr, "glp: bad --glp-layers %s\n", item.c_str()); return 1; }
          g_glp.on[a0 - 1] = g_glp.have[a0 - 1];
        } else {
          fprintf(stderr, "glp: bad --glp-layers %s\n", item.c_str());
          return 1;
        }
      }
    }
    g_glp.n_active = 0;
    for (int s = 0; s < 48; s++) g_glp.n_active += g_glp.on[s] ? 1 : 0;
    g_glp.alpha = glp_alpha >= 0.f ? glp_alpha : g_glp.alpha_default;
    if (!std::isfinite(g_glp.alpha) || g_glp.alpha < 0.f) { fprintf(stderr, "glp: bad alpha %g\n", g_glp.alpha); return 1; }
    if (!g_glp.n_active) { fprintf(stderr, "glp: --glp-layers selected no direction the file carries\n"); return 1; }
    CUDA_CHECK(cudaMalloc(&d_glp, (size_t)48 * H * 4));
    CUDA_CHECK(cudaMemcpy(d_glp, g_glp.dir.data(), (size_t)48 * H * 4, cudaMemcpyHostToDevice));
    fprintf(stderr, "glp: steering %d of 48 execution steps, alpha %.3g (%s)\n", g_glp.n_active, g_glp.alpha,
            glp_alpha >= 0.f ? "override" : "file default");
  }
  e.init(model.c_str(), manifest.c_str());
  if (!headtest.empty()) {
    std::vector<float> hf(H);
    FILE* fh = fopen(headtest.c_str(), "rb");
    if (!fh) { fprintf(stderr, "cannot open %s\n", headtest.c_str()); return 1; }
    if (fread(hf.data(), 4, H, fh) != (size_t)H) { fprintf(stderr, "short headtest file\n"); return 1; }
    fclose(fh);
    std::vector<bf16> hb(H);
    for (int i = 0; i < H; i++) hb[i] = __float2bfloat16(hf[i]);
    CUDA_CHECK(cudaMemcpy(e.normed, hb.data(), (size_t)H * 2, cudaMemcpyHostToDevice));
    e.gemm(e.w("lm_head.weight"), e.normed, e.logits_bf, UNP, 1, H);
    k_cast<<<grid1((size_t)UNP), 256, 0, g_stream>>>(e.logits_bf, e.logits, (size_t)UNP);
    k_softcap_logits<<<grid1((size_t)UNP), 256, 0, g_stream>>>(e.logits, UNP);
    std::vector<float> lg(UNP);
    CUDA_CHECK(cudaMemcpy(lg.data(), e.logits, (size_t)UNP * 4, cudaMemcpyDeviceToHost));
    FILE* fl = fopen("build/logits_headtest.bin", "wb");
    fwrite(lg.data(), 4, UNP, fl);
    fclose(fl);
    printf("headtest logits written\n");
    return 0;
  }
  if (dump_only) {
    for (int L : {0, 20}) {
      std::vector<bf16> buf((size_t)2304 * 2304);
      CUDA_CHECK(cudaMemcpy(buf.data(), e.exp_w13[L], buf.size() * 2, cudaMemcpyDeviceToHost));
      char path[64];
      snprintf(path, sizeof(path), "build/w13_L%d_e0.bin", L);
      FILE* fw = fopen(path, "wb");
      fwrite(buf.data(), 2, buf.size(), fw);
      fclose(fw);
    }
    return 0;
  }

  int n = (int)prompt.size();
  if (warm_flag) e.forward(prompt.data(), std::min<int>(64, n), 0, false);  // warm cublasLt + lazy casts
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int> out;
  for (int off = 0; off < n; off += chunk_flag) {
    int c = std::min(chunk_flag, n - off);
    e.forward(prompt.data() + off, c, off, use_trace);
  }
  auto t1 = std::chrono::steady_clock::now();
  if (!dump_path.empty()) graph_flag = false;  // capture is only for the plain decode step
  cudaGraph_t ggraph = nullptr;
  cudaGraphExec_t gexec = nullptr;
  static int tok_buf = 0;
  double prefill_s = std::chrono::duration<double>(t1 - t0).count();
  for (int i = 0; i < maxnew; i++) {
    int nx = e.argmax_logits();
    if (logitsall) {
      std::vector<float> lg(UNP);
      CUDA_CHECK(cudaMemcpy(lg.data(), e.logits, (size_t)UNP * 4, cudaMemcpyDeviceToHost));
      char path[64];
      snprintf(path, sizeof(path), "build/logits_s%d.bin", i);
      FILE* fl = fopen(path, "wb");
      fwrite(lg.data(), 4, UNP, fl);
      fclose(fl);
    }
    if (i == logitsat) {
      std::vector<float> lg(UNP);
      CUDA_CHECK(cudaMemcpy(lg.data(), e.logits, (size_t)UNP * 4, cudaMemcpyDeviceToHost));
      char path[64];
      snprintf(path, sizeof(path), "build/logits_step%d.bin", i);
      FILE* fl = fopen(path, "wb");
      fwrite(lg.data(), 4, UNP, fl);
      fclose(fl);
      fprintf(stderr, "dumped logits at step %d\n", i);
    }
    out.push_back(nx);
    if (i + 1 < maxnew) {
      tok_buf = nx;
      if (!graph_flag) {
        e.forward(&tok_buf, 1, n, false);
      } else if (!gexec) {
        CUDA_CHECK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal));
        e.forward(&tok_buf, 1, n, false);
        CUDA_CHECK(cudaStreamEndCapture(g_stream, &ggraph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, ggraph, 0));
        CUDA_CHECK(cudaGraphLaunch(gexec, g_stream));
      } else {
        e.set_step_pos(n);
        CUDA_CHECK(cudaGraphLaunch(gexec, g_stream));
      }
      n++;
    }
  }
  auto t2 = std::chrono::steady_clock::now();
  double dec_s = std::chrono::duration<double>(t2 - t1).count();

  if (prof_flag && g_evs.size() > 2) {
    CUDA_CHECK(cudaDeviceSynchronize());
    std::map<std::string, std::pair<double, int>> agg;
    double span = 0;
    for (size_t i = 1; i < g_evs.size(); i++) {
      float ms = 0;
      if (cudaEventElapsedTime(&ms, g_evs[i - 1].e, g_evs[i].e) == cudaSuccess) span += ms;
      auto& a = agg[g_evs[i].tag];
      a.first += ms;
      a.second++;
    }
    fprintf(stderr, "EVT total stream span %.1f ms over %zu boundaries\n", span, g_evs.size());
    for (auto& kv : agg)
      fprintf(stderr, "EVT %-14s %8.1f ms  %5d calls  %6.3f ms/call\n", kv.first.c_str(),
              kv.second.first, kv.second.second,
              kv.second.second ? kv.second.first / kv.second.second : 0.0);
  }
  printf("prefill %.1f tok in %.3f s (%.1f tok/s)\n", (double)prompt.size(), prefill_s,
         prompt.size() / prefill_s);
  printf("decode %d tok in %.3f s (%.2f tok/s)\n", maxnew, dec_s, maxnew / dec_s);
  printf("continuation:");
  for (int v : out) printf(" %d", v);
  printf("\n");
  if (!expect.empty()) {
    int match = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); i++) if (out[i] == expect[i]) match++; else break;
    printf("match %d/%zu\n", match, std::min(out.size(), expect.size()));
  }
  if (use_trace) {
    FILE* f = fopen(dump_path.c_str(), "wb");
    fwrite(e.trace.data(), 4, e.trace.size(), f);
    fclose(f);
    fprintf(stderr, "trace rows %zu written to %s\n", e.trace.size() / H, dump_path.c_str());
  }
  return 0;
}
