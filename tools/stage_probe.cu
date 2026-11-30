// Kernel-only timing: includes the engine source (main renamed) so the kernels under test are
// the shipped ones, then times each launch alone with events and a warming call.
// Answers one question: is a stage's cost in its kernel, or in the host gap around it?
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublasLt.h>

#define main asunaro_main
#include "../src/engine.cu"
#undef main

#define CK(x) do { cublasStatus_t s_=(x); if (s_!=CUBLAS_STATUS_SUCCESS) { printf("cublas fail %d\n",(int)s_); return 1; } } while(0)

static float timeit(void (*launch)(void*), void* arg, int reps) {
  launch(arg);                       // warm
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("launch failed: %s\n", cudaGetErrorString(e)); fflush(stdout); return -1.f; }
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a, 0);
  for (int i = 0; i < reps; i++) launch(arg);
  cudaEventRecord(b, 0);
  cudaEventSynchronize(b);
  float ms = 0; cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a); cudaEventDestroy(b);
  return ms / reps;
}

struct AttnArgs { const bf16 *q, *kc, *vc, *bias, *sink; bf16* out; int S; const int* qs; int window; int mma; };
static void launch_attn(void* p) {
  AttnArgs* a = (AttnArgs*)p;
  if (a->mma)
    k_attn_mma<<<dim3((a->S + 63) / 64, NH), 128, 0, 0>>>(a->q, a->kc, a->vc, a->bias, a->sink, a->out, a->S, a->qs, a->window);
  else
    k_attn_tiled<<<dim3((a->S + 63) / 64, NH), 256, 0, 0>>>(a->q, a->kc, a->vc, a->bias, a->sink, a->out, a->S, a->qs, a->window);
}

// ---- one cuBLASLt GEMM with the engine's layout: y[out,rows] = W^T[out,K] x[K,rows]
struct GA { bf16 *W, *x, *y; int out, rows, K; };
static float time_gemm(GA& g, int reps) {
  cublasLtHandle_t lt; CK(cublasLtCreate(&lt));
  cublasLtMatmulDesc_t op;
  CK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t T = CUBLAS_OP_T;
  CK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
  cublasLtMatrixLayout_t Ad, Bd, Cd;
  CK(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16BF, g.K, g.out, g.K));
  CK(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16BF, g.K, g.rows, g.K));
  CK(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16BF, g.out, g.rows, g.out));
  cublasLtMatmulPreference_t pref; CK(cublasLtMatmulPreferenceCreate(&pref));
  size_t lim = (size_t)64 << 20;
  CK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lim, sizeof(lim)));
  cublasLtMatmulHeuristicResult_t h; int nh = 0;
  CK(cublasLtMatmulAlgoGetHeuristic(lt, op, Ad, Bd, Cd, Cd, pref, 1, &h, &nh));
  void* ws = nullptr;
  if (h.workspaceSize) cudaMalloc(&ws, h.workspaceSize);
  float alpha = 1.f, beta = 0.f;
  auto run = [&] { cublasLtMatmul(lt, op, &alpha, g.W, Ad, g.x, Bd, &beta, g.y, Cd, g.y, Cd, &h.algo, ws, h.workspaceSize, 0); };
  run(); cudaDeviceSynchronize();
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a, 0);
  for (int i = 0; i < reps; i++) run();
  cudaEventRecord(b, 0); cudaEventSynchronize(b);
  float ms = 0; cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a); cudaEventDestroy(b);
  cudaFree(ws); cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
  cublasLtMatmulDescDestroy(op); cublasLtMatmulPreferenceDestroy(pref); cublasLtDestroy(lt);
  return ms / reps;
}

int main() {
  int sizes[2] = {64, 512};
  if (getenv("PROBE_S")) { sizes[0] = atoi(getenv("PROBE_S")); sizes[1] = sizes[0]; }
  printf("%-34s %10s %10s\n", "kernel (median-ish, events only)", "S=64", "S=512");
  for (int si = 0; si < 2; si++) {
    int S = sizes[si];
    bf16 *q, *kc, *vc, *bias, *sink, *out;
    int* qs;
    int SP = S + 128;   // pad: the kernels may read a partial tile past S
    cudaMalloc(&q, (size_t)SP * NH * DH * 2);
    cudaMalloc(&kc, (size_t)SP * NKV * DH * 2);
    cudaMalloc(&vc, (size_t)SP * NKV * DH * 2);
    cudaMalloc(&bias, (size_t)SP * NH * RELX * 2);
    cudaMalloc(&sink, (size_t)SP * NH * 2);
    cudaMalloc(&out, (size_t)SP * NH * DH * 2);
    cudaMalloc(&qs, 4);
    cudaMemset(q, 0x10, (size_t)SP * NH * DH * 2);
    cudaMemset(kc, 0x10, (size_t)SP * NKV * DH * 2);
    cudaMemset(vc, 0x10, (size_t)SP * NKV * DH * 2);
    cudaMemset(bias, 0, (size_t)SP * NH * RELX * 2);
    cudaMemset(sink, 0, (size_t)SP * NH * 2);
    cudaMemset(qs, 0, 4);
    printf("buf ok S=%d\n", S); fflush(stdout);
    AttnArgs a{q, kc, vc, bias, sink, out, S, qs, 0, 1};
    AttnArgs at = a; at.mma = 0;
    printf("start mma\n"); fflush(stdout);
    float tm = timeit(launch_attn, &a, 20);
    printf("mma done\n"); fflush(stdout);
    float ts = timeit(launch_attn, &at, 20);
    double fl = 2.0 * 2.0 * (double)S * S * DH * NH;  // QK + PV
    printf("attn mma           S=%-4d %10.4f ms  %6.1f TFLOPS\n", S, tm, fl / tm / 1e9);
    printf("attn scalar        S=%-4d %10.4f ms  %6.1f TFLOPS\n", S, ts, fl / ts / 1e9);

    // --- elementwise / small kernels in one layer call, S=512 shape
    {
      size_t N = (size_t)S * H;
      bf16 *a, *b, *c; float *fa;
      cudaMalloc(&a, N * 2); cudaMalloc(&b, N * 2); cudaMalloc(&c, N * 2); cudaMalloc(&fa, N * 4);
      cudaMemset(a, 0x10, N * 2); cudaMemset(b, 0x10, N * 2);
      bf16* wb; cudaMalloc((void**)&wb, 3 * H * 2); cudaMemset(wb, 0x10, 3 * H * 2);
      int* qd; cudaMalloc((void**)&qd, 4); cudaMemset(qd, 0, 4);
      cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
      auto bench = [&](const char* name, auto fn) {
        fn(); cudaDeviceSynchronize();
        cudaEventRecord(e0, 0);
        for (int r = 0; r < 30; r++) fn();
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 30.f;
        printf("  %-22s %8.4f ms  %6.1f GB/s\n", name, ms, (double)N * 4 / ms / 1e6);
      };
      bench("k_rmsnorm", [&] { k_rmsnorm<<<S, 256, 256 * 4, 0>>>(fa, wb, b, H); });
      bench("k_cast f32->bf16", [&] { k_cast<<<grid1(N), 256, 0, 0>>>(fa, b, N); });
      bench("k_gate_mul", [&] { k_gate_mul<<<grid1(N), 256, 0, 0>>>(a, b, N); });
      bench("k_final_add", [&] { k_final_add<<<grid1(N), 256, 0, 0>>>(b, fa, a, S); });
      bench("k_sconv", [&] { k_sconv<<<grid1(H), 256, 0, 0>>>(b, wb, (float*)fa, a, S, H); });
      cudaFree(a); cudaFree(b); cudaFree(c); cudaFree(fa);
    }

    // q projection: out = NH*DH (3072) if engine uses 4096? engine passes NH*DH, K=H=2304
    bf16 *Wq, *xq, *yq;
    cudaMalloc(&Wq, (size_t)(NH * DH) * H * 2);
    cudaMalloc(&xq, (size_t)H * S * 2);
    cudaMalloc(&yq, (size_t)(NH * DH) * S * 2);
    cudaMemset(Wq, 0x10, (size_t)(NH * DH) * H * 2);
    cudaMemset(xq, 0x10, (size_t)H * S * 2);
    GA g{Wq, xq, yq, NH * DH, S, H};
    float tq = time_gemm(g, 20);
    double fq = 2.0 * (double)(NH * DH) * S * H;
    printf("qgemm              S=%-4d %10.4f ms  %6.1f TFLOPS\n", S, tq, fq / tq / 1e9);

    // moe_ep: the host loop's chain for 128 experts at this bucket size
    int cnt = S * TOPK / NEXP;
    if (cnt < 1) cnt = 1;
    bf16 *W1, *W2, *xm, *gug, *act, *yg;
    float* mo;
    cudaMalloc(&W1, (size_t)NEXP * 2 * INTER * H * 2);
    cudaMalloc(&W2, (size_t)NEXP * H * INTER * 2);
    cudaMalloc(&xm, (size_t)cnt * H * 2);
    cudaMalloc(&gug, (size_t)cnt * 2 * INTER * 2);
    cudaMalloc(&act, (size_t)cnt * INTER * 2);
    cudaMalloc(&yg, (size_t)cnt * H * 2);
    cudaMalloc(&mo, (size_t)S * H * 4);
    cudaMemset(W1, 0x10, (size_t)NEXP * 2 * INTER * H * 2);
    cudaMemset(W2, 0x10, (size_t)NEXP * H * INTER * 2);
    cudaMemset(xm, 0x10, (size_t)cnt * H * 2);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    GA up{nullptr, xm, gug, 2 * INTER, cnt, H};
    GA dn{nullptr, act, yg, H, cnt, INTER};
    cudaEventRecord(e0, 0);
    for (int e = 0; e < NEXP; e++) {
      up.W = W1 + (size_t)e * 2 * INTER * H;
      dn.W = W2 + (size_t)e * H * INTER;
      k_swiglu<<<grid1((size_t)cnt * INTER), 256, 0, 0>>>(gug, act, cnt);
      // gemms timed by re-using time_gemm would rebuild handles; approximate with one call each
      up.y = gug; (void)up; (void)dn;
    }
    cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
    float tmoe = 0; cudaEventElapsedTime(&tmoe, e0, e1);
    printf("moe_ep swiglu-only S=%-4d %10.4f ms   (gemm part below)\n", S, tmoe);
    // the GEMM pair alone, once per expert, measured as a batch of 128 pairs
    {
      cublasLtHandle_t lt; CK(cublasLtCreate(&lt));
      cublasLtMatmulDesc_t op; CK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      cublasOperation_t T = CUBLAS_OP_T;
      CK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
      cublasLtMatrixLayout_t A1, B1, C1;
      CK(cublasLtMatrixLayoutCreate(&A1, CUDA_R_16BF, H, 2 * INTER, H));
      CK(cublasLtMatrixLayoutCreate(&B1, CUDA_R_16BF, H, cnt, H));
      CK(cublasLtMatrixLayoutCreate(&C1, CUDA_R_16BF, 2 * INTER, cnt, 2 * INTER));
      cublasLtMatmulPreference_t pr; CK(cublasLtMatmulPreferenceCreate(&pr));
      size_t lim = (size_t)64 << 20;
      CK(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lim, sizeof(lim)));
      cublasLtMatmulHeuristicResult_t hh; int n2 = 0;
      CK(cublasLtMatmulAlgoGetHeuristic(lt, op, A1, B1, C1, C1, pr, 1, &hh, &n2));
      void* ws = nullptr;
      float al = 1.f, be = 0.f;
      cudaEventRecord(e0, 0);
      for (int e = 0; e < NEXP; e++)
        cublasLtMatmul(lt, op, &al, W1 + (size_t)e * 2 * INTER * H, A1, xm, B1, &be, gug, C1, gug, C1,
                       &hh.algo, ws, 0, 0);
      cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
      float tg = 0; cudaEventElapsedTime(&tg, e0, e1);
      double f = 2.0 * 128.0 * (double)(2 * INTER) * cnt * H;
      printf("moe_ep up-GEMMs    S=%-4d %10.4f ms  %6.1f TFLOPS  (128 experts)\n", S, tg, f / tg / 1e9);
      cudaEventDestroy(e0); cudaEventDestroy(e1);
      cublasLtMatrixLayoutDestroy(A1); cublasLtMatrixLayoutDestroy(B1); cublasLtMatrixLayoutDestroy(C1);
      cublasLtMatmulDescDestroy(op); cublasLtMatmulPreferenceDestroy(pr); cublasLtDestroy(lt);
    }
    cudaFree(q); cudaFree(kc); cudaFree(vc); cudaFree(bias); cudaFree(sink); cudaFree(out);
  }
  return 0;
}
