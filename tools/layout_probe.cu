// layout probe: identical q_proj GEMM, OP_T (row-major [out,K], lda=K) vs OP_N ([K,out], lda=out)
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#define CK(x) do { cublasStatus_t s_=(x); if (s_!=CUBLAS_STATUS_SUCCESS) { printf("cublas fail line %d code %d\n", __LINE__, (int)s_); return 1; } } while(0)

static float bench(int variant, int out, int rows, int K, int* algoId, size_t* wsOut) {
  const int N = 24;  // 24 layer-calls per pass -> ~453 MB streaming
  __nv_bfloat16 *W, *x, *y;
  cudaMalloc(&W, (size_t)N * out * K * 2);
  cudaMalloc(&x, (size_t)K * rows * 2);
  cudaMalloc(&y, (size_t)out * rows * 2);
  cudaMemset(W, 0x10, (size_t)N * out * K * 2);
  cudaMemset(x, 0x10, (size_t)K * rows * 2);

  cublasLtHandle_t lt; CK(cublasLtCreate(&lt));
  cublasLtMatmulDesc_t op;
  CK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t tA = (variant == 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
  int ldW = (variant == 0) ? K : out;   // 0 = [out,K] row-major (transposed view), 1 = [K,out] row-major (natural)
  CK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)));
  cublasLtMatrixLayout_t Ad, Bd, Cd;
  CK(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16BF, (variant == 0) ? K : out, (variant == 0) ? out : K, ldW));
  CK(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16BF, K, rows, K));
  CK(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16BF, out, rows, out));

  cublasLtMatmulPreference_t pref;
  CK(cublasLtMatmulPreferenceCreate(&pref));
  size_t wsSize = 8u << 20;
  void* ws; cudaMalloc(&ws, wsSize);
  CK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
  cublasLtMatmulHeuristicResult_t h[8]; int nh = 0;
  CK(cublasLtMatmulAlgoGetHeuristic(lt, op, Ad, Bd, Cd, Cd, pref, 8, h, &nh));
  if (!nh) { printf("no heuristics\n"); return -1; }

  float alpha = 1.f, beta = 0.f;
  int best = 0; float bt = 1e9f;
  for (int i = 0; i < nh; ++i) {
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int w = 0; w < 3; ++w) {
      cublasStatus_t st = cublasLtMatmul(lt, op, &alpha, W, Ad, x, Bd, &beta, y, Cd, y, Cd, &h[i].algo, ws, wsSize, 0);
      if (st != CUBLAS_STATUS_SUCCESS) { printf("  algo %d fails: %d (ws req %.1f MB)\n", i, (int)st, h[i].workspaceSize/1e6); goto next_algo; }
    }
    cudaEventRecord(e0, 0);
    for (int r = 0; r < N; ++r)
      CK(cublasLtMatmul(lt, op, &alpha, W + (size_t)r * out * K, Ad, x, Bd, &beta, y, Cd, y, Cd, &h[i].algo, ws, wsSize, 0));
    cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= (float)N;
    if (ms < bt) { bt = ms; best = i; }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  next_algo: ;
  }
  int id = -1; size_t wsv = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&h[best].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), nullptr);
  *algoId = id; *wsOut = h[best].workspaceSize;
  cudaFree(W); cudaFree(x); cudaFree(y); cudaFree(ws);
  cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
  cublasLtMatmulDescDestroy(op); cublasLtMatmulPreferenceDestroy(pref); cublasLtDestroy(lt);
  return bt;
}

int main() {
  const int out = 4096, K = 2304, rows = 512;
  double flops = 2.0 * out * K * rows;
  int id0, id1; size_t w0, w1;
  // variant 0 in this probe = same as the engine (row-major [out,K], transposed view)
  float t0 = bench(0, out, rows, K, &id0, &w0);
  float t1 = bench(1, out, rows, K, &id1, &w1);
  printf("engine layout (lda=K, OP_T): %.4f ms  %.1f TFLOPS  algo=%d ws=%.1fMB\n", t0, flops / t0 / 1e9, id0, w0 / 1e6);
  printf("natural  layout (lda=out,OP_T on [K,out]): %.4f ms  %.1f TFLOPS  algo=%d ws=%.1fMB\n", t1, flops / t1 / 1e9, id1, w1 / 1e6);
  printf("ratio natural/engine = %.2fx\n", t0 / t1);
  return 0;
}
