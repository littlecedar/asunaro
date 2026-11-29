
#include <cstdio>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
using bf16 = __nv_bfloat16;
int main() {
  cublasHandle_t h; cublasCreate(&h);
  cublasLtHandle_t lt; cublasLtCreate(&lt);
  int out = 1024, rows = 45, K = 2304;
  bf16 *A, *B, *C;
  cudaMalloc(&A, (size_t)out * K * 2);
  cudaMalloc(&B, (size_t)K * rows * 2);
  cudaMalloc(&C, (size_t)out * rows * 2);
  cudaMemset(A, 0, (size_t)out * K * 2); cudaMemset(B, 0, (size_t)K * rows * 2); cudaMemset(C, 0, (size_t)out * rows * 2);
  float one = 1.f, zero = 0.f;
  cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, K, &one, A, CUDA_R_16BF, K,
                                   B, CUDA_R_16BF, K, &zero, C, CUDA_R_16BF, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  printf("gemmEx bf16 status=%d\n", (int)st);
  cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t Ad, Bd, Cd;
  cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t T = CUBLAS_OP_T;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T));
  cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16BF, K, out, K);
  cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16BF, K, rows, K);
  cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16BF, out, rows, out);
  cublasStatus_t st2 = cublasLtMatmul(lt, op, &one, A, Ad, B, Bd, &zero, C, Cd, C, Cd, nullptr, nullptr, 0, nullptr);
  printf("Lt bf16 status=%d\n", (int)st2);
  // f32 control
  float *Af, *Bf, *Cf;
  cudaMalloc(&Af, (size_t)out * K * 4); cudaMalloc(&Bf, (size_t)K * rows * 4); cudaMalloc(&Cf, (size_t)out * rows * 4);
  cudaMemset(Af, 0, (size_t)out * K * 4); cudaMemset(Bf, 0, (size_t)K * rows * 4); cudaMemset(Cf, 0, (size_t)out * rows * 4);
  cublasStatus_t st3 = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, K, &one, Af, K, Bf, K, &zero, Cf, out);
  printf("sgemm status=%d\n", (int)st3);
  return 0;
}
