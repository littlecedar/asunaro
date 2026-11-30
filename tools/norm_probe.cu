// Localise the norm+cast defect: same synthetic input through both paths, compare exactly.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#define main asunaro_main
#include "../src/engine.cu"
#undef main

int main() {
  int S = 512;
  size_t N = (size_t)S * H;
  float *x, *w, *rf, *nf;
  bf16 *nb, *nb2;
  cudaMalloc(&x, N * 4); cudaMalloc(&w, H * 4);
  cudaMalloc(&rf, N * 4); cudaMalloc(&nf, N * 4);
  cudaMalloc(&nb, N * 2); cudaMalloc(&nb2, N * 2);
  srand(1234);
  float* hx = (float*)malloc(N * 4);
  for (size_t i = 0; i < N; i++) hx[i] = ((rand() % 2000) - 1000) / 500.f;
  float hw[H]; for (int i = 0; i < H; i++) hw[i] = 0.5f + (i % 7) * 0.1f;
  cudaMemcpy(x, hx, N * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw, H * 4, cudaMemcpyHostToDevice);
  // path A: k_rmsnorm then k_cast
  k_rmsnorm<<<S, 256, 256 * 4>>>(x, (const bf16*)w, nb, H);
  k_cast<<<grid1(N), 256>>>(nb, rf, N);
  // path B: fused
  k_norm_cast<<<S, 256, 256 * 4>>>(x, (const bf16*)w, nb2, nf, H);
  cudaError_t e = cudaDeviceSynchronize();
  if (e) { printf("kernel error %s\n", cudaGetErrorString(e)); return 1; }
  bf16* hb = (bf16*)malloc(N * 2); bf16* hb2 = (bf16*)malloc(N * 2);
  float* hf = (float*)malloc(N * 4); float* hf2 = (float*)malloc(N * 4);
  cudaMemcpy(hb, nb, N * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(hb2, nb2, N * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(hf, rf, N * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(hf2, nf, N * 4, cudaMemcpyDeviceToHost);
  int bad = 0, first = -1; double worst = 0;
  for (size_t i = 0; i < N; i++) {
    double a = __bfloat162float(hb[i]), b = __bfloat162float(hb2[i]);
    double da = __bfloat162float(hf[i]), db = __bfloat162float(hf2[i]);
    double d = fabs(a - b) > fabs(da - db) ? fabs(a - b) : fabs(da - db);
    if (d > worst) worst = d;
    if (d != 0) { bad++; if (first < 0) first = (int)i; }
  }
  printf("worst abs diff %.6g, differing elements %d/%zu\n", worst, bad, N);
  if (first >= 0)
    printf("first differing index %d (row %d col %d): A=(%.8g,%.8g) B=(%.8g,%.8g)\n",
           first, first / H, first % H, __bfloat162float(hb[first]), __bfloat162float(hf[first]),
           __bfloat162float(hb2[first]), __bfloat162float(hf2[first]));
  printf(bad ? "PATHS DIFFER\n" : "PATHS IDENTICAL\n");
  return bad ? 1 : 0;
}
