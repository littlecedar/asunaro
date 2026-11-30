// Unit test the norm path: k_rmsnorm and k_cast each against a CPU reference, then the fused
// variant against the composition. Prints the first differing index and both values.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define main asunaro_main
#include "../src/engine.cu"
#undef main

static int cmp(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
  int bad = 0, first = -1;
  double worst = 0;
  for (size_t i = 0; i < a.size(); i++) {
    double d = fabs((double)a[i] - (double)b[i]);
    if (d > worst) worst = d;
    if (d != 0.0) { bad++; if (first < 0) first = (int)i; }
  }
  printf("%-28s differing %7d/%-8zu worst %.6g", what, bad, a.size(), worst);
  if (first >= 0) printf("  first @ %d: got %.8g want %.8g", first, a[first], b[first]);
  printf("\n");
  return bad;
}

int main() {
  const int S = 37;            // deliberately not a multiple of the block size
  const size_t N = (size_t)S * H;
  std::vector<float> x(N), wf(H);
  srand(7);
  for (size_t i = 0; i < N; i++) x[i] = ((rand() % 2001) - 1000) / 337.f;
  for (int i = 0; i < H; i++) wf[i] = 0.5f + (i % 9) * 0.05f;

  float *dX, *dYf, *dYf2;
  bf16 *dW, *dY, *dY2;
  cudaMalloc(&dX, N * 4);
  cudaMalloc(&dW, H * 2);
  cudaMalloc(&dY, N * 2);
  cudaMalloc(&dY2, N * 2);
  cudaMalloc(&dYf, N * 4);
  cudaMalloc(&dYf2, N * 4);
  std::vector<bf16> hw(H);
  for (int i = 0; i < H; i++) hw[i] = __float2bfloat16(wf[i]);
  cudaMemcpy(dX, x.data(), N * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dW, hw.data(), H * 2, cudaMemcpyHostToDevice);

  // CPU reference: rstd per row, then bf16 round-trip
  std::vector<float> ref_normed(N), ref_f32(N);
  for (int r = 0; r < S; r++) {
    double ss = 0;
    for (int i = 0; i < H; i++) ss += (double)x[(size_t)r * H + i] * x[(size_t)r * H + i];
    float rstd = rsqrtf((float)(ss / H) + EPS);
    for (int i = 0; i < H; i++) {
      float v = x[(size_t)r * H + i] * rstd * __bfloat162float(hw[i]);
      float b = __bfloat162float(__float2bfloat16(v));
      ref_normed[(size_t)r * H + i] = b;
      ref_f32[(size_t)r * H + i] = b;      // k_cast(bf16 -> float)
    }
  }

  // 1. k_rmsnorm alone
  k_rmsnorm<<<S, 256, 256 * 4>>>(dX, dW, dY, H);
  cudaError_t e = cudaDeviceSynchronize();
  if (e) { printf("k_rmsnorm failed: %s\n", cudaGetErrorString(e)); return 1; }
  std::vector<bf16> got(N);
  cudaMemcpy(got.data(), dY, N * 2, cudaMemcpyDeviceToHost);
  std::vector<float> g(N);
  for (size_t i = 0; i < N; i++) g[i] = __bfloat162float(got[i]);
  int bad1 = cmp("k_rmsnorm vs CPU", g, ref_normed);

  // 2. k_cast alone (bf16 -> float), fed the kernel's own output
  k_cast<<<grid1(N), 256>>>(dY, dYf, N);
  e = cudaDeviceSynchronize();
  if (e) { printf("k_cast failed: %s\n", cudaGetErrorString(e)); return 1; }
  std::vector<float> gf(N);
  cudaMemcpy(gf.data(), dYf, N * 4, cudaMemcpyDeviceToHost);
  int bad2 = cmp("k_cast vs CPU", gf, ref_normed);

  // 3. fused variant against the same CPU reference
  k_norm_cast<<<S, 256, 256 * 4>>>(dX, dW, dY2, dYf2, H);
  e = cudaDeviceSynchronize();
  if (e) { printf("k_norm_cast failed: %s\n", cudaGetErrorString(e)); return 1; }
  std::vector<bf16> got2(N);
  std::vector<float> gf2(N);
  cudaMemcpy(got2.data(), dY2, N * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(gf2.data(), dYf2, N * 4, cudaMemcpyDeviceToHost);
  std::vector<float> g2(N);
  for (size_t i = 0; i < N; i++) g2[i] = __bfloat162float(got2[i]);
  int bad3 = cmp("k_norm_cast bf16 vs CPU", g2, ref_normed);
  int bad4 = cmp("k_norm_cast f32 vs CPU", gf2, ref_normed);

  printf("\n%s\n", (bad1 || bad2 || bad3 || bad4) ? "A KERNEL IS WRONG" : "ALL THREE MATCH CPU");
  return (bad1 || bad2 || bad3 || bad4) ? 1 : 0;
}
