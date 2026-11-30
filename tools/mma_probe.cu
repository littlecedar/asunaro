// Fragment-layer probe: one m16n8k16 bf16 tensor-core tile against a CPU reference.
// Proves the A/B/C register mapping (PTX ISA layout) before any attention code depends on it.
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define M 16
#define N 8
#define K 16

__global__ void mma_one_tile(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C) {
  int lane = threadIdx.x & 31;
  int g = lane >> 2, tig = lane & 3;
  // A: 8 bf16 per lane in 4 registers
  __nv_bfloat16 a[8] = {
      A[g * K + 2 * tig], A[g * K + 2 * tig + 1],
      A[(g + 8) * K + 2 * tig], A[(g + 8) * K + 2 * tig + 1],
      A[g * K + 2 * tig + 8], A[g * K + 2 * tig + 9],
      A[(g + 8) * K + 2 * tig + 8], A[(g + 8) * K + 2 * tig + 9]};
  // B: 16x8 stored row-major as B[k][n]; the .col variant wants B[k][n]
  __nv_bfloat16 b[4] = {
      B[(2 * tig) * N + g], B[(2 * tig + 1) * N + g],
      B[(2 * tig + 8) * N + g], B[(2 * tig + 9) * N + g]};
  unsigned ra[4], rb[2];
  for (int i = 0; i < 4; i++) {
    unsigned lo = *reinterpret_cast<unsigned short*>(&a[2 * i]);
    unsigned hi = *reinterpret_cast<unsigned short*>(&a[2 * i + 1]);
    ra[i] = lo | (hi << 16);
  }
  for (int i = 0; i < 2; i++) {
    unsigned lo = *reinterpret_cast<unsigned short*>(&b[2 * i]);
    unsigned hi = *reinterpret_cast<unsigned short*>(&b[2 * i + 1]);
    rb[i] = lo | (hi << 16);
  }
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]), "r"(rb[0]), "r"(rb[1]));
  C[g * N + 2 * tig] = d0;
  C[g * N + 2 * tig + 1] = d1;
  C[(g + 8) * N + 2 * tig] = d2;
  C[(g + 8) * N + 2 * tig + 1] = d3;
}

int main() {
  __nv_bfloat16 *hA = new __nv_bfloat16[M * K], *hB = new __nv_bfloat16[K * N];
  float* hC = new float[M * N];
  for (int i = 0; i < M * K; i++) hA[i] = __float2bfloat16((float)((i * 7) % 13) * 0.25f - 1.0f);
  for (int i = 0; i < K * N; i++) hB[i] = __float2bfloat16((float)((i * 5) % 11) * 0.5f - 1.5f);

  __nv_bfloat16 *dA, *dB; float* dC;
  cudaMalloc(&dA, sizeof(__nv_bfloat16) * M * K);
  cudaMalloc(&dB, sizeof(__nv_bfloat16) * K * N);
  cudaMalloc(&dC, sizeof(float) * M * N);
  cudaMemcpy(dA, hA, sizeof(__nv_bfloat16) * M * K, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB, sizeof(__nv_bfloat16) * K * N, cudaMemcpyHostToDevice);
  cudaMemset(dC, 0, sizeof(float) * M * N);
  mma_one_tile<<<1, 32>>>(dA, dB, dC);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("kernel failed: %s\n", cudaGetErrorString(e)); return 1; }
  cudaMemcpy(hC, dC, sizeof(float) * M * N, cudaMemcpyDeviceToHost);

  double worst = 0;
  int bad = 0;
  for (int m = 0; m < M; m++) {
    for (int n = 0; n < N; n++) {
      double ref = 0;
      for (int k = 0; k < K; k++)
        ref += (double)__bfloat162float(hA[m * K + k]) * (double)__bfloat162float(hB[k * N + n]);
      double d = hC[m * N + n] - ref;
      if (d < 0) d = -d;
      if (d > 1e-2) { bad++; if (bad <= 5) printf("mismatch C[%d][%d]: gpu %.4f ref %.4f\n", m, n, hC[m * N + n], ref); }
      if (d > worst) worst = d;
    }
  }
  printf("worst abs error %.5f over %d elements, %d mismatches\n", worst, M * N, bad);
  printf(bad ? "FRAGMENT LAYOUT WRONG\n" : "FRAGMENT LAYOUT OK\n");
  return bad ? 1 : 0;
}
