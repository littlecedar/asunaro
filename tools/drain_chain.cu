// Drain-chain probe: what does a chain of dependent, tiny kernels cost per link?
//
// Each link is one kernel that reads and writes a 16 KiB fp32 buffer in place:
// 4096 floats in + 4096 floats out. The next link reads what the previous wrote, so the
// GPU cannot overlap them. Two timing modes:
//   gpu   - enqueue the whole chain, synchronise once (device-side serialisation only)
//   host  - synchronise after every link (the engine's per-layer-call boundary)
// A constant marginal cost in N is per-kernel completion; a sub-linear one is slack.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_121a -o build/drain_chain tools/drain_chain.cu

#include <cstdio>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e)); \
  return 1; } } while (0)

__global__ void step(float* y, float s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 4096) y[i] = fmaf(y[i], s, 1.0f);
}

// Same total work as `iters` links, but one launch: the fusion ceiling.
__global__ void fused(float* y, float s, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 4096) return;
  float v = y[i];
  for (int k = 0; k < iters; ++k) v = fmaf(v, s, 1.0f);
  y[i] = v;
}

static float time_chain(int n, bool host_sync, int reps) {
  float* y;
  cudaMalloc(&y, 4096 * sizeof(float));
  cudaMemset(y, 0, 4096 * sizeof(float));
  const float s = 1.0000001f;
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);

  for (int r = 0; r < 10; ++r) {  // warm-up
    for (int k = 0; k < n; ++k) {
      step<<<4, 1024>>>(y, s);
      if (host_sync) cudaStreamSynchronize(0);
    }
  }
  cudaStreamSynchronize(0);

  std::vector<float> ms;
  for (int r = 0; r < reps; ++r) {
    cudaEventRecord(a);
    for (int k = 0; k < n; ++k) {
      step<<<4, 1024>>>(y, s);
      if (host_sync) cudaStreamSynchronize(0);
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float t;
    cudaEventElapsedTime(&t, a, b);
    ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  cudaFree(y); cudaEventDestroy(a); cudaEventDestroy(b);
  return ms[ms.size() / 2];
}

static float time_fused(int iters, int reps) {
  float* y;
  cudaMalloc(&y, 4096 * sizeof(float));
  cudaMemset(y, 0, 4096 * sizeof(float));
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  for (int r = 0; r < 10; ++r) fused<<<4, 1024>>>(y, 1.0000001f, iters);
  cudaStreamSynchronize(0);
  std::vector<float> ms;
  for (int r = 0; r < reps; ++r) {
    cudaEventRecord(a);
    fused<<<4, 1024>>>(y, 1.0000001f, iters);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float t;
    cudaEventElapsedTime(&t, a, b);
    ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  cudaFree(y); cudaEventDestroy(a); cudaEventDestroy(b);
  return ms[ms.size() / 2];
}

int main() {
  int dev = 0; cudaDeviceProp p;
  cudaGetDevice(&dev); cudaGetDeviceProperties(&p, dev);
  printf("device,%s\n", p.name);
  printf("link_bytes,16384\nmode,N,median_us,per_kernel_us\n");
  const int ns[] = {16, 32, 48, 96};
  const int reps = 200;
  for (int mode = 0; mode < 2; ++mode) {
    const char* name = mode ? "host" : "gpu";
    for (int n : ns) {
      float t = time_chain(n, mode != 0, reps);
      printf("%s,%d,%.2f,%.3f\n", name, n, t * 1000.0f, t * 1000.0f / n);
    }
    float t1 = time_chain(1, mode != 0, reps);
    printf("%s,%d,%.2f,%.3f\n", name, 1, t1 * 1000.0f, t1 * 1000.0f);
  }
  for (int n : ns) {
    float t = time_fused(n, reps);
    printf("fused,%d,%.2f,%.3f\n", n, t * 1000.0f, t * 1000.0f / n);
  }
  return 0;
}
