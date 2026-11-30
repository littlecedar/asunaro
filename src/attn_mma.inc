// Register-resident tensor-core attention: 16 queries per warp, m16n8k16 fragments for Q.Kt and
// P.V, 16x16 scored tiles held in registers (never written to memory), fp32 accumulation.
// Kept out of the default path: measured neutral against k_attn_tiled, see docs/design.md.
__global__ void k_attn_mma(const bf16* q, const bf16* kc, const bf16* vc, const bf16* bias, const bf16* sink,
                           bf16* out, int S, const int* qs, int window) {
  const int TK = 64;
  __shared__ bf16 sk[TK * DH], sv[TK * DH];
  int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int g = lane >> 2, tig = lane & 3;
  int hkv = h / (NH / NKV);
  int base = qs[0];
  int q0 = blockIdx.x * 64 + warp * 16;
  int iq0 = base + q0;

  unsigned qf[8][4];
  for (int kt = 0; kt < 8; kt++) {
    bf16 v[8];
    for (int i = 0; i < 8; i++) {
      int row = g + (i & 1) * 8;
      int kcol = kt * 16 + 2 * tig + (i >> 1) * 8 + ((i >> 1) & 1);
      v[i] = bf16(0.f);
      if (q0 + row < S) v[i] = q[(size_t)(q0 + row) * NH * DH + h * DH + kcol];
    }
    for (int i = 0; i < 4; i++) {
      unsigned lo = *reinterpret_cast<unsigned short*>(&v[2 * i]);
      unsigned hi = *reinterpret_cast<unsigned short*>(&v[2 * i + 1]);
      qf[kt][i] = lo | (hi << 16);
    }
  }

  float O[16][4];
  for (int d = 0; d < 16; d++) for (int i = 0; i < 4; i++) O[d][i] = 0.f;
  float mg = -INFINITY, lg = 0.f, mg8 = -INFINITY, lg8 = 0.f;

  for (int j0 = 0; j0 < S; j0 += TK) {
    int nt = min(TK, S - j0);
    for (int i = threadIdx.x; i < nt * DH; i += blockDim.x) {
      int j = i / DH, d = i % DH;
      sk[i] = kc[((size_t)(j0 + j) * NKV + hkv) * DH + d];
      sv[i] = vc[((size_t)(j0 + j) * NKV + hkv) * DH + d];
    }
    __syncthreads();
    for (int c0 = 0; c0 < nt; c0 += 16) {
      float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};
      for (int kt = 0; kt < 8; kt++) {
        unsigned b0[2], b1[2];
        for (int n = 0; n < 2; n++) {
          bf16 bv[4];
          for (int i = 0; i < 4; i++) {
            int krow = kt * 16 + 2 * tig + (i & 1) + (i >> 1) * 8;
            int key = c0 + n * 8 + g;
            bv[i] = key < nt ? sk[(size_t)key * DH + krow] : bf16(0.f);
          }
          unsigned lo = *reinterpret_cast<unsigned short*>(&bv[0]);
          unsigned hi = *reinterpret_cast<unsigned short*>(&bv[1]);
          unsigned lo2 = *reinterpret_cast<unsigned short*>(&bv[2]);
          unsigned hi2 = *reinterpret_cast<unsigned short*>(&bv[3]);
          if (n == 0) { b0[0] = lo | (hi << 16); b0[1] = lo2 | (hi2 << 16); }
          else { b1[0] = lo | (hi << 16); b1[1] = lo2 | (hi2 << 16); }
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3])
            : "r"(qf[kt][0]), "r"(qf[kt][1]), "r"(qf[kt][2]), "r"(qf[kt][3]),
              "r"(b0[0]), "r"(b0[1]));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3])
            : "r"(qf[kt][0]), "r"(qf[kt][1]), "r"(qf[kt][2]), "r"(qf[kt][3]),
              "r"(b1[0]), "r"(b1[1]));
      }
      float sg[4], s8[4];
      int col[4] = {c0 + 2 * tig, c0 + 2 * tig + 1, c0 + 8 + 2 * tig, c0 + 8 + 2 * tig + 1};
      sg[0] = acc0[0]; sg[1] = acc0[1]; sg[2] = acc1[0]; sg[3] = acc1[1];
      s8[0] = acc0[2]; s8[1] = acc0[3]; s8[2] = acc1[2]; s8[3] = acc1[3];
      float mxg = -INFINITY, mx8 = -INFINITY;
      for (int i = 0; i < 4; i++) {
        int j = j0 + col[i];
        bool ok = col[i] < nt && j <= iq0;
        if (ok && iq0 - j < RELX) {
          float bb = __bfloat162float(bias[((size_t)iq0 * NH + h) * RELX + (iq0 - j)]);
          sg[i] += bb;
          s8[i] += bb;
        }
        if (!ok) { sg[i] = -INFINITY; s8[i] = -INFINITY; }
        mxg = fmaxf(mxg, sg[i]);
        mx8 = fmaxf(mx8, s8[i]);
      }
      mxg = fmaxf(mxg, __shfl_xor_sync(0xffffffffu, mxg, 1));
      mxg = fmaxf(mxg, __shfl_xor_sync(0xffffffffu, mxg, 2));
      mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 1));
      mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 2));
      float ng = fmaxf(mg, mxg), n8 = fmaxf(mg8, mx8);
      float ag = expf(mg - ng), a8 = expf(mg8 - n8);
      float sumg = 0.f, sum8 = 0.f;
      for (int i = 0; i < 4; i++) { sg[i] = expf(sg[i] - ng); s8[i] = expf(s8[i] - n8); sumg += sg[i]; sum8 += s8[i]; }
      sumg += __shfl_xor_sync(0xffffffffu, sumg, 1); sumg += __shfl_xor_sync(0xffffffffu, sumg, 2);
      sum8 += __shfl_xor_sync(0xffffffffu, sum8, 1); sum8 += __shfl_xor_sync(0xffffffffu, sum8, 2);
      lg = lg * ag + sumg; lg8 = lg8 * a8 + sum8;
      mg = ng; mg8 = n8;
      for (int d = 0; d < 16; d++) { O[d][0] *= ag; O[d][1] *= ag; O[d][2] *= a8; O[d][3] *= a8; }
      unsigned pa[4];
      {
        bf16 pv[8] = {__float2bfloat16(sg[0]), __float2bfloat16(sg[1]),
                      __float2bfloat16(s8[0]), __float2bfloat16(s8[1]),
                      __float2bfloat16(sg[2]), __float2bfloat16(sg[3]),
                      __float2bfloat16(s8[2]), __float2bfloat16(s8[3])};
        for (int i = 0; i < 4; i++) {
          unsigned lo = *reinterpret_cast<unsigned short*>(&pv[2 * i]);
          unsigned hi = *reinterpret_cast<unsigned short*>(&pv[2 * i + 1]);
          pa[i] = lo | (hi << 16);
        }
      }
      for (int dt = 0; dt < 16; dt++) {
        unsigned bb[2];
        bf16 bv[4];
        for (int i = 0; i < 4; i++) {
          int krow = 2 * tig + (i & 1) + (i >> 1) * 8;
          int key = c0 + krow;
          bv[i] = key < nt ? sv[(size_t)key * DH + dt * 8 + g] : bf16(0.f);
        }
        unsigned lo = *reinterpret_cast<unsigned short*>(&bv[0]);
        unsigned hi = *reinterpret_cast<unsigned short*>(&bv[1]);
        unsigned lo2 = *reinterpret_cast<unsigned short*>(&bv[2]);
        unsigned hi2 = *reinterpret_cast<unsigned short*>(&bv[3]);
        bb[0] = lo | (hi << 16);
        bb[1] = lo2 | (hi2 << 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(O[dt][0]), "+f"(O[dt][1]), "+f"(O[dt][2]), "+f"(O[dt][3])
            : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "r"(bb[0]), "r"(bb[1]));
      }
    }
    __syncthreads();
  }
  float sinkg = __bfloat162float(sink[(size_t)iq0 * NH + h]);
  float den_g, den_8;
  if (sinkg > mg) {
    float f = expf(mg - sinkg);
    den_g = lg * f + 1.f;
    for (int d = 0; d < 16; d++) { O[d][0] *= f; O[d][1] *= f; }
  } else den_g = lg + expf(sinkg - mg);
  if (sinkg > mg8) {
    float f = expf(mg8 - sinkg);
    den_8 = lg8 * f + 1.f;
    for (int d = 0; d < 16; d++) { O[d][2] *= f; O[d][3] *= f; }
  } else den_8 = lg8 + expf(sinkg - mg8);
  for (int dt = 0; dt < 16; dt++) {
    int dim = dt * 8 + 2 * tig;
    if (q0 + g < S) {
      out[(size_t)(q0 + g) * NH * DH + h * DH + dim] = __float2bfloat16(O[dt][0] / den_g);
      out[(size_t)(q0 + g) * NH * DH + h * DH + dim + 1] = __float2bfloat16(O[dt][1] / den_g);
    }
    if (q0 + g + 8 < S) {
      out[(size_t)(q0 + g + 8) * NH * DH + h * DH + dim] = __float2bfloat16(O[dt][2] / den_8);
      out[(size_t)(q0 + g + 8) * NH * DH + h * DH + dim + 1] = __float2bfloat16(O[dt][3] / den_8);
    }
  }
}
