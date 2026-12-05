// Adapted from MIT-licensed code, Copyright (c) 2026 David Dalcu.
// See QWEN35_AFFINE4_LICENSE for the full permission and warranty notice.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
threadgroup uint tg_exp[1];
int b = int(threadgroup_position_in_grid.y);
constexpr int KW2 = K / 16, KG = K / GS, BLOCKS_PER_EXP = N / (NSG * ROWS);
if (b == 0) {
  if (sg == 0) {
    float dot = 0;
    constexpr int G = (K >= 256) ? (K / 256) : 1;
    if (K % 256 == 0 && G <= 32) {
      float partial[G];
      for (int g = 0; g < G; ++g) {
        float s = 0.0f;
        const uint base = (uint(g) * 32u + lane) * 8u;
        for (uint j = 0; j < 8; ++j) s += float(x[base + j]) * shared_w[base + j];
        partial[g] = simd_sum(s);
      }
      dot = simd_sum(int(lane) < G ? partial[lane] : 0.0f);
    } else {
      for (int k = int(lane); k < K; k += 32) dot += float(x[k]) * shared_w[k];
      dot = simd_sum(dot);
    }
    if (lane == 0) glog[0] = T(dot);
  } else if (sg == 1) rapid_write_route<NE, TOPK>(logits, lane, inds, scores);
  return;
}
b -= 1; const int slot = b / BLOCKS_PER_EXP;
const int row0 = (b % BLOCKS_PER_EXP) * (NSG * ROWS) + int(sg) * ROWS;
int out_slot = TOPK; size_t srow = row0;
const device uint2 *gw, *uw; const device T *gsc, *gbi, *usc, *ubi;
if (slot == 0) {
  gw = (const device uint2*)sg_w + srow * KW2 + lane;
  uw = (const device uint2*)su_w + srow * KW2 + lane;
  gsc = sg_s; gbi = sg_b; usc = su_s; ubi = su_b;
} else {
  out_slot = slot - 1;
  if (sg == 0) {
    uint ex = rapid_nth<NE, TOPK>(logits, lane, out_slot);
    if (lane == 0) tg_exp[0] = ex;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  srow = size_t(tg_exp[0]) * (2 * N) + row0;
  gw = (const device uint2*)w_gu + srow * KW2 + lane;
  uw = (const device uint2*)w_gu + (srow + N) * KW2 + lane;
  gsc = s_gu; gbi = b_gu; usc = s_gu + N * KG; ubi = b_gu + N * KG;
}
float ag[ROWS] = {0.0f}, au[ROWS] = {0.0f};
if (slot == 0) {
  constexpr int KW4 = K / 4;
  for (int k = 0; k < K; k += 512) {
    const int kk = k + int(lane) * 16;
    if (kk < K) {
      float xt[16], sum = 0.0f;
      for (int i = 0; i < 4; ++i) {
        float x0 = float(x[kk + 4 * i]), x1 = float(x[kk + 4 * i + 1]);
        float x2 = float(x[kk + 4 * i + 2]), x3 = float(x[kk + 4 * i + 3]);
        sum += x0 + x1 + x2 + x3;
        xt[4 * i] = x0; xt[4 * i + 1] = x1 / 16.0f;
        xt[4 * i + 2] = x2 / 256.0f; xt[4 * i + 3] = x3 / 4096.0f;
      }
      for (int r = 0; r < ROWS; ++r) {
        const size_t sc = (srow + r) * KG + kk / GS;
        ag[r] += float(sg_s[sc]) * rapid_affine4_qmv_dot16((const device ushort*)sg_w + (srow + r) * KW4 + kk / 4, xt) + float(sg_b[sc]) * sum;
        au[r] += float(su_s[sc]) * rapid_affine4_qmv_dot16((const device ushort*)su_w + (srow + r) * KW4 + kk / 4, xt) + float(su_b[sc]) * sum;
      }
    }
  }
} else {
for (int k = 0; k < K; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk < K) {
    float xr[16], xs = 0.0f;
    for (int i = 0; i < 16; ++i) { xr[i] = float(x[kk + i]); xs += xr[i]; }
    const int gi = kk / GS;
    for (int r = 0; r < ROWS; ++r) {
      const size_t sc = (srow + r) * KG + gi;
      ag[r] += float(gsc[sc]) * rapid_affine4_dot16(gw[r * KW2 + k / 16], xr) + float(gbi[sc]) * xs;
      au[r] += float(usc[sc]) * rapid_affine4_dot16(uw[r * KW2 + k / 16], xr) + float(ubi[sc]) * xs;
    }
  } }
}
for (int r = 0; r < ROWS; ++r) {
  const float g = simd_sum(ag[r]), u = simd_sum(au[r]);
  if (lane == 0) {
    const T gt = T(g);
    y[size_t(out_slot) * N + row0 + r] = (gt * sigtab[as_type<ushort>(gt)]) * T(u);
  }
}
