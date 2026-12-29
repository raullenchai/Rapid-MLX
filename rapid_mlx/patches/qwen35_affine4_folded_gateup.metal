// Adapted from MIT-licensed code, Copyright (c) 2026 David Dalcu.
// See QWEN35_AFFINE4_LICENSE for the full permission and warranty notice.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
threadgroup uint tg_exp[1];
int b = int(threadgroup_position_in_grid.y);
// One token per z step; tokens share nothing but the weights.
const size_t token = threadgroup_position_in_grid.z;
const device T* xv = x + token * K;
const device T* lv = logits + token * NE;
constexpr int KW4 = K / 4, KG = K / GS, BLOCKS_PER_EXP = N / (NSG * ROWS);
if (b == 0) {
  if (sg == 0) {
    float dot = 0;
    constexpr int G = (K >= 256) ? (K / 256) : 1;
    if (K % 256 == 0 && G <= 32) {
      float partial[G];
      for (int g = 0; g < G; ++g) {
        float s = 0.0f;
        const uint base = (uint(g) * 32u + lane) * 8u;
        for (uint j = 0; j < 8; ++j) s += float(xv[base + j]) * shared_w[base + j];
        partial[g] = simd_sum(s);
      }
      dot = simd_sum(int(lane) < G ? partial[lane] : 0.0f);
    } else {
      for (int k = int(lane); k < K; k += 32) dot += float(xv[k]) * shared_w[k];
      dot = simd_sum(dot);
    }
    if (lane == 0) glog[token] = T(dot);
  } else if (sg == 1) rapid_write_route<NE, TOPK>(lv, lane, inds + token * TOPK, scores + token * TOPK);
  return;
}
b -= 1; const int slot = b / BLOCKS_PER_EXP;
const int row0 = (b % BLOCKS_PER_EXP) * (NSG * ROWS) + int(sg) * ROWS;
int out_slot = TOPK; size_t srow = row0;
const device ushort *gw, *uw; const device T *gsc, *gbi, *usc, *ubi;
if (slot == 0) {
  gw = (const device ushort*)sg_w + srow * KW4 + lane * 4;
  uw = (const device ushort*)su_w + srow * KW4 + lane * 4;
  gsc = sg_s; gbi = sg_b; usc = su_s; ubi = su_b;
} else {
  out_slot = slot - 1;
  if (sg == 0) {
    uint ex = rapid_nth<NE, TOPK>(lv, lane, out_slot);
    if (lane == 0) tg_exp[0] = ex;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  srow = size_t(tg_exp[0]) * (2 * N) + row0;
  gw = (const device ushort*)w_gu + srow * KW4 + lane * 4;
  uw = (const device ushort*)w_gu + (srow + N) * KW4 + lane * 4;
  gsc = s_gu; gbi = b_gu; usc = s_gu + N * KG; ubi = b_gu + N * KG;
}
float ag[ROWS] = {0.0f}, au[ROWS] = {0.0f};
for (int k = 0; k < K; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk < K) {
    float xt[16];
    const int gi = kk / GS, koff = k / 4;
    if (slot == 0) {
      const float sum = rapid_affine4_load16<false>(xv + kk, xt);
      for (int r = 0; r < ROWS; ++r) {
        const size_t sc = (srow + r) * KG + gi;
        ag[r] += float(gsc[sc]) * rapid_affine4_qmv_dot16(gw + r * KW4 + koff, xt) + float(gbi[sc]) * sum;
        au[r] += float(usc[sc]) * rapid_affine4_qmv_dot16(uw + r * KW4 + koff, xt) + float(ubi[sc]) * sum;
      }
    } else {
      const float sum = rapid_affine4_load16<true>(xv + kk, xt);
      for (int r = 0; r < ROWS; ++r) {
        const size_t sc = (srow + r) * KG + gi;
        ag[r] += float(gsc[sc]) * rapid_affine4_dot16_prescaled(gw + r * KW4 + koff, xt) + float(gbi[sc]) * sum;
        au[r] += float(usc[sc]) * rapid_affine4_dot16_prescaled(uw + r * KW4 + koff, xt) + float(ubi[sc]) * sum;
      }
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  const float g = simd_sum(ag[r]), u = simd_sum(au[r]);
  if (lane == 0) {
    const T gt = T(g);
    y[(token * (TOPK + 1) + out_slot) * N + row0 + r] = (gt * rapid_affine4_sigmoid(gt)) * T(u);
  }
}
