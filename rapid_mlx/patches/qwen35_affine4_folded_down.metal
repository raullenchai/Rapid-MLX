// Adapted from MIT-licensed code, Copyright (c) 2026 David Dalcu.
// See QWEN35_AFFINE4_LICENSE for the full permission and warranty notice.
const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
const int row0 = int(threadgroup_position_in_grid.y) * ROWS;
const size_t token = threadgroup_position_in_grid.z;
const device T* av = act + token * (TOPK + 1) * I;
constexpr int KW4 = I / 4, KG = I / GS;
threadgroup T part[(TOPK + 1) * ROWS];
const bool routed = slot < TOPK;
const size_t row = routed ? size_t(inds[token * TOPK + slot]) * H + row0 : size_t(row0);
const device ushort* dw = (const device ushort*)(routed ? wd_q : sd_q) + row * KW4 + lane * 4;
const device T* scales = routed ? d_scales : sd_scales;
const device T* biases = routed ? d_biases : sd_biases;
float projected[ROWS] = {0.0f};
for (int k = 0; k < I; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk < I) {
    float xt[16];
    const int gi = kk / GS, koff = k / 4;
    if (routed) {
      const float sum = rapid_affine4_load16<true>(av + slot * I + kk, xt);
      for (int r = 0; r < ROWS; ++r) {
        const size_t sg = (row + r) * KG + gi;
        projected[r] += float(scales[sg]) * rapid_affine4_dot16_prescaled(dw + r * KW4 + koff, xt) + float(biases[sg]) * sum;
      }
    } else {
      const float sum = rapid_affine4_load16<false>(av + slot * I + kk, xt);
      for (int r = 0; r < ROWS; ++r) {
        const size_t sg = (row + r) * KG + gi;
        projected[r] += float(scales[sg]) * rapid_affine4_qmv_dot16(dw + r * KW4 + koff, xt) + float(biases[sg]) * sum;
      }
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  const T value = T(simd_sum(projected[r]));
  if (lane == 0) part[slot * ROWS + r] = value;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (slot == 0 && int(lane) < ROWS) {
  float acc = 0;
  for (int e = 0; e < TOPK; ++e) acc += float(T(float(part[e * ROWS + lane]) * float(scores[token * TOPK + e])));
  const T out = T(acc), gl = glog[token];
  auto sy = 1 / (1 + metal::precise::exp(metal::abs(gl)));
  const T sig = (gl < 0) ? sy : 1 - sy;
  const T gated = T(float(sig) * float(part[TOPK * ROWS + lane]));
  y[token * H + row0 + lane] = T(float(out) + float(gated));
}
