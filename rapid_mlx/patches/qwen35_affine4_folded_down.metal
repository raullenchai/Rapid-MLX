// Adapted from MIT-licensed code, Copyright (c) 2026 David Dalcu.
// See QWEN35_AFFINE4_LICENSE for the full permission and warranty notice.
const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
const int row0 = int(threadgroup_position_in_grid.y) * ROWS;
constexpr int KW2 = I / 16, KG = I / GS;
threadgroup T part[(TOPK + 1) * ROWS];
const bool routed = slot < TOPK;
const size_t row = routed ? size_t(inds[slot]) * H + row0 : size_t(row0);
const device uint2* dw = (const device uint2*)(routed ? wd_q : sd_q) + row * KW2 + lane;
const device T* scales = routed ? d_scales : sd_scales;
const device T* biases = routed ? d_biases : sd_biases;
float projected[ROWS] = {0.0f};
if (routed) {
for (int k = 0; k < I; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk < I) {
    float xr[16], xs = 0;
    for (int i = 0; i < 16; ++i) { xr[i] = float(act[slot * I + kk + i]); xs += xr[i]; }
    for (int r = 0; r < ROWS; ++r) {
      const size_t sg = (row + r) * KG + kk / GS;
      projected[r] += float(scales[sg]) * rapid_affine4_dot16(dw[r * KW2 + k / 16], xr) + float(biases[sg]) * xs;
    }
  } }
} else {
  constexpr int KW4 = I / 4;
  for (int k = 0; k < I; k += 512) {
    const int kk = k + int(lane) * 16;
    if (kk < I) {
      float xt[16], sum = 0.0f;
      for (int i = 0; i < 4; ++i) {
        float x0 = float(act[slot * I + kk + 4 * i]), x1 = float(act[slot * I + kk + 4 * i + 1]);
        float x2 = float(act[slot * I + kk + 4 * i + 2]), x3 = float(act[slot * I + kk + 4 * i + 3]);
        sum += x0 + x1 + x2 + x3;
        xt[4 * i] = x0; xt[4 * i + 1] = x1 / 16.0f;
        xt[4 * i + 2] = x2 / 256.0f; xt[4 * i + 3] = x3 / 4096.0f;
      }
      for (int r = 0; r < ROWS; ++r) {
        const size_t sg = (row + r) * KG + kk / GS;
        projected[r] += float(sd_scales[sg]) * rapid_affine4_qmv_dot16((const device ushort*)sd_q + (row + r) * KW4 + kk / 4, xt) + float(sd_biases[sg]) * sum;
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
  for (int e = 0; e < TOPK; ++e) acc += float(T(float(part[e * ROWS + lane]) * float(scores[e])));
  const T out = T(acc), gl = glog[0];
  auto sy = 1 / (1 + metal::precise::exp(metal::abs(gl)));
  const T sig = (gl < 0) ? sy : 1 - sy;
  const T gated = T(float(sig) * float(part[TOPK * ROWS + lane]));
  y[row0 + lane] = T(float(out) + float(gated));
}
