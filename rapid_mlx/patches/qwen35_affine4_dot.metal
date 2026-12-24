// Adapted from MIT-licensed code, Copyright (c) 2026 David Dalcu.
// See QWEN35_AFFINE4_LICENSE for the full permission and warranty notice.
inline float rapid_affine4_dot16(uint2 w, thread const float* x) {
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float((w.x >> (4 * j)) & 0xFu);
    b += x[8 + j] * float((w.y >> (4 * j)) & 0xFu);
  }
  return a + b;
}

// Sixteen packed BITS-wide codes against sixteen inputs. MLX packs codes as one
// little-endian bit stream, so sixteen codes always fill 2 * BITS whole bytes.
template<int BITS>
inline float rapid_affine_dot16(const device uchar* wp, thread const float* x) {
  static_assert(BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8, "unsupported bits");
  if constexpr (BITS == 4) {
    return rapid_affine4_dot16(*(const device uint2*)wp, x);
  } else {
    uint4 g;  // four codes in each lane
    if constexpr (BITS == 5) {
      const device ushort* w = (const device ushort*)wp;
      const uint a = w[0], b = w[1], c = w[2], d = w[3], e = w[4];
      g = uint4(a | (b & 0xfu) << 16, b >> 4 | (c & 0xffu) << 12,
                c >> 8 | (d & 0xfffu) << 8, d >> 12 | e << 4);
    } else if constexpr (BITS == 6) {
      const device uint* w = (const device uint*)wp;
      const uint a = w[0], b = w[1], c = w[2];
      g = uint4(a, a >> 24 | b << 8, b >> 16 | c << 16, c >> 8);
    } else {
      g = *(const device uint4*)wp;
    }
    constexpr uint M = (1u << BITS) - 1u;
    float a = 0.0f, b = 0.0f;
    for (int j = 0; j < 4; ++j) {
      a += x[j] * float((g.x >> (BITS * j)) & M) + x[4 + j] * float((g.y >> (BITS * j)) & M);
      b += x[8 + j] * float((g.z >> (BITS * j)) & M) + x[12 + j] * float((g.w >> (BITS * j)) & M);
    }
    return a + b;
  }
}

inline float rapid_affine4_qmv_dot16(const device ushort* wp, thread const float* xt) {
  const ushort4 w = *(const device ushort4*)wp;
  float qacc = 0.0f;
  qacc += xt[0] * float(w.x & 0x000fu) + xt[1] * float(w.x & 0x00f0u)
        + xt[2] * float(w.x & 0x0f00u) + xt[3] * float(w.x & 0xf000u);
  qacc += xt[4] * float(w.y & 0x000fu) + xt[5] * float(w.y & 0x00f0u)
        + xt[6] * float(w.y & 0x0f00u) + xt[7] * float(w.y & 0xf000u);
  qacc += xt[8] * float(w.z & 0x000fu) + xt[9] * float(w.z & 0x00f0u)
        + xt[10] * float(w.z & 0x0f00u) + xt[11] * float(w.z & 0xf000u);
  qacc += xt[12] * float(w.w & 0x000fu) + xt[13] * float(w.w & 0x00f0u)
        + xt[14] * float(w.w & 0x0f00u) + xt[15] * float(w.w & 0xf000u);
  return qacc;
}

template<bool SEQ_SUM = false, typename T>
inline float rapid_affine4_load16(const device T* xp, thread float* xt) {
  float sum = 0.0f;
  for (int i = 0; i < 4; ++i) {
    float x0 = float(xp[4*i]), x1 = float(xp[4*i+1]);
    float x2 = float(xp[4*i+2]), x3 = float(xp[4*i+3]);
    if constexpr (SEQ_SUM) { sum += x0; sum += x1; sum += x2; sum += x3; }
    else sum += x0 + x1 + x2 + x3;
    xt[4*i] = x0; xt[4*i+1] = x1 / 16.0f;
    xt[4*i+2] = x2 / 256.0f; xt[4*i+3] = x3 / 4096.0f;
  }
  return sum;
}
inline float rapid_affine4_dot16_prescaled(const device ushort* wp, thread const float* xt) {
  const ushort4 w = *(const device ushort4*)wp;
  float a = 0.0f, b = 0.0f;
  a += xt[0] * float(w.x & 0x000fu); a += xt[1] * float(w.x & 0x00f0u);
  a += xt[2] * float(w.x & 0x0f00u); a += xt[3] * float(w.x & 0xf000u);
  a += xt[4] * float(w.y & 0x000fu); a += xt[5] * float(w.y & 0x00f0u);
  a += xt[6] * float(w.y & 0x0f00u); a += xt[7] * float(w.y & 0xf000u);
  b += xt[8] * float(w.z & 0x000fu); b += xt[9] * float(w.z & 0x00f0u);
  b += xt[10] * float(w.z & 0x0f00u); b += xt[11] * float(w.z & 0xf000u);
  b += xt[12] * float(w.w & 0x000fu); b += xt[13] * float(w.w & 0x00f0u);
  b += xt[14] * float(w.w & 0x0f00u); b += xt[15] * float(w.w & 0xf000u);
  return a + b;
}
template<typename T> inline T rapid_affine4_sigmoid(T g) {
  auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
  return (g < 0) ? sy : 1 - sy;
}
template<> inline bfloat16_t rapid_affine4_sigmoid(bfloat16_t g) {
  const float gf = float(g);
  const bfloat16_t e = bfloat16_t(1.0f + float(bfloat16_t(metal::precise::exp(metal::abs(gf)))));
  const bfloat16_t sy = bfloat16_t(metal::precise::divide(1.0f, float(e)));
  return (gf < 0.0f) ? sy : bfloat16_t(1.0f - float(sy));
}
