# SPDX-License-Identifier: Apache-2.0
"""Four-stream HC Metal kernels: 2-launch small-row decode/verify and fused prefill."""

import logging
from functools import cache, partial

import mlx.core as mx
import mlx.nn as nn

MAX_SMALL_ROWS = 16
_VALIDATED: set = set()
_FAILED: set = set()
_TKEYS = ("T", "H", "K", "R", "INJ", "RPS", "NDG", "TOTAL_G")
_HEADER = r"""
template <typename T, int N, int BITS> float hc_load_tg(threadgroup T* x, thread float* v) {
    float s=0; for (int i=0; i<N; ++i) { v[i]=float(x[i]); s+=v[i]; }
    if (BITS==4) for (int i=0; i<N; i+=4) { v[i+1]/=16; v[i+2]/=256; v[i+3]/=4096; }
    return s;
}
template <int N, int BITS> float hc_qdot(thread float* x, device const uchar* w, float sc, float bi, float sum) {
    float a=0;
    if (BITS==4) { auto q=reinterpret_cast<device const ushort*>(w);
        for (int i=0; i<N/4; ++i) { ushort v=q[i]; a+=x[4*i]*(v&0xf)+x[4*i+1]*(v&0xf0)+x[4*i+2]*(v&0xf00)+x[4*i+3]*(v&0xf000); }
    } else for (int i=0; i<N; ++i) a+=x[i]*float(w[i]);
    return sc*a+bi*sum;
}
template <typename T, int BITS, int GS, int RPS, int LEN>
void hc_qmv(threadgroup T* xs, device const uint* wb, device const T* sb, device const T* bb, size_t rb, size_t grps, size_t off, uint lane, thread float* out) {
    constexpr int VPT=64/BITS;
    for (int e=int(lane)*VPT; e<LEN; e+=32*VPT) { float v[VPT]; float s=hc_load_tg<T,VPT,BITS>(xs+e,v);
        for (int r=0; r<RPS; ++r) { size_t g=size_t(r)*grps+(off+e)/GS;
            out[r]+=hc_qdot<VPT,BITS>(v,reinterpret_cast<device const uchar*>(wb)+size_t(r)*rb+(off+e)*BITS/8,float(sb[g]),float(bb[g]),s); } }
}"""
_NORM = r"""
uint t=thread_position_in_threadgroup.x, lane=t&31, sg=t>>5;
size_t row=threadgroup_position_in_grid.z, gy=threadgroup_position_in_grid.y, s=gy&3, g=gy>>2, base=row*K+s*H;
constexpr int PER=(H+255)/256; threadgroup T xs[H]; threadgroup float sums[8]; float v[PER], ss=0;
for (int i=0; i<PER; ++i) { size_t k=t+i*256; v[i]=0; if (k<H) { v[i]=float(x[base+k]); WLOAD ss+=v[i]*v[i]; } }
ss=simd_sum(ss); if (lane==0) sums[sg]=ss; threadgroup_barrier(mem_flags::mem_threadgroup);
float tot=0; for (int i=0; i<8; ++i) tot+=sums[i];
float inv=metal::precise::rsqrt(tot/float(H)+eps[0]);
for (int i=0; i<PER; ++i) { size_t k=t+i*256; if (k<H) xs[k]=T(v[i]*inv*(1.0f+float(nw[s*H+k]))); }
threadgroup_barrier(mem_flags::mem_threadgroup); DOWN
for (int i=int(g); i<PER; i+=TOTAL_G) { size_t k=t+i*256; if (k<H) { xn[base+k]=xs[k]; WSTORE } }"""
_DOWN = r"""
if (g<NDG) { size_t n=(g*8+sg)*RPS; float acc[RPS]={0};
    hc_qmv<T,BD,GD,RPS,H>(xs,dw+n*K*BD/32,ds+n*K/GD,db+n*K/GD,K*BD/8,K/GD,s*H,lane,acc);
    for (int r=0; r<RPS; ++r) { float a=simd_sum(acc[r]); if (lane==0) parts[(row*4+s)*(R+4)+n+r]=a; }
} else if (INJ && sg<4) { float acc[1]={0};
    hc_qmv<T,BI,GI,1,H>(xs,iw+sg*K*BI/32,is+sg*K/GI,ib+sg*K/GI,K*BI/8,K/GI,s*H,lane,acc);
    float a=simd_sum(acc[0]); if (lane==0) parts[(row*4+s)*(R+4)+R+sg]=a; }"""
_UP = r"""
uint t=thread_position_in_threadgroup.x, lane=t&31, sg=t>>5;
size_t row=threadgroup_position_in_grid.z, gy=threadgroup_position_in_grid.y; threadgroup T acts[R];
for (int i=t; i<R+(INJ?4:0); i+=256) {
    float v=0; for (int s=0; s<4; ++s) v+=parts[(row*4+s)*(R+4)+i]; v*=0.25f;
    if (i<R) acts[i]=T(v/(1.0f+metal::exp(-v))); else if (INJ && gy==0) inj[row*4+i-R]=T(2.0f/(1.0f+metal::exp(-v)));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint chunk=lane&3, s=(lane>>2)&3; size_t h=gy*16+sg*2+(lane>>4), n=s*H+h; constexpr int PF=32/BU; float acc=0;
for (int e=chunk*(R/4); e<(chunk+1)*(R/4); e+=PF) { float v[PF]; float sum=hc_load_tg<T,PF,BU>(acts+e,v);
    size_t q=n*(R/GU)+e/GU; acc+=hc_qdot<PF,BU>(v,reinterpret_cast<device const uchar*>(uw)+(n*R+e)*BU/8,float(us[q]),float(ub[q]),sum); }
acc+=simd_shuffle_xor(acc,1); acc+=simd_shuffle_xor(acc,2); float val=0;
if (chunk==0) { float g=1.0f/(1.0f+metal::exp(-float(T(acc)))); val=float(T(float(T(g))*float(xn[row*K+n]))); }
val+=simd_shuffle_down(val,4); val+=simd_shuffle_down(val,8);
if (chunk==0 && s==0) mixed[row*H+h]=T(val*0.25f);"""
_READ = r"""
uint t=thread_position_in_threadgroup.x, lane=t&31, sg=t>>5; size_t row=threadgroup_position_in_grid.z;
constexpr int PER=(H+255)/256; float acc[PER]={0}; STAGING
for (int s=0; s<4; ++s) {
    for (int i=0; i<PER; ++i) { size_t h=t+i*256; if (h<H) { size_t n=row*K+s*H+h; T v=xn[n]; LOAD
        float g=1.0f/(1.0f+metal::exp(-float(up[n]))); acc[i]+=float(T(float(T(g))*float(v))); } }
    DOT
}
for (int i=0; i<PER; ++i) { size_t h=t+i*256; if (h<H) mixed[row*H+h]=T(acc[i]*0.25f); }
REDUCE"""
_DOT = r"""
threadgroup_barrier(mem_flags::mem_threadgroup); constexpr int PF=32/BI;
for (int e=t*PF; e<H; e+=256*PF) { float v[PF]; float sum=hc_load_tg<T,PF,BI>(xs+e,v);
    for (int r=0; r<4; ++r) { size_t q=size_t(r)*K/GI+(s*H+e)/GI;
        res[r]+=hc_qdot<PF,BI>(v,reinterpret_cast<device const uchar*>(iw)+(size_t(r)*K+s*H+e)*BI/8,float(is[q]),float(ib[q]),sum); } }
if (s<3) threadgroup_barrier(mem_flags::mem_threadgroup);"""
_REDUCE = r"""
for (int r=0; r<4; ++r) { float v=simd_sum(res[r]); if (lane==0) sums[r*8+sg]=v; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (t<4) { float v=0; for (int i=0; i<8; ++i) v+=sums[t*8+i]; inj[row*4+t]=T(2.0f/(1.0f+metal::exp(-v*0.25f))); }"""
_WLOAD = "v[i]=float(T(v[i]+float(T(float(branch[row*H+k])*float(gate[row*4+s])))));"
_STAGE = "threadgroup T xs[H]; threadgroup float sums[32]; float res[4]={0};"


@cache
def _kernel(kind, write=False, small=False, inject=False):
    if kind == "norm":
        ins = ["x", "nw", "eps"] + (["branch", "gate"] if write else [])
        outs = ["xn"] + (["y_out"] if write else [])
        if small:
            ins, outs = ins + ["dw", "ds", "db", "iw", "is", "ib"], outs + ["parts"]
        src = _NORM.replace("DOWN", _DOWN if small else "")
        src = src.replace("WLOAD", _WLOAD if write else "")
        src = src.replace("WSTORE", "y_out[base+k]=T(v[i]);" if write else "")
        name = "decode_norm_down" if small else "stream_norm"
    elif kind == "up":
        ins, outs, src, name = (
            ["xn", "parts", "uw", "us", "ub"],
            ["mixed", "inj"],
            _UP,
            "decode_up_mix",
        )
    else:
        ins = ["xn", "up"] + (["iw", "is", "ib"] if inject else [])
        outs = ["mixed"] + (["inj"] if inject else [])
        src, name = _READ, "prefill_read" + ("_inject" if inject else "")
        reps = (
            ("STAGING", _STAGE),
            ("LOAD", "xs[h]=v;"),
            ("DOT", _DOT),
            ("REDUCE", _REDUCE),
        )
        for k, v in reps:
            src = src.replace(k, v if inject else "")
    return mx.fast.metal_kernel("qwen4_hc_" + name, ins, outs, src, _HEADER)


@cache
def _eps_array(eps):
    return mx.array([eps], mx.float32)


@partial(mx.compile, shapeless=True)
def _silu_div(x, hc):
    return nn.silu(x / hc)


@partial(mx.compile, shapeless=True)
def _inject_gate(x, hc):
    return 2 * mx.sigmoid(x / hc)


def _compact(p):
    ok = type(p) is nn.QuantizedLinear
    return ok and p.bits in (4, 8) and p.group_size in (32, 64)


def _proj_ok(p, ni, no, dt):
    if type(p) not in (nn.Linear, nn.QuantizedLinear) or "bias" in p:
        return False
    if type(p) is nn.Linear:
        return p.weight.shape == (no, ni) and p.weight.dtype == dt
    if p.mode != "affine" or ni % p.group_size or ni * p.bits % 32:
        return False
    gs = (no, ni // p.group_size)
    if p.weight.shape != (no, ni * p.bits // 32) or p.weight.dtype != mx.uint32:
        return False
    sc, bi = p.get("scales"), p.get("biases")
    return (
        isinstance(sc, mx.array)
        and isinstance(bi, mx.array)
        and sc.shape == gs == bi.shape
        and sc.dtype == dt == bi.dtype
    )


def _module_plan(m, dt):
    h, r, hc, nw = m.hidden_size, m.hc_lowrank, m.hc_count, m.hc_norm.weight
    d, u, ij = m.input_mix_weight_down, m.input_mix_weight_up, m.block_inject_weight
    ps = (d, u) if ij is None else (d, u, ij)
    sc = (dt, h, r, hc, m.hc_norm.group_size, m.hc_norm.eps)
    ks = ("weight", "scales", "biases", "bias")
    rf = (nw, *ps, *(p.get(k) for p in ps for k in ks))
    c = m.__dict__.get("_hc_plan")
    if c is not None and c[0] == sc and len(c[1]) == len(rf):
        if all(a is b for a, b in zip(c[1], rf)):
            return c[2]
    plan = _build_plan(m, dt, h, r, hc, nw, d, u, ij)
    object.__setattr__(m, "_hc_plan", (sc, rf, plan))
    return plan


def _build_plan(m, dt, h, r, hc, nw, d, u, ij):
    if dt not in (mx.bfloat16, mx.float16):
        return None, "activation_dtype"
    if hc != 4 or h % 64 or h * 2 + 128 > 32768:
        return None, "geometry"
    ok_nw = m.hc_norm.group_size == h and nw.shape == (4 * h,)
    if not (ok_nw and nw.dtype in (mx.float32, dt)):
        return None, "norm"
    ps = [(d, 4 * h, r), (u, r, 4 * h)] + ([(ij, 4 * h, hc)] if ij is not None else [])
    if not all(_proj_ok(p, ni, no, dt) for p, ni, no in ps):
        return None, "unsupported_projection"
    has_inj, fused_inj = ij is not None, ij is not None and _compact(ij)
    small_ok = r % 64 == 0 and r * 2 <= 32768 and all(_compact(p) for p, _, _ in ps)
    bg = []
    for lbl, p in (("D", d), ("U", u), ("I", ij)):
        b, gs = (p.bits, p.group_size) if _compact(p) else (4, 64)
        bg += [("B" + lbl, b), ("G" + lbl, gs)]
    bk = lambda p: (p.weight, p.scales, p.biases)  # noqa: E731
    bks = (bk(d) + bk(ij if has_inj else d), bk(u)) if small_ok else ((), ())
    pd = tuple(
        (type(p), getattr(p, "bits", 0), getattr(p, "group_size", 0)) for p, _, _ in ps
    )
    bsig = (dt, nw.dtype, h, r, pd)
    eps, ijb = _eps_array(m.hc_norm.eps), bk(ij) if fused_inj else ()
    meta = (h, r, hc, has_inj, small_ok, fused_inj)
    return (meta, tuple(bg), eps, bks, ijb, bsig), None


def fused_hc_forward(m, x, write=None) -> tuple[object | None, str | None]:
    """Return fused HC outputs or (None, reason) without mutating module weights."""
    if m.training:
        return None, "training"
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None, "no_metal"
    if x.size == 0:
        return None, "geometry"
    dt, lead = x.dtype, x.shape[:-1]
    plan, err = _module_plan(m, dt)
    if err is not None:
        return None, err
    meta, bg, eps, banks, ij_bk, bsig = plan
    h, r, hc, has_inj, small_ok, fused_inj = meta
    if write is not None:
        ok = len(write) == 2 and write[0].dtype == dt == write[1].dtype
        if not (ok and write[0].shape == (*lead, h) and write[1].shape == (*lead, hc)):
            return None, "write"
    rows = x.size // (4 * h)
    small = small_ok and rows <= MAX_SMALL_ROWS
    # The large-row kernels' template does not depend on ``rows`` (rps=1,
    # tg=1), so validate them once per configuration rather than once per
    # prefill length; each validation is a blocking mx.eval.
    sig = (*bsig, rows if small else -1, write is not None)
    if sig in _FAILED:
        return None, "runtime_error"
    try:
        cap = 1 if rows <= 2 else (2 if rows <= 6 else 4)
        rps = next(v for v in (4, 2, 1) if v <= cap and (r // 8) % v == 0)
        rps = rps if small else 1
        ndg, tg = r // (8 * rps), (r // (8 * rps) + int(has_inj)) if small else 1
        vals = (dt, h, 4 * h, r, int(has_inj), rps, ndg, tg)
        tpl, grid_tg = [*zip(_TKEYS, vals), *bg], (256, 1, 1)

        def go(kern, ins, y, shps, dts):
            kw = dict(inputs=ins, template=tpl, grid=(256, y, rows))
            return kern(
                **kw, threadgroup=grid_tg, output_shapes=shps, output_dtypes=dts
            )

        ins = [x, m.hc_norm.weight, eps] + (list(write) if write is not None else [])
        shps = [x.shape] + ([x.shape] if write is not None else [])
        dts = [dt] * len(shps)
        if small:
            ins += list(banks[0])
            shps, dts = shps + [(rows, hc, r + hc)], dts + [mx.float32]
        norm = go(_kernel("norm", write is not None, small), ins, hc * tg, shps, dts)
        xn, res = norm[0], norm[1] if write is not None else x
        oshps = [(*lead, h), (*lead, hc)]
        if small:
            ku = _kernel("up")
            mixed, inj = go(ku, [xn, norm[-1], *banks[1]], h // 16, oshps, [dt, dt])
        else:
            proj = m.input_mix_weight_up(_silu_div(m.input_mix_weight_down(xn), hc))
            rsh = oshps if fused_inj else oshps[:1]
            kr = _kernel("read", inject=fused_inj)
            rout = go(kr, [xn, proj, *ij_bk], 1, rsh, [dt] * len(rsh))
            mixed = rout[0]
            if fused_inj:
                inj = rout[1]
            elif has_inj:
                inj = _inject_gate(m.block_inject_weight(xn), hc)
            else:
                inj = None
        out = (mixed, res, inj) if has_inj else ((mixed, res) if write else mixed)
        if sig not in _VALIDATED:
            mx.eval(out)
            _VALIDATED.add(sig)
        return out, None
    except Exception:
        _FAILED.add(sig)
        logging.getLogger(__name__).warning(
            "HC specialization failed; using stock", exc_info=True
        )
        return None, "runtime_error"
