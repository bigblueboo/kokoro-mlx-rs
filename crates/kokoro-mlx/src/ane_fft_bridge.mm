// Native Objective-C++ Spectral-ANE engine for the Kokoro iSTFTNet generator.
//
// Novel architecture (Cycle 1 breakthrough):
//   - All 48 resblock convolutions (k = 3, 7, 11; d = 1, 3, 5) execute on the Apple Neural Engine
//     in the 64-point unitary RFFT domain as `groups=32` 1x1 convolutions over zero-copy
//     IOSurface-backed FP16 tensors (`[1, 32 * 2 * C, 1, S]`), cutting ANE compute ~3.4x vs
//     direct time-domain ANE convolutions while eliminating folded-row halos and dilation penalties.
//   - Coalesced Metal kernels run fused `AdaIN + Snake1D + 64-pt RFFT` (prologue) and
//     `64-pt IRFFT + bias + residual + Chan variance stats` (epilogue) in FP32 registers,
//     achieving ~57 dB audio SNR (+10.8 dB over direct FP16 ANE).
//   - The 3 parallel MRF branches (and stage-1 noise branch) pipeline Metal transforms on GPU
//     simultaneously with ANE `groups=32` executions on independent MTLCommandQueues.
//   - Arbitrary numbers of utterances (up to 32) pack linearly with zero halo waste and exact
//     per-utterance InstanceNorm statistics and boundary zero-padding.

#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <dlfcn.h>
#import <unistd.h>

#include <algorithm>
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

static const char* kFftAneMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct cpx { float r; float i; };
inline cpx cp(float r, float i) { cpx z; z.r = r; z.i = i; return z; }
inline cpx cadd(cpx a, cpx b) { return cp(a.r + b.r, a.i + b.i); }
inline cpx csub(cpx a, cpx b) { return cp(a.r - b.r, a.i - b.i); }
inline cpx cmul(cpx a, cpx b) { return cp(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r); }

template <int SG>
inline cpx rot90(cpx a) { return SG < 0 ? cp(a.i, -a.r) : cp(-a.i, a.r); }

template <int SG>
inline void fft8(thread cpx* z) {
    const float h = 0.707106781186547524400844362104849f;
    cpx t0 = cadd(z[0], z[4]), t1 = csub(z[0], z[4]), t2 = cadd(z[2], z[6]), t3 = rot90<SG>(csub(z[2], z[6]));
    cpx e0 = cadd(t0, t2), e2 = csub(t0, t2), e1 = cadd(t1, t3), e3 = csub(t1, t3);
    cpx u0 = cadd(z[1], z[5]), u1 = csub(z[1], z[5]), u2 = cadd(z[3], z[7]), u3 = rot90<SG>(csub(z[3], z[7]));
    cpx o0 = cadd(u0, u2), o2 = csub(u0, u2), o1 = cadd(u1, u3), o3 = csub(u1, u3);
    cpx w1 = cmul(o1, cp(h, SG < 0 ? -h : h));
    cpx w2 = rot90<SG>(o2);
    cpx w3 = cmul(o3, cp(-h, SG < 0 ? -h : h));
    z[0] = cadd(e0, o0); z[4] = csub(e0, o0);
    z[1] = cadd(e1, w1); z[5] = csub(e1, w1);
    z[2] = cadd(e2, w2); z[6] = csub(e2, w2);
    z[3] = cadd(e3, w3); z[7] = csub(e3, w3);
}

template <int SG>
inline void fft32_simd(thread cpx& z, uint l, constant float* tw) {
    // Branchless 32-pt radix-2 DIF complex FFT across one 32-lane SIMD group using simd_shuffle_xor.
    // Stage 0: stride 16
    {
        cpx mate = cp(simd_shuffle_xor(z.r, 16), simd_shuffle_xor(z.i, 16));
        bool hi = (l & 16u) != 0u;
        float r = hi ? (mate.r - z.r) : (z.r + mate.r);
        float im = hi ? (mate.i - z.i) : (z.i + mate.i);
        uint idx = (l & 15u) * 2u;
        float wr = hi ? tw[idx] : 1.0f;
        float wi = hi ? (SG < 0 ? -tw[64u + idx] : tw[64u + idx]) : 0.0f;
        z = cp(fma(r, wr, -im * wi), fma(r, wi, im * wr));
    }
    // Stage 1: stride 8
    {
        cpx mate = cp(simd_shuffle_xor(z.r, 8), simd_shuffle_xor(z.i, 8));
        bool hi = (l & 8u) != 0u;
        float r = hi ? (mate.r - z.r) : (z.r + mate.r);
        float im = hi ? (mate.i - z.i) : (z.i + mate.i);
        uint idx = (l & 7u) * 4u;
        float wr = hi ? tw[idx] : 1.0f;
        float wi = hi ? (SG < 0 ? -tw[64u + idx] : tw[64u + idx]) : 0.0f;
        z = cp(fma(r, wr, -im * wi), fma(r, wi, im * wr));
    }
    // Stage 2: stride 4
    {
        cpx mate = cp(simd_shuffle_xor(z.r, 4), simd_shuffle_xor(z.i, 4));
        bool hi = (l & 4u) != 0u;
        float r = hi ? (mate.r - z.r) : (z.r + mate.r);
        float im = hi ? (mate.i - z.i) : (z.i + mate.i);
        uint idx = (l & 3u) * 8u;
        float wr = hi ? tw[idx] : 1.0f;
        float wi = hi ? (SG < 0 ? -tw[64u + idx] : tw[64u + idx]) : 0.0f;
        z = cp(fma(r, wr, -im * wi), fma(r, wi, im * wr));
    }
    // Stage 3: stride 2
    {
        cpx mate = cp(simd_shuffle_xor(z.r, 2), simd_shuffle_xor(z.i, 2));
        bool hi = (l & 2u) != 0u;
        float r = hi ? (mate.r - z.r) : (z.r + mate.r);
        float im = hi ? (mate.i - z.i) : (z.i + mate.i);
        bool rot = hi && ((l & 1u) != 0u);
        float rr = SG < 0 ? im : -im;
        float ri = SG < 0 ? -r : r;
        z = cp(rot ? rr : r, rot ? ri : im);
    }
    // Stage 4: stride 1 (leaves result in bit-reversed order across 32 lanes)
    {
        cpx mate = cp(simd_shuffle_xor(z.r, 1), simd_shuffle_xor(z.i, 1));
        bool hi = (l & 1u) != 0u;
        z = cp(hi ? (mate.r - z.r) : (z.r + mate.r), hi ? (mate.i - z.i) : (z.i + mate.i));
    }
}

template <int SG>
inline void fft32_simd_h2(thread half2& z, uint l, constant float* tw) {
    // Packed half2 32-pt radix-2 DIF FFT: 5 single-word simd_shuffle_xor instructions (half the shuffles!)
    // Scaled by 0.5 at stages 0,1,2 to stay safely inside FP16 normal range (total scale = 1/8 = exact unitary 64-pt factor!).
    #define H2_SHUF(v, s) as_type<half2>(simd_shuffle_xor(as_type<uint>(v), (s)))
    {
        half2 mate = H2_SHUF(z, 16);
        bool hi = (l & 16u) != 0u;
        half2 d = (hi ? (mate - z) : (z + mate)) * half(0.5h);
        uint idx = (l & 15u) * 2u;
        half wr = hi ? half(tw[idx]) : half(1.0h);
        half wi = hi ? half(SG < 0 ? -tw[64u + idx] : tw[64u + idx]) : half(0.0h);
        z = half2(fma(d.x, wr, -d.y * wi), fma(d.x, wi, d.y * wr));
    }
    {
        half2 mate = H2_SHUF(z, 8);
        bool hi = (l & 8u) != 0u;
        half2 d = (hi ? (mate - z) : (z + mate)) * half(0.5h);
        uint idx = (l & 7u) * 4u;
        half wr = hi ? half(tw[idx]) : half(1.0h);
        half wi = hi ? half(SG < 0 ? -tw[64u + idx] : tw[64u + idx]) : half(0.0h);
        z = half2(fma(d.x, wr, -d.y * wi), fma(d.x, wi, d.y * wr));
    }
    {
        half2 mate = H2_SHUF(z, 4);
        bool hi = (l & 4u) != 0u;
        half2 d = (hi ? (mate - z) : (z + mate)) * half(0.5h);
        uint idx = (l & 3u) * 8u;
        half wr = hi ? half(tw[idx]) : half(1.0h);
        half wi = hi ? half(SG < 0 ? -tw[64u + idx] : tw[64u + idx]) : half(0.0h);
        z = half2(fma(d.x, wr, -d.y * wi), fma(d.x, wi, d.y * wr));
    }
    {
        half2 mate = H2_SHUF(z, 2);
        bool hi = (l & 2u) != 0u;
        half2 d = hi ? (mate - z) : (z + mate);
        bool rot = hi && ((l & 1u) != 0u);
        half2 r = SG < 0 ? half2(d.y, -d.x) : half2(-d.y, d.x);
        z = rot ? r : d;
    }
    {
        half2 mate = H2_SHUF(z, 1);
        bool hi = (l & 1u) != 0u;
        z = hi ? (mate - z) : (z + mate);
    }
    #undef H2_SHUF
}

struct TileDesc {
    uint utt;
    int base_t;   // start time index in flat x[c, t] for i = 0 (before subtracting pad * d)
    int t_lo;     // utterance inclusive lower bound in flat t
    int t_hi;     // utterance exclusive upper bound in flat t
    uint d;       // dilation stride (1, 3, 5)
    uint pad;     // (k - 1) / 2
    uint m_step;  // 64 - k + 1
    uint pad0;
};

struct UttRange {
    uint start0;
    uint len0;
    uint start1;
    uint len1;
    uint start2;
    uint len2;
    uint tile_lo;
    uint tile_hi;
};

struct FftParams {
    uint C;
    uint T_stride;
    uint S_active;
    uint row_stride;  // IOSurface row stride in half elements
    uint flags;       // bit0: RES, bit1: STATS, bit2: AVG3, bit3: LKS100, bit4: LKS10
    uint n_utts;
    float eps;
    uint part_stride; // explicit stride for part[c * part_stride + s] (== S_cap)
    uint H_rows;      // 1 for fft64, H for direct 2D phase-packed
    uint c_offset;    // channel stripe start offset for SLC-resident inv->finStats->fwd
};

// Full-FP32-precision (< 1.5e-7) FMA minimax sin(u)^2 + u on [-pi/2, pi/2] via pi-range reduction
// (avoids Apple GPU SFU transcendental stalls when ALU-bound).
inline float snake_fma(float u) {
    float k = rint(u * 0.31830988618379067f); // 1/pi
    float r = fma(-k, 3.1415927410125732f, u);
    float r2 = r * r;
    float p = fma(r2, fma(r2, fma(r2, fma(r2, 2.601903036e-6f, -1.980741872e-4f), 8.333025139e-3f), -1.666665668e-1f), 1.0f);
    float s = r * p;
    return fma(s, s, u);
}

// Register-resident SIMD 64-pt unitary RFFT with fused AdaIN + Snake1D prologue.
// 8 SIMD groups (256 threads) process 64 consecutive tiles (8 tiles/SIMD):
//   - 100% coalesced 128-byte time-domain half2 loads from x[c, t..t+63]
//   - Zero-shared-memory 32-pt complex FFT via simd_shuffle_xor + constant-cached twiddles
//   - 8.4 KB TG staging buffer -> 100% 128-BYTE FULL-CACHE-LINE half2 stores to ANE IOSurface zf!
// Threadgroup: (32 lanes, 8 simds, 1). Grid: (ceil(S_active/64), 1, C_chunk).
kernel void fwd64_ada_snake(
    device const half* x [[buffer(0)]],
    device const float2* ss [[buffer(1)]],
    device const TileDesc* tiles [[buffer(2)]],
    constant float* tw [[buffer(3)]],
    device half* zf [[buffer(4)]],
    constant FftParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;     // 0..31 (lane within SIMD group)
    uint sg = tid.y;    // 0..7  (SIMD group within threadgroup)
    uint sBase = tg.x * 64u;
    uint c = tg.z + p.c_offset;
    device const half* xc = x + size_t(c) * p.T_stride;
    threadgroup half sh[64][66]; // 8.4 KB: [tile_in_blk][0..31 Re, 32..63 Im]
    const uint fBin = reverse_bits(l) >> 27;
    const uint mLane = reverse_bits((32u - fBin) & 31u) >> 27;
    const float wr64 = tw[fBin], wi64 = -tw[64u + fBin];
    const bool usePoly = (p.flags & 32u) != 0u;

    for (uint sub = 0u; sub < 8u; ++sub) {
        uint lt = sg + sub * 8u;
        uint s = sBase + lt;
        if (s < p.S_active) {
            TileDesc td = tiles[s];
            float2 sc = ss[td.utt * p.C + c];
            int i0 = int(2u * l);
            int t0 = td.base_t + (i0 - int(td.pad)) * int(td.d);
            int t1 = t0 + int(td.d);
            float v0 = 0.0f, v1 = 0.0f;
            if (td.d == 1u && t0 >= td.t_lo && t1 < td.t_hi) {
                float x0, x1;
                if ((t0 & 1) == 0) {
                    half2 xh = *reinterpret_cast<device const half2*>(xc + t0);
                    x0 = float(xh.x);
                    x1 = float(xh.y);
                } else {
                    x0 = float(xc[t0]);
                    x1 = float(xc[t1]);
                }
                float u0 = fma(x0, sc.x, sc.y);
                float u1 = fma(x1, sc.x, sc.y);
                if (usePoly) {
                    v0 = snake_fma(u0);
                    v1 = snake_fma(u1);
                } else {
                    float s0 = sin(u0), s1 = sin(u1);
                    v0 = fma(s0, s0, u0);
                    v1 = fma(s1, s1, u1);
                }
            } else {
                if (t0 >= td.t_lo && t0 < td.t_hi) {
                    float u = fma(float(xc[t0]), sc.x, sc.y);
                    v0 = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
                }
                if (t1 >= td.t_lo && t1 < td.t_hi) {
                    float u = fma(float(xc[t1]), sc.x, sc.y);
                    v1 = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
                }
            }
            cpx z = cp(v0, v1);
            if ((p.flags & 64u) != 0u) {
                half2 zh = half2(half(v0), half(v1));
                fft32_simd_h2<-1>(zh, l, tw); // already scaled by 0.125!
                half2 zmh = as_type<half2>(simd_shuffle(as_type<uint>(zh), mLane));
                half re, im;
                if (fBin == 0u) {
                    re = zh.x + zh.y;
                    im = zh.x - zh.y;
                } else {
                    half er = half(0.5h) * (zh.x + zmh.x);
                    half ei = half(0.5h) * (zh.y - zmh.y);
                    half or_ = half(0.5h) * (zh.y + zmh.y);
                    half oi_ = half(0.5h) * (zmh.x - zh.x);
                    half wr = half(wr64), wi = half(wi64);
                    re = er + fma(or_, wr, -oi_ * wi);
                    im = ei + fma(or_, wi, oi_ * wr);
                }
                sh[lt][fBin] = re;
                sh[lt][32u + fBin] = im;
            } else {
                fft32_simd<-1>(z, l, tw);
                cpx zm = cp(simd_shuffle(z.r, mLane), simd_shuffle(z.i, mLane));
                float re, im;
                if (fBin == 0u) {
                    re = (z.r + z.i) * 0.125f;
                    im = (z.r - z.i) * 0.125f;
                } else {
                    float er = 0.5f * (z.r + zm.r);
                    float ei = 0.5f * (z.i - zm.i);
                    float or_ = 0.5f * (z.i + zm.i);
                    float oi_ = 0.5f * (zm.r - z.r);
                    re = (er + (or_ * wr64 - oi_ * wi64)) * 0.125f;
                    im = (ei + (or_ * wi64 + oi_ * wr64)) * 0.125f;
                }
                sh[lt][fBin] = half(re);
                sh[lt][32u + fBin] = half(im);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 100% 128-byte FULL-CACHE-LINE coalesced half2 stores: 32 lanes = 64 consecutive tiles!
    uint l2 = l * 2u;
    uint sOut = sBase + l2;
    size_t rs = p.row_stride;
    uint C = p.C;
    if (sOut + 1u < p.S_active) {
        for (uint f = sg; f < 32u; f += 8u) {
            size_t r_re = size_t(f * 2u) * C + c;
            size_t r_im = size_t(f * 2u + 1u) * C + c;
            *reinterpret_cast<device half2*>(zf + r_re * rs + sOut) = half2(sh[l2][f], sh[l2 + 1u][f]);
            *reinterpret_cast<device half2*>(zf + r_im * rs + sOut) = half2(sh[l2][32u + f], sh[l2 + 1u][32u + f]);
        }
    } else if (sOut < p.S_active) {
        for (uint f = sg; f < 32u; f += 8u) {
            size_t r_re = size_t(f * 2u) * C + c;
            size_t r_im = size_t(f * 2u + 1u) * C + c;
            zf[r_re * rs + sOut] = sh[l2][f];
            zf[r_im * rs + sOut] = sh[l2][32u + f];
        }
    }
}

// High-occupancy 32-tile variant of fwd64_ada_snake (4.2 KB TG memory -> 2x concurrent TGs/core!).
// Threadgroup: (32 lanes, 8 simds, 1). Grid: (ceil(S_active/32), 1, C_chunk).
kernel void fwd64_ada_snake_tg32(
    device const half* x [[buffer(0)]],
    device const float2* ss [[buffer(1)]],
    device const TileDesc* tiles [[buffer(2)]],
    constant float* tw [[buffer(3)]],
    device half* zf [[buffer(4)]],
    constant FftParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;
    uint sg = tid.y;
    uint sBase = tg.x * 32u;
    uint c = tg.z + p.c_offset;
    device const half* xc = x + size_t(c) * p.T_stride;
    threadgroup half sh[32][66]; // 4.2 KB TG memory!
    const uint fBin = reverse_bits(l) >> 27;
    const uint mLane = reverse_bits((32u - fBin) & 31u) >> 27;
    const float wr64 = tw[fBin], wi64 = -tw[64u + fBin];
    const bool usePoly = (p.flags & 32u) != 0u;

    for (uint sub = 0u; sub < 4u; ++sub) {
        uint lt = sg + sub * 8u;
        uint s = sBase + lt;
        if (s < p.S_active) {
            TileDesc td = tiles[s];
            float2 sc = ss[td.utt * p.C + c];
            int i0 = int(2u * l);
            int t0 = td.base_t + (i0 - int(td.pad)) * int(td.d);
            int t1 = t0 + int(td.d);
            float v0 = 0.0f, v1 = 0.0f;
            if (td.d == 1u && t0 >= td.t_lo && t1 < td.t_hi) {
                float x0, x1;
                if ((t0 & 1) == 0) {
                    half2 xh = *reinterpret_cast<device const half2*>(xc + t0);
                    x0 = float(xh.x); x1 = float(xh.y);
                } else {
                    x0 = float(xc[t0]); x1 = float(xc[t1]);
                }
                float u0 = fma(x0, sc.x, sc.y);
                float u1 = fma(x1, sc.x, sc.y);
                if (usePoly) { v0 = snake_fma(u0); v1 = snake_fma(u1); }
                else { float s0 = sin(u0), s1 = sin(u1); v0 = fma(s0, s0, u0); v1 = fma(s1, s1, u1); }
            } else {
                if (t0 >= td.t_lo && t0 < td.t_hi) {
                    float u = fma(float(xc[t0]), sc.x, sc.y);
                    v0 = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
                }
                if (t1 >= td.t_lo && t1 < td.t_hi) {
                    float u = fma(float(xc[t1]), sc.x, sc.y);
                    v1 = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
                }
            }
            cpx z = cp(v0, v1);
            if ((p.flags & 64u) != 0u) {
                half2 zh = half2(half(v0), half(v1));
                fft32_simd_h2<-1>(zh, l, tw); // already scaled by 0.125!
                half2 zmh = as_type<half2>(simd_shuffle(as_type<uint>(zh), mLane));
                half re, im;
                if (fBin == 0u) {
                    re = zh.x + zh.y;
                    im = zh.x - zh.y;
                } else {
                    half er = half(0.5h) * (zh.x + zmh.x);
                    half ei = half(0.5h) * (zh.y - zmh.y);
                    half or_ = half(0.5h) * (zh.y + zmh.y);
                    half oi_ = half(0.5h) * (zmh.x - zh.x);
                    half wr = half(wr64), wi = half(wi64);
                    re = er + fma(or_, wr, -oi_ * wi);
                    im = ei + fma(or_, wi, oi_ * wr);
                }
                sh[lt][fBin] = re;
                sh[lt][32u + fBin] = im;
            } else {
                fft32_simd<-1>(z, l, tw);
                cpx zm = cp(simd_shuffle(z.r, mLane), simd_shuffle(z.i, mLane));
                float re, im;
                if (fBin == 0u) {
                    re = (z.r + z.i) * 0.125f;
                    im = (z.r - z.i) * 0.125f;
                } else {
                    float er = 0.5f * (z.r + zm.r);
                    float ei = 0.5f * (z.i - zm.i);
                    float or_ = 0.5f * (z.i + zm.i);
                    float oi_ = 0.5f * (zm.r - z.r);
                    re = (er + (or_ * wr64 - oi_ * wi64)) * 0.125f;
                    im = (ei + (or_ * wi64 + oi_ * wr64)) * 0.125f;
                }
                sh[lt][fBin] = half(re);
                sh[lt][32u + fBin] = half(im);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sOut = sBase + l;
    size_t rs = p.row_stride;
    uint C = p.C;
    if (sOut < p.S_active) {
        for (uint f = sg; f < 32u; f += 8u) {
            zf[(size_t(f * 2u) * C + c) * rs + sOut] = sh[l][f];
            zf[(size_t(f * 2u + 1u) * C + c) * rs + sOut] = sh[l][32u + f];
        }
    }
}

// Register-resident SIMD 64-pt unitary IRFFT with fused bias + residual + Chan tile stats.
// 8 SIMD groups (256 threads) process 64 consecutive tiles:
//   - 100% 128-BYTE FULL-CACHE-LINE coalesced half2 loads from ANE IOSurface yf into 8.4 KB staging buffer
//   - Zero-shared-memory 32-pt IFFT via simd_shuffle_xor + linear-order half2 coalesced time-domain stores!
// Threadgroup: (32 lanes, 8 simds, 1). Grid: (ceil(S_active/64), 1, C_chunk).
kernel void inv64_epilogue(
    device const half* yf [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const half* res [[buffer(2)]],
    device const half* acc0 [[buffer(3)]],
    device const half* acc1 [[buffer(4)]],
    device const TileDesc* tiles [[buffer(5)]],
    constant float* tw [[buffer(6)]],
    device half* y [[buffer(7)]],
    device float4* part [[buffer(8)]],
    constant FftParams& p [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;
    uint sg = tid.y;
    uint sBase = tg.x * 64u;
    uint c = tg.z + p.c_offset;
    threadgroup half sh[64][66];

    // 100% 128-byte FULL-CACHE-LINE coalesced half2 loads from ANE IOSurface!
    uint l2 = l * 2u;
    uint sIn = sBase + l2;
    size_t rs = p.row_stride;
    uint C = p.C;
    if (sIn + 1u < p.S_active) {
        for (uint f = sg; f < 32u; f += 8u) {
            half2 vre = *reinterpret_cast<device const half2*>(yf + size_t(f * 2u * C + c) * rs + sIn);
            half2 vim = *reinterpret_cast<device const half2*>(yf + size_t((f * 2u + 1u) * C + c) * rs + sIn);
            sh[l2][f] = vre.x;
            sh[l2 + 1u][f] = vre.y;
            sh[l2][32u + f] = vim.x;
            sh[l2 + 1u][32u + f] = vim.y;
        }
    } else if (sIn < p.S_active) {
        for (uint f = sg; f < 32u; f += 8u) {
            sh[l2][f] = yf[size_t(f * 2u * C + c) * rs + sIn];
            sh[l2][32u + f] = yf[size_t((f * 2u + 1u) * C + c) * rs + sIn];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool doRes = (p.flags & 1u) != 0u;
    bool doStats = (p.flags & 2u) != 0u;
    bool doAvg3 = (p.flags & 4u) != 0u;
    float lkSlope = (p.flags & 8u) ? 0.1f : ((p.flags & 16u) ? 0.01f : 0.0f);
    float bv = bias[c];
    size_t cOff = size_t(c) * p.T_stride;
    const uint mLane = (32u - l) & 31u;
    const uint brevL = reverse_bits(l) >> 27;
    const float wr64 = tw[l], wi64 = tw[64u + l]; // conj(W64^l) = cos + i*sin

    for (uint sub = 0u; sub < 8u; ++sub) {
        uint lt = sg + sub * 8u;
        uint s = sBase + lt;
        if (s >= p.S_active) continue;

        float zr, zi;
        if ((p.flags & 64u) != 0u) {
            half2 xh = half2(sh[lt][l], sh[lt][32u + l]);
            half2 xmh = as_type<half2>(simd_shuffle(as_type<uint>(xh), mLane));
            half2 zh;
            if (l == 0u) {
                zh = half2(half(0.5h) * (xh.x + xh.y), half(0.5h) * (xh.x - xh.y));
            } else {
                half er = half(0.5h) * (xh.x + xmh.x);
                half ei = half(0.5h) * (xh.y - xmh.y);
                half dr = half(0.5h) * (xh.x - xmh.x);
                half di = half(0.5h) * (xh.y + xmh.y);
                half wr = half(wr64), wi = half(wi64);
                half or_ = fma(dr, wr, -di * wi);
                half oi_ = fma(dr, wi, di * wr);
                zh = half2(er - oi_, ei + or_);
            }
            fft32_simd_h2<1>(zh, l, tw); // scaled by 0.125 -> multiply by 2.0 to match 0.25!
            half2 zlin = as_type<half2>(simd_shuffle(as_type<uint>(zh), brevL));
            zr = float(zlin.x) * 8.0f; // inv64 multiplies by 0.25 below -> 8.0 * 0.25 = 2.0!
            zi = float(zlin.y) * 8.0f;
        } else {
            float xr = float(sh[lt][l]);
            float xi = float(sh[lt][32u + l]);
            float xmr = simd_shuffle(xr, mLane);
            float xmi = simd_shuffle(xi, mLane);
            cpx z;
            if (l == 0u) {
                z = cp(0.5f * (xr + xi), 0.5f * (xr - xi));
            } else {
                float er = 0.5f * (xr + xmr);
                float ei = 0.5f * (xi - xmi);
                float dr = 0.5f * (xr - xmr);
                float di = 0.5f * (xi + xmi);
                float or_ = dr * wr64 - di * wi64;
                float oi_ = dr * wi64 + di * wr64;
                z = cp(er - oi_, ei + or_);
            }
            fft32_simd<1>(z, l, tw);
            zr = simd_shuffle(z.r, brevL);
            zi = simd_shuffle(z.i, brevL);
        }

        TileDesc td = tiles[s];
        uint i0 = 2u * l;
        uint i1 = i0 + 1u;
        int t0 = td.base_t + int(i0 * td.d);
        int t1 = t0 + int(td.d);
        bool ok0 = (i0 < td.m_step) && (t0 >= td.t_lo) && (t0 < td.t_hi);
        bool ok1 = (i1 < td.m_step) && (t1 >= td.t_lo) && (t1 < td.t_hi);

        float v0 = 0.0f, v1 = 0.0f;
        if (td.d == 1u && ok0 && ok1 && ((t0 & 1) == 0)) {
            v0 = zr * 0.25f + bv;
            v1 = zi * 0.25f + bv;
            if (doRes) {
                half2 rh = *reinterpret_cast<device const half2*>(res + cOff + t0);
                v0 += float(rh.x);
                v1 += float(rh.y);
            }
            if (doAvg3) {
                half2 ah0 = *reinterpret_cast<device const half2*>(acc0 + cOff + t0);
                half2 ah1 = *reinterpret_cast<device const half2*>(acc1 + cOff + t0);
                v0 = ((float(ah0.x) + float(ah1.x)) + v0) * (1.0f / 3.0f);
                v1 = ((float(ah0.y) + float(ah1.y)) + v1) * (1.0f / 3.0f);
                if (lkSlope > 0.0f) {
                    v0 = max(v0, v0 * lkSlope);
                    v1 = max(v1, v1 * lkSlope);
                }
            }
            half2 oh = half2(half(v0), half(v1));
            *reinterpret_cast<device half2*>(y + cOff + t0) = oh;
            v0 = float(oh.x);
            v1 = float(oh.y);
        } else {
            if (ok0) {
                v0 = zr * 0.25f + bv;
                if (doRes) v0 += float(res[cOff + t0]);
                if (doAvg3) {
                    v0 = ((float(acc0[cOff + t0]) + float(acc1[cOff + t0])) + v0) * (1.0f / 3.0f);
                    if (lkSlope > 0.0f) v0 = max(v0, v0 * lkSlope);
                }
                half h0 = half(v0);
                y[cOff + t0] = h0;
                v0 = float(h0);
            }
            if (ok1) {
                v1 = zi * 0.25f + bv;
                if (doRes) v1 += float(res[cOff + t1]);
                if (doAvg3) {
                    v1 = ((float(acc0[cOff + t1]) + float(acc1[cOff + t1])) + v1) * (1.0f / 3.0f);
                    if (lkSlope > 0.0f) v1 = max(v1, v1 * lkSlope);
                }
                half h1 = half(v1);
                y[cOff + t1] = h1;
                v1 = float(h1);
            }
        }

        if (doStats) {
            float cnt = float(ok0) + float(ok1);
            float sm = (ok0 ? v0 : 0.0f) + (ok1 ? v1 : 0.0f);
            float totCnt = simd_sum(cnt);
            float mean = (totCnt > 0.0f) ? (simd_sum(sm) / totCnt) : 0.0f;
            float d0 = ok0 ? (v0 - mean) : 0.0f;
            float d1 = ok1 ? (v1 - mean) : 0.0f;
            float m2 = simd_sum(fma(d0, d0, d1 * d1));
            if (l == 0u) {
                part[size_t(c) * p.part_stride + s] = float4(mean, m2, totCnt, 0.0f);
            }
        }
    }
}

// High-occupancy 32-tile variant of inv64_epilogue (4.2 KB TG memory!).
// Threadgroup: (32 lanes, 8 simds, 1). Grid: (ceil(S_active/32), 1, C_chunk).
kernel void inv64_epilogue_tg32(
    device const half* yf [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const half* res [[buffer(2)]],
    device const half* acc0 [[buffer(3)]],
    device const half* acc1 [[buffer(4)]],
    device const TileDesc* tiles [[buffer(5)]],
    constant float* tw [[buffer(6)]],
    device half* y [[buffer(7)]],
    device float4* part [[buffer(8)]],
    constant FftParams& p [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;
    uint sg = tid.y;
    uint sBase = tg.x * 32u;
    uint c = tg.z + p.c_offset;
    threadgroup half sh[32][66];

    uint sIn = sBase + l;
    size_t rs = p.row_stride;
    uint C = p.C;
    if (sIn < p.S_active) {
        for (uint f = sg; f < 32u; f += 8u) {
            sh[l][f] = yf[(size_t(f * 2u) * C + c) * rs + sIn];
            sh[l][32u + f] = yf[(size_t(f * 2u + 1u) * C + c) * rs + sIn];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool doRes = (p.flags & 1u) != 0u;
    bool doStats = (p.flags & 2u) != 0u;
    bool doAvg3 = (p.flags & 4u) != 0u;
    float lkSlope = (p.flags & 8u) ? 0.1f : ((p.flags & 16u) ? 0.01f : 0.0f);
    float bv = bias[c];
    size_t cOff = size_t(c) * p.T_stride;
    const uint mLane = (32u - l) & 31u;
    const uint brevL = reverse_bits(l) >> 27;
    const float wr64 = tw[l], wi64 = tw[64u + l];

    for (uint sub = 0u; sub < 4u; ++sub) {
        uint lt = sg + sub * 8u;
        uint s = sBase + lt;
        if (s >= p.S_active) continue;

        float xr = float(sh[lt][l]);
        float xi = float(sh[lt][32u + l]);
        float xmr = simd_shuffle(xr, mLane);
        float xmi = simd_shuffle(xi, mLane);
        cpx z;
        if (l == 0u) {
            z = cp(0.5f * (xr + xi), 0.5f * (xr - xi));
        } else {
            float er = 0.5f * (xr + xmr);
            float ei = 0.5f * (xi - xmi);
            float dr = 0.5f * (xr - xmr);
            float di = 0.5f * (xi + xmi);
            float or_ = dr * wr64 - di * wi64;
            float oi_ = dr * wi64 + di * wr64;
            z = cp(er - oi_, ei + or_);
        }
        fft32_simd<1>(z, l, tw);
        float zr = simd_shuffle(z.r, brevL);
        float zi = simd_shuffle(z.i, brevL);

        TileDesc td = tiles[s];
        uint i0 = 2u * l;
        uint i1 = i0 + 1u;
        int t0 = td.base_t + int(i0 * td.d);
        int t1 = t0 + int(td.d);
        bool ok0 = (i0 < td.m_step) && (t0 >= td.t_lo) && (t0 < td.t_hi);
        bool ok1 = (i1 < td.m_step) && (t1 >= td.t_lo) && (t1 < td.t_hi);

        float v0 = 0.0f, v1 = 0.0f;
        if (td.d == 1u && ok0 && ok1 && ((t0 & 1) == 0)) {
            v0 = zr * 0.25f + bv;
            v1 = zi * 0.25f + bv;
            if (doRes) {
                half2 rh = *reinterpret_cast<device const half2*>(res + cOff + t0);
                v0 += float(rh.x);
                v1 += float(rh.y);
            }
            if (doAvg3) {
                half2 ah0 = *reinterpret_cast<device const half2*>(acc0 + cOff + t0);
                half2 ah1 = *reinterpret_cast<device const half2*>(acc1 + cOff + t0);
                v0 = ((float(ah0.x) + float(ah1.x)) + v0) * (1.0f / 3.0f);
                v1 = ((float(ah0.y) + float(ah1.y)) + v1) * (1.0f / 3.0f);
                if (lkSlope > 0.0f) {
                    v0 = max(v0, v0 * lkSlope);
                    v1 = max(v1, v1 * lkSlope);
                }
            }
            half2 oh = half2(half(v0), half(v1));
            *reinterpret_cast<device half2*>(y + cOff + t0) = oh;
            v0 = float(oh.x);
            v1 = float(oh.y);
        } else {
            if (ok0) {
                v0 = zr * 0.25f + bv;
                if (doRes) v0 += float(res[cOff + t0]);
                if (doAvg3) {
                    v0 = ((float(acc0[cOff + t0]) + float(acc1[cOff + t0])) + v0) * (1.0f / 3.0f);
                    if (lkSlope > 0.0f) v0 = max(v0, v0 * lkSlope);
                }
                half h0 = half(v0);
                y[cOff + t0] = h0;
                v0 = float(h0);
            }
            if (ok1) {
                v1 = zi * 0.25f + bv;
                if (doRes) v1 += float(res[cOff + t1]);
                if (doAvg3) {
                    v1 = ((float(acc0[cOff + t1]) + float(acc1[cOff + t1])) + v1) * (1.0f / 3.0f);
                    if (lkSlope > 0.0f) v1 = max(v1, v1 * lkSlope);
                }
                half h1 = half(v1);
                y[cOff + t1] = h1;
                v1 = float(h1);
            }
        }

        if (doStats) {
            float cnt = float(ok0) + float(ok1);
            float sm = (ok0 ? v0 : 0.0f) + (ok1 ? v1 : 0.0f);
            float totCnt = simd_sum(cnt);
            float mean = (totCnt > 0.0f) ? (simd_sum(sm) / totCnt) : 0.0f;
            float d0 = ok0 ? (v0 - mean) : 0.0f;
            float d1 = ok1 ? (v1 - mean) : 0.0f;
            float m2 = simd_sum(fma(d0, d0, d1 * d1));
            if (l == 0u) {
                part[size_t(c) * p.part_stride + s] = float4(mean, m2, totCnt, 0.0f);
            }
        }
    }
}

// Direct 1D-as-2D phase-packed AdaIN + Snake1D prologue (ZERO FFT!), with optional SmoothQuant scale.
// 1 SIMD group (32 lanes) handles one 64-output DirectTile; 8 SIMD groups/TG.
// Threadgroup: (32, 8, 1). Grid: (ceil(S_active/8), 1, C).
kernel void fwd_direct_ada_snake(
    device const half* x [[buffer(0)]],
    device const float2* ss [[buffer(1)]],
    device const TileDesc* tiles [[buffer(2)]],
    device half* zf [[buffer(3)]],
    constant FftParams& p [[buffer(4)]],
    device const float* invSmooth [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;
    uint sg = tid.y;
    uint s = tg.x * 8u + sg;
    uint c = tg.z + p.c_offset;
    if (s >= p.S_active || c >= p.C) return;

    TileDesc td = tiles[s];
    uint col_valid = td.pad0 & 0xFFFFu;
    uint row = (td.pad0 >> 16) & 0x3FFFu;
    bool is_first = (td.pad0 & 0x40000000u) != 0u;
    bool is_last = (td.pad0 & 0x80000000u) != 0u;
    bool usePoly = (p.flags & 32u) != 0u;

    float2 sc = ss[td.utt * p.C + c];
    float invS = invSmooth[c];
    device const half* xc = x + size_t(c) * p.T_stride;
    device half* dst = zf + (size_t(c) * p.H_rows + row) * p.row_stride;

    uint i0 = 2u * l;
    uint i1 = i0 + 1u;
    if (i1 < td.m_step) {
        int t0 = td.base_t + int(i0 * td.d);
        int t1 = t0 + int(td.d);
        half h0 = half(0.0h), h1 = half(0.0h);
        if (td.d == 1u && t0 >= td.t_lo && t1 < td.t_hi) {
            float x0, x1;
            if ((t0 & 1) == 0) {
                half2 xh = *reinterpret_cast<device const half2*>(xc + t0);
                x0 = float(xh.x); x1 = float(xh.y);
            } else {
                x0 = float(xc[t0]); x1 = float(xc[t1]);
            }
            float u0 = fma(x0, sc.x, sc.y);
            float u1 = fma(x1, sc.x, sc.y);
            float v0 = usePoly ? snake_fma(u0) : fma(sin(u0), sin(u0), u0);
            float v1 = usePoly ? snake_fma(u1) : fma(sin(u1), sin(u1), u1);
            h0 = half(v0 * invS);
            h1 = half(v1 * invS);
        } else {
            if (t0 >= td.t_lo && t0 < td.t_hi) {
                float u = fma(float(xc[t0]), sc.x, sc.y);
                float v = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
                h0 = half(v * invS);
            }
            if (t1 >= td.t_lo && t1 < td.t_hi) {
                float u = fma(float(xc[t1]), sc.x, sc.y);
                float v = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
                h1 = half(v * invS);
            }
        }
        *reinterpret_cast<device half2*>(dst + col_valid + i0) = half2(h0, h1);
    } else if (i0 < td.m_step) {
        int t0 = td.base_t + int(i0 * td.d);
        half h0 = half(0.0h);
        if (t0 >= td.t_lo && t0 < td.t_hi) {
            float u = fma(float(xc[t0]), sc.x, sc.y);
            float v = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
            h0 = half(v * invS);
        }
        dst[col_valid + i0] = h0;
    }

    if (is_first && l < td.pad) {
        int off = int(l) - int(td.pad);
        int th = td.base_t + off * int(td.d);
        half hv = half(0.0h);
        if (th >= td.t_lo && th < td.t_hi) {
            float u = fma(float(xc[th]), sc.x, sc.y);
            float v = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
            hv = half(v * invS);
        }
        dst[int(col_valid) + off] = hv;
    }
    if (is_last && l < td.pad) {
        int off = int(td.m_step + l);
        int th = td.base_t + off * int(td.d);
        half hv = half(0.0h);
        if (th >= td.t_lo && th < td.t_hi) {
            float u = fma(float(xc[th]), sc.x, sc.y);
            float v = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
            hv = half(v * invS);
        }
        dst[int(col_valid) + off] = hv;
    }
}

// Direct 1D-as-2D epilogue: bias + residual + optional MRF avg3 + Chan tile stats (ZERO IFFT!).
// Threadgroup: (32, 8, 1). Grid: (ceil(S_active/8), 1, C).
kernel void inv_direct_epilogue(
    device const half* yf [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const half* res [[buffer(2)]],
    device const half* acc0 [[buffer(3)]],
    device const half* acc1 [[buffer(4)]],
    device const TileDesc* tiles [[buffer(5)]],
    device half* y [[buffer(6)]],
    device float4* part [[buffer(7)]],
    constant FftParams& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;
    uint sg = tid.y;
    uint s = tg.x * 8u + sg;
    uint c = tg.z + p.c_offset;
    if (s >= p.S_active || c >= p.C) return;

    TileDesc td = tiles[s];
    uint col_valid = td.pad0 & 0xFFFFu;
    uint row = (td.pad0 >> 16) & 0x3FFFu;
    device const half* src = yf + (size_t(c) * p.H_rows + row) * p.row_stride + col_valid;

    bool doRes = (p.flags & 1u) != 0u;
    bool doStats = (p.flags & 2u) != 0u;
    bool doAvg3 = (p.flags & 4u) != 0u;
    float lkSlope = (p.flags & 8u) ? 0.1f : ((p.flags & 16u) ? 0.01f : 0.0f);
    float bv = bias[c];
    size_t cOff = size_t(c) * p.T_stride;

    uint i0 = 2u * l;
    uint i1 = i0 + 1u;
    int t0 = td.base_t + int(i0 * td.d);
    int t1 = t0 + int(td.d);
    bool ok0 = (i0 < td.m_step) && (t0 >= td.t_lo) && (t0 < td.t_hi);
    bool ok1 = (i1 < td.m_step) && (t1 >= td.t_lo) && (t1 < td.t_hi);

    float v0 = 0.0f, v1 = 0.0f;
    if (i1 < td.m_step) {
        half2 vh = *reinterpret_cast<device const half2*>(src + i0);
        if (ok0) v0 = float(vh.x) + bv;
        if (ok1) v1 = float(vh.y) + bv;
    } else if (ok0) {
        v0 = float(src[i0]) + bv;
    }

    if (td.d == 1u && ok0 && ok1 && ((t0 & 1) == 0)) {
        if (doRes) {
            half2 rh = *reinterpret_cast<device const half2*>(res + cOff + t0);
            v0 += float(rh.x);
            v1 += float(rh.y);
        }
        if (doAvg3) {
            half2 ah0 = *reinterpret_cast<device const half2*>(acc0 + cOff + t0);
            half2 ah1 = *reinterpret_cast<device const half2*>(acc1 + cOff + t0);
            v0 = ((float(ah0.x) + float(ah1.x)) + v0) * (1.0f / 3.0f);
            v1 = ((float(ah0.y) + float(ah1.y)) + v1) * (1.0f / 3.0f);
            if (lkSlope > 0.0f) {
                v0 = max(v0, v0 * lkSlope);
                v1 = max(v1, v1 * lkSlope);
            }
        }
        half2 oh = half2(half(v0), half(v1));
        *reinterpret_cast<device half2*>(y + cOff + t0) = oh;
        v0 = float(oh.x);
        v1 = float(oh.y);
    } else {
        if (ok0) {
            if (doRes) v0 += float(res[cOff + t0]);
            if (doAvg3) {
                v0 = ((float(acc0[cOff + t0]) + float(acc1[cOff + t0])) + v0) * (1.0f / 3.0f);
                if (lkSlope > 0.0f) v0 = max(v0, v0 * lkSlope);
            }
            half h0 = half(v0);
            y[cOff + t0] = h0;
            v0 = float(h0);
        }
        if (ok1) {
            if (doRes) v1 += float(res[cOff + t1]);
            if (doAvg3) {
                v1 = ((float(acc0[cOff + t1]) + float(acc1[cOff + t1])) + v1) * (1.0f / 3.0f);
                if (lkSlope > 0.0f) v1 = max(v1, v1 * lkSlope);
            }
            half h1 = half(v1);
            y[cOff + t1] = h1;
            v1 = float(h1);
        }
    }

    if (doStats) {
        float cnt = float(ok0) + float(ok1);
        float sm = (ok0 ? v0 : 0.0f) + (ok1 ? v1 : 0.0f);
        float totCnt = simd_sum(cnt);
        float mean = (totCnt > 0.0f) ? (simd_sum(sm) / totCnt) : 0.0f;
        float d0 = ok0 ? (v0 - mean) : 0.0f;
        float d1 = ok1 ? (v1 - mean) : 0.0f;
        float m2 = simd_sum(fma(d0, d0, d1 * d1));
        if (l == 0u) {
            part[size_t(c) * p.part_stride + s] = float4(mean, m2, totCnt, 0.0f);
        }
    }
}

// Direct c1->c2 (d=1, k=3) NO-hMid bypass Pass 1: compute exact Chan tile stats directly from
// ANE specOut using float(half(raw + bias)) with ZERO DRAM write to hMid!
kernel void inv_direct_stats_only(
    device const half* yf [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const TileDesc* tiles [[buffer(2)]],
    device float4* part [[buffer(3)]],
    constant FftParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;
    uint sg = tid.y;
    uint s = tg.x * 8u + sg;
    uint c = tg.z + p.c_offset;
    if (s >= p.S_active || c >= p.C) return;

    TileDesc td = tiles[s];
    uint col_valid = td.pad0 & 0xFFFFu;
    uint row = (td.pad0 >> 16) & 0x3FFFu;
    device const half* src = yf + (size_t(c) * p.H_rows + row) * p.row_stride + col_valid;

    float bv = bias[c];
    uint i0 = 2u * l;
    uint i1 = i0 + 1u;
    bool ok0 = (i0 < td.m_step);
    bool ok1 = (i1 < td.m_step);
    float v0 = 0.0f, v1 = 0.0f;
    if (ok1) {
        half2 vh = *reinterpret_cast<device const half2*>(src + i0);
        v0 = float(half(float(vh.x) + bv));
        v1 = float(half(float(vh.y) + bv));
    } else if (ok0) {
        v0 = float(half(float(src[i0]) + bv));
    }
    float cnt = float(ok0) + float(ok1);
    float sm = (ok0 ? v0 : 0.0f) + (ok1 ? v1 : 0.0f);
    float totCnt = simd_sum(cnt);
    float mean = (totCnt > 0.0f) ? (simd_sum(sm) / totCnt) : 0.0f;
    float d0 = ok0 ? (v0 - mean) : 0.0f;
    float d1 = ok1 ? (v1 - mean) : 0.0f;
    float m2 = simd_sum(fma(d0, d0, d1 * d1));
    if (l == 0u) {
        part[size_t(c) * p.part_stride + s] = float4(mean, m2, totCnt, 0.0f);
    }
}

// Direct c1->c2 (d=1, k=3) NO-hMid bypass Pass 3: read directly from ANE specOut, apply
// float(half(raw + bias)) -> AdaIN -> Snake -> invSmooth, and write specIn with exact
// row-wrap halos reconstructed from neighboring tiles' valid outputs (zero at utterance bounds).
kernel void fwd_direct_from_spec(
    device const half* yf [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float2* ss [[buffer(2)]],
    device const TileDesc* tiles [[buffer(3)]],
    device half* zf [[buffer(4)]],
    constant FftParams& p [[buffer(5)]],
    device const float* invSmooth [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;
    uint sg = tid.y;
    uint s = tg.x * 8u + sg;
    uint c = tg.z + p.c_offset;
    if (s >= p.S_active || c >= p.C) return;

    TileDesc td = tiles[s];
    uint col_valid = td.pad0 & 0xFFFFu;
    uint row = (td.pad0 >> 16) & 0x3FFFu;
    bool is_first = (td.pad0 & 0x40000000u) != 0u;
    bool is_last = (td.pad0 & 0x80000000u) != 0u;
    bool usePoly = (p.flags & 32u) != 0u;

    float bv = bias[c];
    float2 sc = ss[td.utt * p.C + c];
    float invS = invSmooth[c];
    // Note: p.row_stride is zf (specIn) row stride, p.T_stride carries yf (specOut) row stride!
    size_t inRs = p.T_stride;
    size_t outRs = p.row_stride;
    device const half* src = yf + (size_t(c) * p.H_rows + row) * inRs + col_valid;
    device half* dst = zf + (size_t(c) * p.H_rows + row) * outRs;

    uint i0 = 2u * l;
    uint i1 = i0 + 1u;
    if (i1 < td.m_step) {
        half2 vh = *reinterpret_cast<device const half2*>(src + i0);
        float x0 = float(half(float(vh.x) + bv));
        float x1 = float(half(float(vh.y) + bv));
        float u0 = fma(x0, sc.x, sc.y);
        float u1 = fma(x1, sc.x, sc.y);
        float v0 = usePoly ? snake_fma(u0) : fma(sin(u0), sin(u0), u0);
        float v1 = usePoly ? snake_fma(u1) : fma(sin(u1), sin(u1), u1);
        *reinterpret_cast<device half2*>(dst + col_valid + i0) = half2(half(v0 * invS), half(v1 * invS));
    } else if (i0 < td.m_step) {
        float x0 = float(half(float(src[i0]) + bv));
        float u0 = fma(x0, sc.x, sc.y);
        float v0 = usePoly ? snake_fma(u0) : fma(sin(u0), sin(u0), u0);
        dst[col_valid + i0] = half(v0 * invS);
    }

    // Exact 1-sample (k=3, pad=1) wrap halo from adjacent valid tile in same utterance (0 at utt edges).
    if (is_first && l == 0u && td.pad == 1u) {
        half hv = half(0.0h);
        if (s > 0u) {
            TileDesc prev = tiles[s - 1u];
            if (prev.utt == td.utt && prev.m_step > 0u) {
                uint pCol = prev.pad0 & 0xFFFFu;
                uint pRow = (prev.pad0 >> 16) & 0x3FFFu;
                float xr = float(half(float(yf[(size_t(c) * p.H_rows + pRow) * inRs + pCol + prev.m_step - 1u]) + bv));
                float u = fma(xr, sc.x, sc.y);
                float v = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
                hv = half(v * invS);
            }
        }
        dst[int(col_valid) - 1] = hv;
    }
    if (is_last && l == 0u && td.pad == 1u) {
        half hv = half(0.0h);
        if (s + 1u < p.S_active) {
            TileDesc nxt = tiles[s + 1u];
            if (nxt.utt == td.utt && nxt.m_step > 0u) {
                uint nCol = nxt.pad0 & 0xFFFFu;
                uint nRow = (nxt.pad0 >> 16) & 0x3FFFu;
                float xr = float(half(float(yf[(size_t(c) * p.H_rows + nRow) * inRs + nCol]) + bv));
                float u = fma(xr, sc.x, sc.y);
                float v = usePoly ? snake_fma(u) : fma(sin(u), sin(u), u);
                hv = half(v * invS);
            }
        }
        dst[col_valid + td.m_step] = hv;
    }
}

// Merge per-tile Chan statistics into per-(utterance, channel) AdaIN (scale, shift).
// Threadgroup: (32, 1, 1). Grid: (C, n_utts, 1).
kernel void finalize_tile_stats(
    device const float4* part [[buffer(0)]],
    device const float2* gb [[buffer(1)]],
    device const UttRange* utts [[buffer(2)]],
    device float2* ss [[buffer(3)]],
    constant FftParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tg.x + p.c_offset;
    uint u = tg.y;
    if (c >= p.C || u >= p.n_utts) return;
    uint lo = utts[u].tile_lo;
    uint hi = utts[u].tile_hi;
    device const float4* pc = part + size_t(c) * p.part_stride;

    float na = 0.0f, ma = 0.0f, qa = 0.0f;
    for (uint s = lo + tid; s < hi; s += 32u) {
        float4 v = pc[s];
        float nb = v.z;
        if (nb == 0.0f) continue;
        float nab = na + nb;
        float dl = v.x - ma;
        ma = ma + dl * (nb / nab);
        qa = qa + v.y + dl * dl * (na * nb / nab);
        na = nab;
    }
    // SIMD tree merge of (na, ma, qa) across 32 lanes
    for (ushort off = 16; off > 0; off >>= 1) {
        float nb = simd_shuffle_down(na, off);
        float mb = simd_shuffle_down(ma, off);
        float qb = simd_shuffle_down(qa, off);
        if (nb > 0.0f) {
            float nab = na + nb;
            float dl = mb - ma;
            ma = ma + dl * (nb / nab);
            qa = qa + qb + dl * dl * (na * nb / nab);
            na = nab;
        }
    }
    if (tid == 0) {
        float var = (na > 0.0f) ? max(qa / na, 0.0f) : 0.0f;
        float2 g = gb[u * p.C + c];
        float scale = g.x * rsqrt(var + p.eps);
        ss[u * p.C + c] = float2(scale, g.y - ma * scale);
    }
}

// Compute initial per-(utterance, channel) AdaIN (scale, shift) directly from flat time-domain x[c, t].
// Threadgroup: (256, 1, 1). Grid: (C, n_utts, 1).
kernel void initial_stats(
    device const half* x [[buffer(0)]],
    device const float2* gb [[buffer(1)]],
    device const UttRange* utts [[buffer(2)]],
    device float2* ss [[buffer(3)]],
    constant FftParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tg.x + p.c_offset;
    uint u = tg.y;
    if (c >= p.C || u >= p.n_utts) return;
    // flags bit0 selects stage (0 -> start1/len1, 1 -> start2/len2)
    uint t0 = (p.flags & 1u) ? utts[u].start2 : utts[u].start1;
    uint len = (p.flags & 1u) ? utts[u].len2 : utts[u].len1;
    device const half* xc = x + size_t(c) * p.T_stride + t0;

    float k = (len > 0u) ? float(xc[0]) : 0.0f;
    float sm = 0.0f, sq = 0.0f;
    for (uint t = tid; t < len; t += 256u) {
        float v = float(xc[t]) - k;
        sm += v;
        sq = fma(v, v, sq);
    }
    float2 acc = simd_sum(float2(sm, sq));
    threadgroup float2 sh[8];
    if (simd_is_first()) sh[tid / 32u] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 tot = float2(0.0f, 0.0f);
        for (int i = 0; i < 8; ++i) tot += sh[i];
        float cnt = max(float(len), 1.0f);
        float mr = tot.x / cnt;
        float var = max(tot.y / cnt - mr * mr, 0.0f);
        float2 g = gb[u * p.C + c];
        float scale = g.x * rsqrt(var + p.eps);
        ss[u * p.C + c] = float2(scale, g.y - (mr + k) * scale);
    }
}

// Compute shared initial per-(utterance, channel) moments ONCE for all 3 MRF branches (3x less DRAM reads!).
// Threadgroup: (256, 1, 1). Grid: (C, n_utts, 1).
struct InitStats3Params {
    uint C;
    uint T_stride;
    uint flags; // bit0: stage (0 -> start1/len1, 1 -> start2/len2)
    uint n_utts;
    float eps0;
    float eps1;
    float eps2;
    uint pad0;
};
kernel void initial_stats_3way(
    device const half* x [[buffer(0)]],
    device const float2* gb0 [[buffer(1)]],
    device const float2* gb1 [[buffer(2)]],
    device const float2* gb2 [[buffer(3)]],
    device const UttRange* utts [[buffer(4)]],
    device float2* ss0 [[buffer(5)]],
    device float2* ss1 [[buffer(6)]],
    device float2* ss2 [[buffer(7)]],
    constant InitStats3Params& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tg.x;
    uint u = tg.y;
    if (c >= p.C || u >= p.n_utts) return;
    uint t0 = (p.flags & 1u) ? utts[u].start2 : utts[u].start1;
    uint len = (p.flags & 1u) ? utts[u].len2 : utts[u].len1;
    device const half* xc = x + size_t(c) * p.T_stride + t0;

    float k = (len > 0u) ? float(xc[0]) : 0.0f;
    float sm = 0.0f, sq = 0.0f;
    for (uint t = tid; t < len; t += 256u) {
        float v = float(xc[t]) - k;
        sm += v;
        sq = fma(v, v, sq);
    }
    float2 acc = simd_sum(float2(sm, sq));
    threadgroup float2 sh[8];
    if (simd_is_first()) sh[tid / 32u] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 tot = float2(0.0f, 0.0f);
        for (int i = 0; i < 8; ++i) tot += sh[i];
        float cnt = max(float(len), 1.0f);
        float mr = tot.x / cnt;
        float var = max(tot.y / cnt - mr * mr, 0.0f);
        float mean = mr + k;
        uint idx = u * p.C + c;
        float2 g0 = gb0[idx]; float s0 = g0.x * rsqrt(var + p.eps0); ss0[idx] = float2(s0, g0.y - mean * s0);
        float2 g1 = gb1[idx]; float s1 = g1.x * rsqrt(var + p.eps1); ss1[idx] = float2(s1, g1.y - mean * s1);
        float2 g2 = gb2[idx]; float s2 = g2.x * rsqrt(var + p.eps2); ss2[idx] = float2(s2, g2.y - mean * s2);
    }
}

// Transpose + optional LeakyReLU(0.1): x_cf[C, T] (half) -> x_nlc[T, C] (half) for MPSMatrixMultiplication.
kernel void cf_to_nlc_lrelu(
    device const half* x [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // C, T_active, T_stride, apply_lrelu
    uint2 gid [[thread_position_in_grid]]
) {
    uint t = gid.x, c = gid.y;
    if (t >= dims.y || c >= dims.x) return;
    float v = float(x[size_t(c) * dims.z + t]);
    if (dims.w) v = max(v, v * 0.1f);
    out[size_t(t) * dims.x + c] = half(v);
}

// Fused avg3(mrf0[0..2]) + LeakyReLU(0.1) -> polyphase ANE ups1 input [1, 256, H_u1, W_u1]
// Linearly packs each utterance (len1 + 1 cols, last col = 0) with exact 1-col left halo at col 0.
// Threadgroup: (32, 8, 1). Grid: (ceil((maxLen1 + 1)/32), 256/8, n_utts).
kernel void avg3_lrelu_to_ups1(
    device const half* a0 [[buffer(0)]],
    device const half* a1 [[buffer(1)]],
    device const half* a2 [[buffer(2)]],
    device const UttRange* utts [[buffer(3)]],
    device half* upsIn [[buffer(4)]],
    constant uint4& dims [[buffer(5)]], // H_u1, W_u1, T1_stride, inRowStride
    uint3 gid [[thread_position_in_grid]]
) {
    uint q = gid.x;
    uint c = gid.y;
    uint u = gid.z;
    if (c >= 256u) return;
    UttRange ur = utts[u];
    if (q > ur.len1) return;
    uint H_u1 = dims.x, W_u1 = dims.y, T1_s = dims.z, rs = dims.w;
    uint W_core = W_u1 - 2u;
    uint u_off = ur.start1 + u;
    uint lin = u_off + q;
    uint row = lin / W_core;
    uint col = 1u + (lin % W_core);
    size_t cOff = size_t(c) * T1_s + ur.start1;
    half v = half(0.0h);
    if (q < ur.len1) {
        float avg = (float(a0[cOff + q]) + float(a1[cOff + q]) + float(a2[cOff + q])) * (1.0f / 3.0f);
        v = half(max(avg, avg * 0.1f));
    }
    upsIn[(size_t(c) * H_u1 + row) * rs + col] = v;
    if (col == 1u) {
        half hl = half(0.0h);
        if (q > 0u) {
            float avg = (float(a0[cOff + q - 1u]) + float(a1[cOff + q - 1u]) + float(a2[cOff + q - 1u])) * (1.0f / 3.0f);
            hl = half(max(avg, avg * 0.1f));
        }
        upsIn[(size_t(c) * H_u1 + row) * rs] = hl;
    }
}

// Coalesced unshuffle of polyphase ANE ups1 output [1, 768, H_u1, W_u1] + ReflectionPad1d((1,0)) + xs1 -> x2Buf [128, T2].
// Each SIMD group processes 32 consecutive `q` columns of one channel: 100% coalesced reads from all 6 polyphase
// rows into a tiny TG transpose buffer, then 100% coalesced writes of 192 consecutive `t2` samples to x2!
// Threadgroup: (32, 4, 1). Grid: (ceil((maxLen1 + 1)/32), 128/4, n_utts).
kernel void ups1_unshuffle_add(
    device const half* upsOut [[buffer(0)]],
    device const half* xs1 [[buffer(1)]],
    device const UttRange* utts [[buffer(2)]],
    device half* x2 [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // H_u1, W_u1, T2_stride, outRowStride
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;     // 0..31
    uint sg = tid.y;    // 0..3
    uint c = tg.y * 4u + sg;
    uint u = tg.z;
    if (c >= 128u) return;
    UttRange ur = utts[u];
    uint qBase = tg.x * 32u;
    if (qBase > ur.len1) return;

    uint H_u1 = dims.x, W_u1 = dims.y, T2_s = dims.z, rs = dims.w;
    uint W_core = W_u1 - 2u;
    uint u_off = ur.start1 + u;
    uint q = qBase + l;
    threadgroup half sh[4][192]; // 4 simds * 32 * 6 halfs = 1.5 KB

    if (q <= ur.len1) {
        uint lin = u_off + q;
        uint row = lin / W_core;
        uint col = 1u + (lin % W_core);
        size_t baseOff = size_t(row) * rs + col;
        size_t cStep = size_t(128u) * H_u1 * rs;
        size_t cBase = size_t(c) * H_u1 * rs + baseOff;
        for (uint r = 0u; r < 6u; ++r) {
            sh[sg][l * 6u + r] = upsOut[cBase + r * cStep];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Output samples covered by q in [qBase, qBase+32): u = 6*q + r in [6*qBase, 6*(qBase+32)),
    // j = u - 3 -> t2 = j + 1 = u - 2 (plus t2 = 0 mirrors j = 1 -> u = 4 -> q = 0, r = 4!).
    size_t dstBase = size_t(c) * T2_s + ur.start2;
    if (qBase == 0u && l == 0u && ur.len2 > 0u) {
        // t2 = 0 mirrors j = 1 => u = 4 => sh[sg][4]
        x2[dstBase] = half(float(sh[sg][4]) + float(xs1[dstBase]));
    }
    for (uint m = l; m < 192u; m += 32u) {
        uint uu = qBase * 6u + m;
        if (uu >= 3u) {
            uint t2 = uu - 2u; // j = uu - 3, t2 = j + 1
            if (t2 < ur.len2) {
                x2[dstBase + t2] = half(float(sh[sg][m]) + float(xs1[dstBase + t2]));
            }
        }
    }
}

// Unpack polyphase ANE nc0 output [1, 256, H_nc, W_nc] -> xs0Buf [256, T1_stride].
// Threadgroup: (32, 8, 1). Grid: (ceil(maxLen1/32), 256/8, n_utts).
kernel void nc0_to_xs0(
    device const half* ncOut [[buffer(0)]],
    device const UttRange* utts [[buffer(1)]],
    device half* xs0 [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // H_nc, W_nc, T1_stride, outRowStride
    uint3 gid [[thread_position_in_grid]]
) {
    uint q = gid.x;
    uint c = gid.y;
    uint u = gid.z;
    if (c >= 256u) return;
    UttRange ur = utts[u];
    if (q >= ur.len1) return;
    uint H_nc = dims.x, W_nc = dims.y, T1_s = dims.z, rs = dims.w;
    uint W_core = W_nc - 1u;
    uint lin = ur.start1 + u + q;
    uint row = lin / W_core;
    uint col = lin % W_core;
    xs0[size_t(c) * T1_s + ur.start1 + q] = ncOut[(size_t(c) * H_nc + row) * rs + col];
}

// Coalesced unshuffle of polyphase ANE ups0 output [1, 2560, 1, W_u0] + xs0 -> x1Buf [256, T1_stride].
// Threadgroup: (32, 4, 1). Grid: (ceil((maxLen0 + 1)/32), 256/4, n_utts).
kernel void ups0_unshuffle_add(
    device const half* upsOut [[buffer(0)]],
    device const half* xs0 [[buffer(1)]],
    device const UttRange* utts [[buffer(2)]],
    device half* x1 [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // 1, W_u0, T1_stride, outRowStride
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint l = tid.x;     // 0..31
    uint sg = tid.y;    // 0..3
    uint c = tg.y * 4u + sg;
    uint u = tg.z;
    if (c >= 256u) return;
    UttRange ur = utts[u];
    uint qBase = tg.x * 32u;
    if (qBase > ur.len0) return;

    uint T1_s = dims.z, rs = dims.w;
    uint u_off = 1u + ur.start0 + u;
    uint q = qBase + l;
    threadgroup half sh[4][320]; // 4 simds * 32 * 10 halfs = 2.5 KB

    if (q <= ur.len0) {
        uint col = u_off + q;
        size_t cStep = size_t(256u) * rs;
        size_t cBase = size_t(c) * rs + col;
        for (uint r = 0u; r < 10u; ++r) {
            sh[sg][l * 10u + r] = upsOut[cBase + r * cStep];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Output sample u_idx = 10*q + r -> t1 = u_idx - 5 for 0 <= t1 < len1 (= 10*len0)
    size_t dstBase = size_t(c) * T1_s + ur.start1;
    for (uint m = l; m < 320u; m += 32u) {
        uint uu = qBase * 10u + m;
        if (uu >= 5u) {
            uint t1 = uu - 5u;
            if (t1 < ur.len1) {
                x1[dstBase + t1] = half(float(sh[sg][m]) + float(xs0[dstBase + t1]));
            }
        }
    }
}

// Copy D1 (s0_pre) ANE output [1, 256, 1, T1_d1] -> x1Buf [256, T1_stride].
// Threadgroup: (32, 8, 1). Grid: (ceil(len1/32), 256/8, 1).
kernel void d1_to_x1(
    device const half* d1Out [[buffer(0)]],
    device half* x1 [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // len1, T1_stride, outRowStride, 0
    uint2 gid [[thread_position_in_grid]]
) {
    uint q = gid.x;
    uint c = gid.y;
    if (c >= 256u || q >= dims.x) return;
    x1[size_t(c) * dims.y + q] = d1Out[size_t(c) * dims.z + q];
}

// Overlap-add for ConvTranspose1d (k = 2*stride, pad = stride/2) + bias + xs (+ optional reflect pad (1,0))
// Writes flat channel-first out[c, t] for all packed utterances with ZERO cross-utterance leakage.
struct UpsParams {
    uint C_out;
    uint stride;
    uint pad;
    uint k;
    uint T_stride;
    uint reflect1;
    uint n_utts;
    uint pad0;
};

// Coalesced ups_col2im_add: tid.x = channel (32 consecutive channels -> 100% coalesced reads from ym[q, rem, c]!),
// tid.y = local time offset within tile. Writes flat channel-first out[c, t] via 32x32 TG transpose for 100% coalesced stores too!
kernel void ups_col2im_add(
    device const half* ym [[buffer(0)]],     // [T_in_total, k * C_out]
    device const float* bias [[buffer(1)]],  // [C_out]
    device const half* xs [[buffer(2)]],     // [C_out, T_stride]
    device const UttRange* utts [[buffer(3)]],
    device half* out [[buffer(4)]],          // [C_out, T_stride]
    constant UpsParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],   // x=t_blk (32), y=c_blk (32), z=u
    uint3 tid [[thread_position_in_threadgroup]] // x=c_in_blk (0..31), y=t_in_blk (0..7)
) {
    uint u = tg.z;
    if (u >= p.n_utts) return;
    uint in0 = p.reflect1 ? utts[u].start1 : utts[u].start0;
    uint lenIn = p.reflect1 ? utts[u].len1 : utts[u].len0;
    uint out0 = p.reflect1 ? utts[u].start2 : utts[u].start1;
    uint lenOut = p.reflect1 ? utts[u].len2 : utts[u].len1;
    uint tBase = tg.x * 32u;
    uint cBase = tg.y * 32u;
    if (tBase >= lenOut || cBase >= p.C_out) return;

    threadgroup half tile[32][33]; // [c_local][t_local] padded to avoid bank conflicts
    uint c = cBase + tid.x;
    float bv = (c < p.C_out) ? bias[c] : 0.0f;
    size_t rowW = size_t(p.k) * p.C_out;

    // Phase 1: 32 consecutive channels read ym coalesced!
    for (uint sub = 0u; sub < 4u; ++sub) {
        uint lt = tid.y + sub * 8u;
        uint t = tBase + lt;
        if (t < lenOut && c < p.C_out) {
            uint j = p.reflect1 ? ((t == 0u) ? 1u : (t - 1u)) : t;
            uint jp = j + p.pad;
            int q0 = int(jp / p.stride);
            uint rem = jp - uint(q0) * p.stride;
            float v = bv;
            if (q0 >= 0 && uint(q0) < lenIn) {
                v += float(ym[size_t(in0 + uint(q0)) * rowW + size_t(rem) * p.C_out + c]);
            }
            int q1 = q0 - 1;
            if (q1 >= 0 && uint(q1) < lenIn) {
                v += float(ym[size_t(in0 + uint(q1)) * rowW + size_t(rem + p.stride) * p.C_out + c]);
            }
            tile[tid.x][lt] = half(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: 32 consecutive time samples read xs & write out coalesced!
    uint tOut = tBase + tid.x;
    if (tOut < lenOut) {
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint lc = tid.y + sub * 8u;
            uint cOut = cBase + lc;
            if (cOut < p.C_out) {
                size_t idx = size_t(cOut) * p.T_stride + out0 + tOut;
                out[idx] = half(float(tile[lc][tid.x]) + float(xs[idx]));
            }
        }
    }
}

struct DirectConvParams {
    uint C_in;
    uint C_out;
    uint k;
    uint stride;
    uint pad;
    uint T_in_stride;
    uint T_out_stride;
    uint mode;
    uint n_utts;
};

// Fast TG-cached nc0 (22 -> 256, k=12, s=6, pad=3): loads 64-output-frame window of har (390 samples x 22 ch)
// ONCE into threadgroup memory, eliminating 16x redundant global DRAM reads!
// Threadgroup: (64, 4, 1) = 256 threads. Grid: (ceil(maxLen1/64), 4, n_items) -> each thread computes 16 out channels.
kernel void nc0_fast(
    device const half* har [[buffer(0)]],   // [22, T2_stride]
    device const float* w [[buffer(1)]],    // [256, 22, 12]
    device const float* b [[buffer(2)]],    // [256]
    device const UttRange* utts [[buffer(3)]],
    device half* y [[buffer(4)]],           // [256, T1_stride]
    constant DirectConvParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint u = tg.z;
    if (u >= p.n_utts) return;
    uint in0 = utts[u].start2, lenIn = utts[u].len2;
    uint out0 = utts[u].start1, lenOut = utts[u].len1;
    uint tBase = tg.x * 64u;
    if (tBase >= lenOut) return;

    // Load har[ci, 6*tBase - 3 .. 6*(tBase+63) + 8] = 390 samples per channel into TG memory one ci at a time!
    uint flatTid = tid.y * 64u + tid.x; // 0..255
    uint t = tBase + tid.x;
    bool live = (t < lenOut);
    uint co0 = (tg.y * 4u + tid.y) * 16u; // 4 blocks x 4 tid.y x 16 = 256 channels!
    float acc[16];
    for (uint j = 0u; j < 16u; ++j) acc[j] = b[co0 + j];

    threadgroup float hsh[390];
    int hStart = int(tBase * 6u) - 3;
    for (uint ci = 0u; ci < 22u; ++ci) {
        device const half* xc = har + size_t(ci) * p.T_in_stride + in0;
        for (uint k = flatTid; k < 390u; k += 256u) {
            int ti = hStart + int(k);
            hsh[k] = (ti >= 0 && uint(ti) < lenIn) ? float(xc[ti]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            uint off = tid.x * 6u;
            float xv[12];
            for (uint kk = 0u; kk < 12u; ++kk) xv[kk] = hsh[off + kk];
            for (uint j = 0u; j < 16u; ++j) {
                device const float* wc = w + (size_t(co0 + j) * 22u + ci) * 12u;
                float s = acc[j];
                for (uint kk = 0u; kk < 12u; ++kk) s = fma(xv[kk], wc[kk], s);
                acc[j] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        for (uint j = 0u; j < 16u; ++j) {
            y[size_t(co0 + j) * p.T_out_stride + out0 + t] = half(acc[j]);
        }
    }
}

// Fast register-blocked nc1 (22 -> 128, k=1): 1 thread per (t, co_blk of 16) loads har[0..21, t]
// ONCE into registers and computes 16 output channels!
kernel void nc1_fast(
    device const half* har [[buffer(0)]],   // [22, T2_stride]
    device const float* w [[buffer(1)]],    // [128, 22]
    device const float* b [[buffer(2)]],    // [128]
    device const UttRange* utts [[buffer(3)]],
    device half* y [[buffer(4)]],           // [128, T2_stride]
    constant DirectConvParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]   // x=local_t, y=co_blk (0..7), z=u
) {
    uint t = gid.x, cob = gid.y, u = gid.z;
    if (u >= p.n_utts || cob >= 8u) return;
    uint in0 = utts[u].start2, lenIn = utts[u].len2;
    if (t >= lenIn) return;

    float xv[22];
    for (uint ci = 0u; ci < 22u; ++ci) xv[ci] = float(har[size_t(ci) * p.T_in_stride + in0 + t]);

    uint co0 = cob * 16u;
    for (uint j = 0u; j < 16u; ++j) {
        float s = b[co0 + j];
        device const float* wc = w + size_t(co0 + j) * 22u;
        for (uint ci = 0u; ci < 22u; ++ci) s = fma(xv[ci], wc[ci], s);
        y[size_t(co0 + j) * p.T_out_stride + in0 + t] = half(s);
    }
}

// Fast fused MRF avg3 + LeakyReLU(0.1) + transpose [256, T] -> [T, 256] NLC on GPU using 32x32 TG tile
// so BOTH reads (along t) AND writes (along c) are 100% coalesced!
kernel void avg3_lrelu_nlc(
    device const half* a0 [[buffer(0)]],
    device const half* a1 [[buffer(1)]],
    device const half* a2 [[buffer(2)]],
    device half* outNlc [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // C=256, T_active, T_stride, 0
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint tBase = tg.x * 32u, cBase = tg.y * 32u;
    if (tBase >= dims.y || cBase >= dims.x) return;
    threadgroup half tile[32][33]; // [t_local][c_local]
    uint tIn = tBase + tid.x;
    if (tIn < dims.y) {
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint lc = tid.y + sub * 8u;
            uint c = cBase + lc;
            if (c < dims.x) {
                size_t idx = size_t(c) * dims.z + tIn;
                float v = (float(a0[idx]) + float(a1[idx]) + float(a2[idx])) * (1.0f / 3.0f);
                tile[tid.x][lc] = half(max(v, v * 0.1f));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cOut = cBase + tid.x;
    if (cOut < dims.x) {
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint lt = tid.y + sub * 8u;
            uint t = tBase + lt;
            if (t < dims.y) {
                outNlc[size_t(t) * dims.x + cOut] = tile[lt][tid.x];
            }
        }
    }
}

// Fast TG-cached fused MRF1 avg3 + LeakyReLU(0.01) + conv_post (128 -> 22, k=7, pad=3):
// Loads 128 consecutive time samples (+ 6 halo = 134 floats) of each input channel ONCE into TG memory
// (7x fewer global reads of a0/a1/a2!), while each thread accumulates all 22 outputs in registers!
kernel void direct_conv_post_f32(
    device const half* a0 [[buffer(0)]],
    device const half* a1 [[buffer(1)]],
    device const half* a2 [[buffer(2)]],
    device const float* w [[buffer(3)]],   // [22, 128, 7]
    device const float* b [[buffer(4)]],   // [22]
    device const UttRange* utts [[buffer(5)]],
    device float* y [[buffer(6)]],         // [22, T_out_stride] f32
    constant DirectConvParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint u = tg.y;
    if (u >= p.n_utts) return;
    uint in0 = utts[u].start2;
    uint lenIn = utts[u].len2;
    uint tBase = tg.x * 128u;
    if (tBase >= lenIn) return;
    uint t = tBase + tid;
    bool live = (t < lenIn);

    float acc[22];
    for (uint co = 0u; co < 22u; ++co) acc[co] = b[co];

    threadgroup float xsh[134];
    int xStart = int(tBase) - 3;
    for (uint ci = 0u; ci < 128u; ++ci) {
        size_t base = size_t(ci) * p.T_in_stride + in0;
        for (uint k = tid; k < 134u; k += 128u) {
            int ti = xStart + int(k);
            if (ti >= 0 && uint(ti) < lenIn) {
                float v = (float(a0[base + ti]) + float(a1[base + ti]) + float(a2[base + ti])) * (1.0f / 3.0f);
                xsh[k] = max(v, v * 0.01f);
            } else {
                xsh[k] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            float xv0 = xsh[tid + 0u], xv1 = xsh[tid + 1u], xv2 = xsh[tid + 2u], xv3 = xsh[tid + 3u];
            float xv4 = xsh[tid + 4u], xv5 = xsh[tid + 5u], xv6 = xsh[tid + 6u];
            for (uint co = 0u; co < 22u; ++co) {
                device const float* wc = w + (size_t(co) * 128u + ci) * 7u;
                float s = acc[co];
                s = fma(xv0, wc[0], s);
                s = fma(xv1, wc[1], s);
                s = fma(xv2, wc[2], s);
                s = fma(xv3, wc[3], s);
                s = fma(xv4, wc[4], s);
                s = fma(xv5, wc[5], s);
                s = fma(xv6, wc[6], s);
                acc[co] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        for (uint co = 0u; co < 22u; ++co) {
            y[size_t(co) * p.T_out_stride + in0 + t] = acc[co];
        }
    }
}

// Matrix-accelerated (simdgroup_float8x8) fused MRF1 avg3 + LeakyReLU(0.01) + conv_post (128 -> 22, k=7, pad=3).
// Pre-packed postW_sg has layout [7][16][3][8][8] float32 (86 KB, 100% L2-resident):
//   w_sg[k][cb][ob][ci_local][co_local] = postW[(ob*8+co_local)*128 + (cb*8+ci_local), k] (0 for co>=22).
// Threadgroup: 128 threads (4 SIMD groups), covering 32 consecutive time frames x 24 output channels!
// Only 16 channel-block iterations (vs 128) and zero register spill -> ~5 TFLOPS FP32!
kernel void conv_post_sg_f32(
    device const half* a0 [[buffer(0)]],
    device const half* a1 [[buffer(1)]],
    device const half* a2 [[buffer(2)]],
    device const float* wSg [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const UttRange* utts [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant DirectConvParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint u = tg.y;
    if (u >= p.n_utts) return;
    uint in0 = utts[u].start2;
    uint lenIn = utts[u].len2;
    uint tBase = tg.x * 32u;
    if (tBase >= lenIn) return;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float xsh[40][8];
    int xStart = int(tBase) - 3;

    for (uint cb = 0u; cb < 16u; ++cb) {
        // Cooperatively load 38 time frames x 8 channels = 304 floats across 128 threads
        for (uint idx = tid; idx < 304u; idx += 128u) {
            uint lt = idx >> 3;
            uint lc = idx & 7u;
            int ti = xStart + int(lt);
            float val = 0.0f;
            if (ti >= 0 && uint(ti) < lenIn) {
                size_t off = size_t(cb * 8u + lc) * p.T_in_stride + in0 + uint(ti);
                float v = (float(a0[off]) + float(a1[off]) + float(a2[off])) * (1.0f / 3.0f);
                val = max(v, v * 0.01f);
            }
            xsh[lt][lc] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < 7u; ++k) {
            simdgroup_float8x8 A;
            simdgroup_load(A, &xsh[sg * 8u + k][0], 8);
            device const float* wBase = wSg + (size_t(k) * 16u + cb) * (3u * 64u);
            simdgroup_float8x8 B0, B1, B2;
            simdgroup_load(B0, wBase + 0u, 8);
            simdgroup_load(B1, wBase + 64u, 8);
            simdgroup_load(B2, wBase + 128u, 8);
            simdgroup_multiply_accumulate(acc0, A, B0, acc0);
            simdgroup_multiply_accumulate(acc1, A, B1, acc1);
            simdgroup_multiply_accumulate(acc2, A, B2, acc2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float ysh[32][24];
    simdgroup_store(acc0, &ysh[sg * 8u][0], 24);
    simdgroup_store(acc1, &ysh[sg * 8u][8], 24);
    simdgroup_store(acc2, &ysh[sg * 8u][16], 24);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 100% coalesced 128-byte stores: 32 lanes = 32 consecutive time samples!
    uint tl = tid & 31u;
    uint coStart = tid >> 5;
    uint tOut = tBase + tl;
    if (tOut < lenIn) {
        for (uint co = coStart; co < 22u; co += 4u) {
            y[size_t(co) * p.T_out_stride + in0 + tOut] = ysh[tl][co] + b[co];
        }
    }
}

// Single-pass fused GPU iSTFT (nfft=20, bins=11, hop=5, pad=10) directly from logits[22, T2_stride] -> outAudio!
// Threadgroup: 64 threads cover 320 consecutive output samples (67 STFT frames in 5.36 KB TG memory).
// Every output sample sums exactly 4 frames (nfft/hop = 4) and divides by 1.5 (interior) or exact Hann^2 sum.
kernel void istft_gpu(
    device const float* logits [[buffer(0)]], // [22, T2_stride]
    constant float* basis [[buffer(1)]],      // [22 * 20] row-major
    constant float* winSq [[buffer(2)]],      // [20]
    device const UttRange* utts [[buffer(3)]],
    device float* outAudio [[buffer(4)]],     // packed [start0*300 + s]
    constant uint4& dims [[buffer(5)]],       // T2_stride, n_utts, 0, 0
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint u = tg.y;
    if (u >= dims.y) return;
    UttRange ur = utts[u];
    uint frames = ur.len2;
    uint outSamples = ur.len0 * 300u;
    uint sBase = tg.x * 320u;
    if (sBase >= outSamples) return;

    // Samples [sBase .. sBase+319] need frames f in [tg.x*64 - 1 .. tg.x*64 + 65] (67 frames).
    int f0 = int(tg.x * 64u) - 1;
    threadgroup float fsh[67][20];
    size_t tStride = dims.x;

    for (uint lf = tid; lf < 67u; lf += 64u) {
        int f = f0 + int(lf);
        if (f >= 0 && uint(f) < frames) {
            uint t = ur.start2 + uint(f);
            float re[11], im[11];
            for (uint k = 0u; k < 11u; ++k) {
                float mag = exp(logits[size_t(k) * tStride + t]);
                float ph = sin(logits[size_t(11u + k) * tStride + t]);
                re[k] = mag * cos(ph);
                im[k] = mag * sin(ph);
            }
            for (uint n = 0u; n < 20u; ++n) {
                float acc = 0.0f;
                for (uint k = 0u; k < 11u; ++k) {
                    acc = fma(re[k], basis[k * 20u + n], acc);
                    acc = fma(im[k], basis[(11u + k) * 20u + n], acc);
                }
                fsh[lf][n] = acc;
            }
        } else {
            for (uint n = 0u; n < 20u; ++n) fsh[lf][n] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = outAudio + size_t(ur.start0) * 300u;
    for (uint m = 0u; m < 5u; ++m) {
        uint s = sBase + tid + m * 64u;
        if (s < outSamples) {
            uint sp = s + 10u;
            uint q = sp / 5u;
            uint r = sp - q * 5u;
            int lf0 = int(q) - f0;
            float val = fsh[lf0][r] + fsh[lf0 - 1][r + 5u] + fsh[lf0 - 2][r + 10u] + fsh[lf0 - 3][r + 15u];
            if (s >= 10u && s < outSamples - 10u) {
                val *= (1.0f / 1.5f);
            } else {
                float env = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    int fj = int(q) - j;
                    if (fj >= 0 && uint(fj) < frames) env += winSq[r + uint(j) * 5u];
                }
                if (env > 1e-8f) val /= env;
            }
            dst[s] = val;
        }
    }
}

// GPU Stage-0 input prep: transpose x0Nlc [cur0, 512] -> ups0In [512, ups0Rs] (coalesced TG 32x16!)
// Grid: (ceil((maxLen0+1)/32), 512/16, n_items), TG: (32, 16, 1)
kernel void prep_ups0_gpu(
    device const half* x0Nlc [[buffer(0)]],
    device const UttRange* utts [[buffer(1)]],
    device half* ups0In [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // ups0Rs, n_utts, 0, 0
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint u = tg.z;
    if (u >= dims.y) return;
    UttRange ur = utts[u];
    uint q = tg.x * 32u + tid.x;
    uint c = tg.y * 16u + tid.y;
    if (q > ur.len0 || c >= 512u) return;
    uint col0 = 1u + ur.start0 + u;
    half v = (q < ur.len0) ? x0Nlc[size_t(ur.start0 + q) * 512u + c] : half(0.0h);
    ups0In[size_t(c) * dims.x + col0 + q] = v;
    if (u == 0u && q == 0u) {
        ups0In[size_t(c) * dims.x] = half(0.0h);
    }
}

// GPU har transpose: harNlc [t2Max, 22] -> harBuf [22, t2Max] (coalesced!)
// Grid: (ceil(maxLen2/64), 1, n_items), TG: (64, 1, 1)
kernel void prep_har_gpu(
    device const half* harNlc [[buffer(0)]],
    device const UttRange* utts [[buffer(1)]],
    device half* harBuf [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // t2Stride, n_utts, 0, 0
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint u = tg.z;
    if (u >= dims.y) return;
    UttRange ur = utts[u];
    uint t = tg.x * 64u + tid.x;
    if (t >= ur.len2) return;
    size_t gIdx = size_t(ur.start2 + t);
    device const half* src = harNlc + gIdx * 22u;
    for (uint c = 0u; c < 22u; ++c) {
        harBuf[size_t(c) * dims.x + gIdx] = src[c];
    }
}

// GPU nc0 6-phase pack: harNlc [t2Max, 22] -> nc0In [132, nc0H, nc0Rs] with right-halo!
// Grid: (ceil((maxLen1+1)/64), 1, n_items), TG: (64, 1, 1)
kernel void prep_nc0_gpu(
    device const half* harNlc [[buffer(0)]],
    device const UttRange* utts [[buffer(1)]],
    device half* nc0In [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // nc0H, nc0WCore, nc0Rs, n_utts
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint u = tg.z;
    if (u >= dims.w) return;
    UttRange ur = utts[u];
    uint q = tg.x * 64u + tid.x;
    if (q > ur.len1) return;
    uint lin = ur.start1 + u + q;
    uint row = lin / dims.y;
    uint col = lin - row * dims.y;
    bool writePrevHalo = (col == 0u && q > 0u && row > 0u);
    int hLim = int(ur.len2);
    for (uint r = 0u; r < 6u; ++r) {
        int idx = int(6u * q) + int(r) - 3;
        bool valid = (idx >= 0 && idx < hLim);
        device const half* hs = valid ? (harNlc + size_t(ur.start2 + uint(idx)) * 22u) : nullptr;
        for (uint ci = 0u; ci < 22u; ++ci) {
            half hv = valid ? hs[ci] : half(0.0h);
            size_t cPlane = size_t(r * 22u + ci) * dims.x;
            nc0In[(cPlane + row) * dims.z + col] = hv;
            if (writePrevHalo) {
                nc0In[(cPlane + row - 1u) * dims.z + dims.y] = hv;
            }
        }
    }
}

// =================================================================================================
// Cycle 8b: Fused GPU Harmonic Source + Reflect-Pad + 20-pt Hann STFT (inline Box-Muller RNG).
// Runs directly inside cbPrep (~0.3 ms for an entire 3600-frame batch!) with ZERO host har buffer
// and ZERO MLX GPU contention!
// =================================================================================================

struct SrcUttDesc {
    uint start0;
    uint len0;
    uint start2;
    uint len2;
    uint sigStart;
    uint seedLo;
    uint seedHi;
    uint pad0;
};

struct SrcLinear {
    float w[9];
    float b;
    uint n_utts;
    uint t2Stride;
};

inline uint sm_hash32(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16; return x;
}

inline float2 sm_box_muller(uint seedLo, uint seedHi, uint idx, uint pairIdx) {
    uint k0 = sm_hash32(seedLo ^ (idx * 0x9e3779b9u) ^ (pairIdx * 0x85ebca6bu));
    uint k1 = sm_hash32(seedHi ^ (idx * 0xc2b2ae35u) ^ (pairIdx * 0x27d4eb2fu) ^ k0);
    float u1 = clamp((float(k0 >> 8) + 0.5f) * (1.0f / 16777216.0f), 1e-6f, 0.999999f);
    float u2 = (float(k1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float r = sqrt(max(-2.0f * metal::precise::log(u1), 0.0f));
    float ang = 6.2831853071795864769f * u2;
    return float2(r * metal::precise::cos(ang), r * metal::precise::sin(ang));
}

inline float sin_cw(float ph) {
    float q = rint(ph * 0.15915494309189535f);
    float r = fma(-q, 6.2831854820251465f, ph);
    r = fma(-q, -1.7484555314695172e-7f, r);
    return metal::precise::sin(r);
}

// Grid: (ceil(maxL / 256), 1, n_utts), TG: (256, 1, 1)
kernel void source_sig_gpu(
    device const float* f0All [[buffer(0)]],
    device const float* phaseAll [[buffer(1)]],
    device const SrcUttDesc* descs [[buffer(2)]],
    constant SrcLinear& sl [[buffer(3)]],
    device float* sigBuf [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint u = tg.z;
    if (u >= sl.n_utts) return;
    SrcUttDesc d = descs[u];
    uint L = d.len0 * 300u;
    uint i = tg.x * 256u + tid.x;
    if (i >= L) return;

    const float sc = 1.0f / 300.0f;
    uint fIdx = min(uint(floor(float(i) * sc)), d.len0 - 1u);
    float fv = f0All[d.start0 + fIdx];
    float uv = (fv > 10.0f) ? 1.0f : 0.0f;
    float amp = (uv > 0.0f) ? 0.003f : (0.1f / 3.0f);

    float src = max(0.0f, fma(sc, float(i) + 0.5f, -0.5f));
    uint i0 = min(uint(floor(src)), d.len0 - 1u);
    float l1 = clamp(src - float(i0), 0.0f, 1.0f);
    float l0 = 1.0f - l1;
    uint i1 = i0 + ((i0 < d.len0 - 1u) ? 1u : 0u);

    device const float* p0 = phaseAll + size_t(d.start0 + i0) * 9u;
    device const float* p1 = phaseAll + size_t(d.start0 + i1) * 9u;
    float acc = 0.0f;
    for (uint pair = 0u; pair < 5u; ++pair) {
        float2 nz = sm_box_muller(d.seedLo, d.seedHi, i, pair);
        uint h0 = pair * 2u;
        {
            float ph = fma(l0, p0[h0], l1 * p1[h0]);
            float sw = sin_cw(ph) * 0.1f * uv + amp * nz.x;
            acc = fma(sl.w[h0], sw, acc);
        }
        uint h1 = h0 + 1u;
        if (h1 < 9u) {
            float ph = fma(l0, p0[h1], l1 * p1[h1]);
            float sw = sin_cw(ph) * 0.1f * uv + amp * nz.y;
            acc = fma(sl.w[h1], sw, acc);
        }
    }
    float val = metal::precise::tanh(clamp(acc + sl.b, -10.0f, 10.0f));
    device float* dst = sigBuf + d.sigStart;
    dst[10u + i] = val;
    if (i >= 1u && i <= 10u) {
        dst[10u - i] = val;
    }
    if (i + 11u >= L && i + 1u < L) {
        uint k = L - 1u - i;
        dst[L + 9u + k] = val;
    }
}

constant float kStftHann20[20] = {
    0.0f, 0.024471741852423234f, 0.09549150281252627f, 0.20610737385376343f, 0.3454915028125263f,
    0.5f, 0.6545084971874737f, 0.7938926261462365f, 0.9045084971874737f, 0.9755282581475768f,
    1.0f, 0.9755282581475768f, 0.9045084971874737f, 0.7938926261462367f, 0.6545084971874737f,
    0.5f, 0.3454915028125263f, 0.2061073738537635f, 0.09549150281252633f, 0.02447174185242318f
};
constant float kStftTw12[12] = {
    0.9510565162951535f, 0.3090169943749474f, 0.8090169943749475f, 0.5877852522924731f,
    0.8090169943749475f, 0.5877852522924731f, 0.30901699437494745f, 0.9510565162951535f,
    0.5877852522924731f, 0.8090169943749475f, -0.30901699437494734f, 0.9510565162951536f
};

// 20-pt periodic Hann-windowed real STFT (hop=5, pad=10) -> harBuf [22, t2Stride] half!
// Grid: (ceil(maxLen2 / 128), 1, n_utts), TG: (128, 1, 1)
kernel void stft_har_gpu(
    device const float* sigBuf [[buffer(0)]],
    device const SrcUttDesc* descs [[buffer(1)]],
    constant SrcLinear& sl [[buffer(2)]],
    device half* harBuf [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint u = tg.z;
    if (u >= sl.n_utts) return;
    SrcUttDesc d = descs[u];
    uint t = tg.x * 128u + tid.x;
    if (t >= d.len2) return;

    const float TR11 = 0.30901699437494742f;
    const float TI11 = 0.95105651629515357f;
    const float TR12 = -0.80901699437494742f;
    const float TI12 = 0.58778525229247313f;

    device const float* sp = sigBuf + d.sigStart + 5u * t;
    float x[20];
    for (uint n = 0u; n < 20u; ++n) x[n] = sp[n] * kStftHann20[n];

    float ch[20];
    for (uint k = 0u; k < 4u; ++k) {
        float c0 = x[k], c1 = x[k + 4u], c2 = x[k + 8u], c3 = x[k + 12u], c4 = x[k + 16u];
        float cr2 = c4 + c1, ci5 = c4 - c1;
        float cr3 = c3 + c2, ci4 = c3 - c2;
        ch[5u * k + 0u] = (c0 + cr2) + cr3;
        ch[5u * k + 1u] = fma(TR12, cr3, fma(TR11, cr2, c0));
        ch[5u * k + 2u] = fma(TI11, ci5, TI12 * ci4);
        ch[5u * k + 3u] = fma(TR11, cr3, fma(TR12, cr2, c0));
        ch[5u * k + 4u] = fma(TI12, ci5, -(TI11 * ci4));
    }
    float o[20];
    {
        float tr1 = ch[15] + ch[5];
        o[10] = ch[15] - ch[5];
        float tr2 = ch[0] + ch[10];
        o[9] = ch[0] - ch[10];
        o[0] = tr2 + tr1;
        o[19] = tr2 - tr1;
    }
    for (uint q = 0u; q < 2u; ++q) {
        uint ii = 2u + 2u * q;
        uint ic = 5u - ii;
        float cr[3], ci[3];
        for (uint j = 0u; j < 3u; ++j) {
            float wr = kStftTw12[4u * j + 2u * q];
            float wi = kStftTw12[4u * j + 2u * q + 1u];
            float er = ch[ii - 1u + 5u * (j + 1u)];
            float ei = ch[ii + 5u * (j + 1u)];
            cr[j] = fma(wr, er, wi * ei);
            ci[j] = fma(wr, ei, -(wi * er));
        }
        float tr1 = cr[2] + cr[0], tr4 = cr[2] - cr[0];
        float ti1 = ci[0] + ci[2], ti4 = ci[0] - ci[2];
        float tr2 = ch[ii - 1u] + cr[1], tr3 = ch[ii - 1u] - cr[1];
        float ti2 = ch[ii] + ci[1], ti3 = ch[ii] - ci[1];
        o[ii - 1u] = tr2 + tr1;
        o[ic - 1u + 15u] = tr2 - tr1;
        o[ii] = ti1 + ti2;
        o[ic + 15u] = ti1 - ti2;
        o[ii - 1u + 10u] = tr3 + ti4;
        o[ic - 1u + 5u] = tr3 - ti4;
        o[ii + 10u] = tr4 + ti3;
        o[ic + 5u] = tr4 - ti3;
    }
    size_t col = size_t(d.start2 + t);
    size_t stride = size_t(sl.t2Stride);
    for (uint k = 0u; k < 11u; ++k) {
        float re = (k == 0u) ? o[0] : ((k == 10u) ? o[19] : o[2u * k - 1u]);
        float im = (k == 0u || k == 10u) ? 0.0f : o[2u * k];
        float mag2 = fma(re, re, im * im);
        harBuf[size_t(k) * stride + col] = half(sqrt(max(mag2, 0.0f)));
        harBuf[size_t(11u + k) * stride + col] = half((mag2 > 1e-24f) ? metal::precise::atan2(im, re) : 0.0f);
    }
}

// GPU nc0 6-phase pack reading directly from Private harBuf [22, t2Stride] (0 host traffic!)
// Grid: (ceil((maxLen1+1)/64), 1, n_items), TG: (64, 1, 1)
kernel void prep_nc0_from_harbuf_gpu(
    device const half* harBuf [[buffer(0)]],
    device const UttRange* utts [[buffer(1)]],
    device half* nc0In [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // nc0H, nc0WCore, nc0Rs, n_utts
    constant uint& t2Stride [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint u = tg.z;
    if (u >= dims.w) return;
    UttRange ur = utts[u];
    uint q = tg.x * 64u + tid.x;
    if (q > ur.len1) return;
    uint lin = ur.start1 + u + q;
    uint row = lin / dims.y;
    uint col = lin - row * dims.y;
    bool writePrevHalo = (col == 0u && q > 0u && row > 0u);
    int hLim = int(ur.len2);
    for (uint r = 0u; r < 6u; ++r) {
        int idx = int(6u * q) + int(r) - 3;
        bool valid = (idx >= 0 && idx < hLim);
        size_t hCol = size_t(ur.start2) + size_t(valid ? idx : 0);
        for (uint ci = 0u; ci < 22u; ++ci) {
            half hv = valid ? harBuf[size_t(ci) * t2Stride + hCol] : half(0.0h);
            size_t cPlane = size_t(r * 22u + ci) * dims.x;
            nc0In[(cPlane + row) * dims.z + col] = hv;
            if (writePrevHalo) {
                nc0In[(cPlane + row - 1u) * dims.z + dims.y] = hv;
            }
        }
    }
}

// GPU D1 har 6-phase pack reading directly from Private harBuf [22, t2Stride] -> d1HarIn [132, 1, s0PreT1]
// Grid: (ceil(s0PreT1 / 64), 1, 1), TG: (64, 1, 1)
kernel void prep_d1_har_gpu(
    device const half* harBuf [[buffer(0)]],
    device const UttRange* utts [[buffer(1)]],
    device half* d1HarIn [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // s0PreT1, hpRs, t2Stride, 0
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint q = tg.x * 64u + tid.x;
    if (q >= dims.x) return;
    UttRange ur = utts[0];
    bool inRange = (q <= ur.len1);
    int hLim = int(ur.len2);
    for (uint r = 0u; r < 6u; ++r) {
        int idx = int(6u * q) + int(r) - 3;
        bool valid = inRange && (idx >= 0 && idx < hLim);
        for (uint ci = 0u; ci < 22u; ++ci) {
            half hv = valid ? harBuf[size_t(ci) * dims.z + size_t(ur.start2 + uint(idx))] : half(0.0h);
            d1HarIn[size_t(r * 22u + ci) * dims.y + q] = hv;
        }
    }
}
)METAL";

struct TileDescHost {
    uint32_t utt;
    int32_t base_t;
    int32_t t_lo;
    int32_t t_hi;
    uint32_t d;
    uint32_t pad;
    uint32_t m_step;
    uint32_t pad0;
};

struct UttRangeHost {
    uint32_t start0;
    uint32_t len0;
    uint32_t start1;
    uint32_t len1;
    uint32_t start2;
    uint32_t len2;
    uint32_t tile_lo;
    uint32_t tile_hi;
};

struct FftParamsHost {
    uint32_t C;
    uint32_t T_stride;
    uint32_t S_active;
    uint32_t row_stride;
    uint32_t flags;
    uint32_t n_utts;
    float eps;
    uint32_t part_stride;
    uint32_t H_rows;
    uint32_t c_offset;
};

struct InitStats3ParamsHost {
    uint32_t C;
    uint32_t T_stride;
    uint32_t flags;
    uint32_t n_utts;
    float eps0;
    float eps1;
    float eps2;
    uint32_t pad0;
};

struct UpsParamsHost {
    uint32_t C_out;
    uint32_t stride;
    uint32_t pad;
    uint32_t k;
    uint32_t T_stride;
    uint32_t reflect1;
    uint32_t n_utts;
    uint32_t pad0;
};

struct DirectConvParamsHost {
    uint32_t C_in;
    uint32_t C_out;
    uint32_t k;
    uint32_t stride;
    uint32_t pad;
    uint32_t T_in_stride;
    uint32_t T_out_stride;
    uint32_t mode;
    uint32_t n_utts;
};

struct SrcUttDescHost {
    uint32_t start0;
    uint32_t len0;
    uint32_t start2;
    uint32_t len2;
    uint32_t sigStart;
    uint32_t seedLo;
    uint32_t seedHi;
    uint32_t pad0;
};

struct SrcLinearHost {
    float w[9];
    float b;
    uint32_t n_utts;
    uint32_t t2Stride;
};

struct FftMetalState {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queues[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> fwd64Pipe = nil;
    id<MTLComputePipelineState> inv64Pipe = nil;
    id<MTLComputePipelineState> fwd64Tg32Pipe = nil;
    id<MTLComputePipelineState> inv64Tg32Pipe = nil;
    id<MTLComputePipelineState> fwdDirectPipe = nil;
    id<MTLComputePipelineState> invDirectPipe = nil;
    id<MTLComputePipelineState> invDirectStatsOnlyPipe = nil;
    id<MTLComputePipelineState> fwdDirectFromSpecPipe = nil;
    id<MTLComputePipelineState> finStatsPipe = nil;
    id<MTLComputePipelineState> initStatsPipe = nil;
    id<MTLComputePipelineState> initStats3Pipe = nil;
    id<MTLComputePipelineState> lreluPipe = nil;
    id<MTLComputePipelineState> avg3NlcPipe = nil;
    id<MTLComputePipelineState> avg3ToUps1Pipe = nil;
    id<MTLComputePipelineState> ups1UnshufflePipe = nil;
    id<MTLComputePipelineState> nc0ToXs0Pipe = nil;
    id<MTLComputePipelineState> ups0UnshufflePipe = nil;
    id<MTLComputePipelineState> d1ToX1Pipe = nil;
    id<MTLComputePipelineState> prepUps0Pipe = nil;
    id<MTLComputePipelineState> prepHarPipe = nil;
    id<MTLComputePipelineState> prepNc0Pipe = nil;
    id<MTLComputePipelineState> sourceSigPipe = nil;
    id<MTLComputePipelineState> stftHarPipe = nil;
    id<MTLComputePipelineState> prepNc0HarBufPipe = nil;
    id<MTLComputePipelineState> prepD1HarPipe = nil;
    id<MTLComputePipelineState> upsAddPipe = nil;
    id<MTLComputePipelineState> nc0Pipe = nil;
    id<MTLComputePipelineState> nc1Pipe = nil;
    id<MTLComputePipelineState> dconvPostPipe = nil;
    id<MTLComputePipelineState> convPostSgPipe = nil;
    id<MTLComputePipelineState> istftGpuPipe = nil;
    id<MTLBuffer> tw64 = nil;
    id<MTLBuffer> istftBasisBuf = nil;
    id<MTLBuffer> istftWinSqBuf = nil;
    std::vector<float> istftBasis;
    std::vector<float> istftWinSq;
    std::string initError;
};

static FftMetalState& getFftMetal() {
    static FftMetalState st;
    static std::once_flag once;
    std::call_once(once, []() {
        @autoreleasepool {
            st.device = MTLCreateSystemDefaultDevice();
            if (!st.device) { st.initError = "no Metal device"; return; }
            for (int i = 0; i < 4; ++i) {
                st.queues[i] = [st.device newCommandQueue];
                if (!st.queues[i]) { st.initError = "Metal command queue allocation failed"; return; }
            }
            NSError* err = nil;
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.mathMode = MTLMathModeFast;
            id<MTLLibrary> lib = [st.device newLibraryWithSource:@(kFftAneMetalSource) options:opts error:&err];
            if (!lib) {
                st.initError = std::string("Metal compile failed: ") + (err ? err.localizedDescription.UTF8String : "");
                return;
            }
            auto makePipe = [&](const char* fn) -> id<MTLComputePipelineState> {
                id<MTLFunction> f = [lib newFunctionWithName:@(fn)];
                if (!f) { st.initError = std::string("missing fn ") + fn; return nil; }
                id<MTLComputePipelineState> p = [st.device newComputePipelineStateWithFunction:f error:&err];
                if (!p) st.initError = std::string("pipe ") + fn + ": " + (err ? err.localizedDescription.UTF8String : "");
                return p;
            };
            st.fwd64Pipe = makePipe("fwd64_ada_snake");
            st.inv64Pipe = makePipe("inv64_epilogue");
            st.fwd64Tg32Pipe = makePipe("fwd64_ada_snake_tg32");
            st.inv64Tg32Pipe = makePipe("inv64_epilogue_tg32");
            st.fwdDirectPipe = makePipe("fwd_direct_ada_snake");
            st.invDirectPipe = makePipe("inv_direct_epilogue");
            st.invDirectStatsOnlyPipe = makePipe("inv_direct_stats_only");
            st.fwdDirectFromSpecPipe = makePipe("fwd_direct_from_spec");
            st.finStatsPipe = makePipe("finalize_tile_stats");
            st.initStatsPipe = makePipe("initial_stats");
            st.initStats3Pipe = makePipe("initial_stats_3way");
            st.lreluPipe = makePipe("cf_to_nlc_lrelu");
            st.avg3NlcPipe = makePipe("avg3_lrelu_nlc");
            st.avg3ToUps1Pipe = makePipe("avg3_lrelu_to_ups1");
            st.ups1UnshufflePipe = makePipe("ups1_unshuffle_add");
            st.nc0ToXs0Pipe = makePipe("nc0_to_xs0");
            st.ups0UnshufflePipe = makePipe("ups0_unshuffle_add");
            st.d1ToX1Pipe = makePipe("d1_to_x1");
            st.prepUps0Pipe = makePipe("prep_ups0_gpu");
            st.prepHarPipe = makePipe("prep_har_gpu");
            st.prepNc0Pipe = makePipe("prep_nc0_gpu");
            st.sourceSigPipe = makePipe("source_sig_gpu");
            st.stftHarPipe = makePipe("stft_har_gpu");
            st.prepNc0HarBufPipe = makePipe("prep_nc0_from_harbuf_gpu");
            st.prepD1HarPipe = makePipe("prep_d1_har_gpu");
            st.upsAddPipe = makePipe("ups_col2im_add");
            st.nc0Pipe = makePipe("nc0_fast");
            st.nc1Pipe = makePipe("nc1_fast");
            st.dconvPostPipe = makePipe("direct_conv_post_f32");
            st.convPostSgPipe = makePipe("conv_post_sg_f32");
            st.istftGpuPipe = makePipe("istft_gpu");

            // 64-pt twiddle table: [0..64) = cos(2pi*k/64), [64..128) = sin(2pi*k/64)
            float tw[128];
            for (int k = 0; k < 64; ++k) {
                double ang = 2.0 * M_PI * double(k) / 64.0;
                tw[k] = float(std::cos(ang));
                tw[64 + k] = float(std::sin(ang));
            }
            st.tw64 = [st.device newBufferWithBytes:tw length:sizeof(tw) options:MTLResourceStorageModeShared];
            if (!st.tw64) { st.initError = "Metal tw64 buffer allocation failed"; return; }

            // Precompute iSTFT basis (nfft=20, bins=11, hop=5) matching ane_bridge.mm
            constexpr int nfft = 20, bins = 11;
            st.istftBasis.resize(2 * bins * nfft);
            st.istftWinSq.resize(nfft);
            for (int n = 0; n < nfft; ++n) {
                double w = 0.5 - 0.5 * std::cos(2.0 * M_PI * double(n) / double(nfft));
                st.istftWinSq[n] = float(w * w);
                for (int k = 0; k < bins; ++k) {
                    double scale = (k == 0 || k == bins - 1) ? (1.0 / double(nfft)) : (2.0 / double(nfft));
                    double ang = 2.0 * M_PI * double(k * n) / double(nfft);
                    st.istftBasis[size_t(k) * nfft + n] = float(scale * std::cos(ang) * w);
                    st.istftBasis[size_t(bins + k) * nfft + n] = float(-scale * std::sin(ang) * w);
                }
            }
            st.istftBasisBuf = [st.device newBufferWithBytes:st.istftBasis.data()
                                                     length:st.istftBasis.size() * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
            st.istftWinSqBuf = [st.device newBufferWithBytes:st.istftWinSq.data()
                                                     length:st.istftWinSq.size() * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
            if (!st.istftBasisBuf || !st.istftWinSqBuf) { st.initError = "Metal iSTFT buffer allocation failed"; return; }
        }
    });
    return st;
}

struct SharedSpecTensor {
    int channels = 0;   // 32 * 2 * C (fft64) or C (direct)
    int height = 1;     // 1 (fft64) or H (direct)
    int width = 0;      // S (fft64) or W (direct)
    int rowStride = 0;  // IOSurface row stride in half elements
    CVPixelBufferRef pb = nullptr;
    id<MTLBuffer> buffer = nil;
    MLMultiArray* array = nil;
    ~SharedSpecTensor() {
        array = nil;
        buffer = nil;
        if (pb) { CVPixelBufferRelease(pb); pb = nullptr; }
    }
    bool init(id<MTLDevice> dev, int C_tot, int S, std::string& errOut) {
        return init2d(dev, C_tot, 1, S, errOut);
    }
    bool init2d(id<MTLDevice> dev, int C_tot, int H, int W, std::string& errOut) {
        channels = C_tot;
        height = H;
        width = W;
        NSDictionary* attrs = @{
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
        };
        CVReturn r = CVPixelBufferCreate(kCFAllocatorDefault, W, C_tot * H, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)attrs, &pb);
        if (r != kCVReturnSuccess || !pb) { errOut = "CVPixelBufferCreate failed"; return false; }
        IOSurfaceRef surf = CVPixelBufferGetIOSurface(pb);
        if (!surf) { errOut = "CVPixelBufferGetIOSurface failed"; return false; }
        size_t bpr = IOSurfaceGetBytesPerRow(surf);
        rowStride = int(bpr / 2);
        size_t totalBytes = bpr * size_t(C_tot) * size_t(H);
        void* base = IOSurfaceGetBaseAddress(surf);
        IOSurfaceLock(surf, 0, nullptr);
        std::memset(base, 0, totalBytes);
        IOSurfaceUnlock(surf, 0, nullptr);
        buffer = [dev newBufferWithBytesNoCopy:base length:totalBytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!buffer) { errOut = "newBufferWithBytesNoCopy failed"; return false; }
        array = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:@[@1, @(C_tot), @(H), @(W)]];
        if (!array) { errOut = "MLMultiArray initWithPixelBuffer failed"; return false; }
        return true;
    }
};

struct DirectAneClasses {
    bool ready = false;
    Class clsDesc = nil;
    Class clsInMem = nil;
    Class clsReq = nil;
    Class clsSurf = nil;
};

static const DirectAneClasses& getDirectAneClasses() {
    static DirectAneClasses dc;
    static std::once_flag once;
    std::call_once(once, []() {
        if (dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
            dc.clsDesc = objc_getClass("_ANEInMemoryModelDescriptor");
            dc.clsInMem = objc_getClass("_ANEInMemoryModel");
            dc.clsReq = objc_getClass("_ANERequest");
            dc.clsSurf = objc_getClass("_ANEIOSurfaceObject");
            dc.ready = (dc.clsDesc && dc.clsInMem && dc.clsReq && dc.clsSurf);
        }
    });
    return dc;
}

struct SpecStepBinding {
    std::string fn;
    MLModel* model = nil;
    MLDictionaryFeatureProvider* inputFP = nil;
    MLPredictionOptions* opts = nil;
    id directModel = nil;
    id directReq = nil;
    bool useDirect = false;

    bool init(const std::string& fnName, MLModel* m, SharedSpecTensor* inT, SharedSpecTensor* outT, std::string& errOut) {
        fn = fnName;
        model = m;
        useDirect = false;
        NSError* err = nil;
        inputFP = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
            @"x": [MLFeatureValue featureValueWithMultiArray:inT->array]
        } error:&err];
        if (!inputFP) { errOut = "FP err " + fn; return false; }
        NSString* outName = m.modelDescription.outputDescriptionsByName.allKeys.firstObject;
        opts = [MLPredictionOptions new];
        opts.outputBackings = @{outName: outT->array};
        return true;
    }

    bool initMulti(const std::string& fnName, MLModel* m,
                   const std::vector<std::pair<std::string, SharedSpecTensor*>>& ins,
                   SharedSpecTensor* outT, std::string& errOut) {
        fn = fnName;
        model = m;
        useDirect = false;
        NSError* err = nil;
        NSMutableDictionary* d = [NSMutableDictionary dictionaryWithCapacity:ins.size()];
        for (const auto& kv : ins) {
            d[@(kv.first.c_str())] = [MLFeatureValue featureValueWithMultiArray:kv.second->array];
        }
        inputFP = [[MLDictionaryFeatureProvider alloc] initWithDictionary:d error:&err];
        if (!inputFP) { errOut = "FP err " + fn; return false; }
        NSString* outName = m.modelDescription.outputDescriptionsByName.allKeys.firstObject;
        opts = [MLPredictionOptions new];
        opts.outputBackings = @{outName: outT->array};
        return true;
    }

    bool initDirect(const std::string& fnName, id dm, SharedSpecTensor* inT, SharedSpecTensor* outT, std::string& errOut) {
        const auto& dc = getDirectAneClasses();
        fn = fnName;
        directModel = dm;
        useDirect = true;
        IOSurfaceRef sIn = CVPixelBufferGetIOSurface(inT->pb);
        IOSurfaceRef sOut = CVPixelBufferGetIOSurface(outT->pb);
        id inObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(dc.clsSurf, sel_registerName("objectWithIOSurface:"), sIn);
        id outObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(dc.clsSurf, sel_registerName("objectWithIOSurface:"), sOut);
        directReq = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            dc.clsReq, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
            @[inObj], @[@0], @[outObj], @[@0], nil, nil, @0);
        if (!directReq) { errOut = "DirectANE req err " + fn; return false; }
        NSError* err = nil;
        BOOL okMap = ((BOOL(*)(id, SEL, id, BOOL, NSError**))objc_msgSend)(
            directModel, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), directReq, YES, &err);
        if (!okMap) {
            errOut = "DirectANE map " + fn + ": " + (err ? err.localizedDescription.UTF8String : "failed");
            return false;
        }
        return true;
    }

    bool run(std::string& errOut) const {
        NSError* err = nil;
        if (useDirect) {
            BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError**))objc_msgSend)(
                directModel, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, directReq, &err);
            if (!ok) {
                errOut = "DirectANE " + fn + ": " + (err ? err.localizedDescription.UTF8String : "failed");
                return false;
            }
            return true;
        }
        if (![model predictionFromFeatures:inputFP options:opts error:&err]) {
            errOut = "ANE " + fn + ": " + (err ? err.localizedDescription.UTF8String : "failed");
            return false;
        }
        return true;
    }
};

struct SpecAdaEntry {
    std::string name;
    int stage = 0;
    int channels = 0;
    float eps = 1e-5f;
    size_t fcW = 0, fcB = 0, alpha = 0;
    size_t gbOffset = 0;
};

struct SpecConvEntry {
    std::string name;
    int stage = 0;
    int channels = 0;
    int k = 0;
    int dilation = 1;
    size_t biasOff = 0;
    size_t invSmoothOff = SIZE_MAX;
};

struct SpecBranchBufs {
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> ping[2] = {nil, nil};    // time-domain [C, T_stride] half
    id<MTLBuffer> part = nil;              // per-tile stats [C, S_cap] float4
    id<MTLBuffer> ss = nil;                // [32, C] float2
    id<MTLBuffer> tilesBuf[2] = {nil, nil}; // TileDesc per conv (c1 vs c2)
    id<MTLBuffer> uttsBuf[2] = {nil, nil};  // UttRange per conv (with tile_lo/hi)
    std::unique_ptr<SharedSpecTensor> specIn;
    std::unique_ptr<SharedSpecTensor> specOut;
};

struct SpecRbPlan {
    int stage = 0;
    int channels = 0;
    int k = 0;
    bool isDirect = false;
    int hRows = 1;
    int wCols = 0;
    int sCap = 0;
    SpecBranchBufs* buf = nullptr;
    id<MTLBuffer> startBuf = nil;
    SpecStepBinding c1[3];
    SpecStepBinding c2[3];
    size_t gbOff1[3] = {};
    size_t gbOff2[3] = {};
    size_t biasOff1[3] = {};
    size_t biasOff2[3] = {};
    size_t invSmoothOff1[3] = {SIZE_MAX, SIZE_MAX, SIZE_MAX};
    size_t invSmoothOff2[3] = {SIZE_MAX, SIZE_MAX, SIZE_MAX};
    float eps1[3] = {};
    float eps2[3] = {};
    int dil1[3] = {1, 3, 5};
};

struct AneFftBucket {
    int t0Max = 0;
    int t1Max = 0;
    int t2Max = 0;
    int s0Cap = 0;
    int s1Cap = 0;
    int maxUtts = 32;
    id<MTLCommandQueue> queues[4] = {nil, nil, nil, nil}; // per-bucket private Metal queues (zero 2W HoL blocking!)
    std::vector<uint8_t> metaBlob;
    id<MTLBuffer> metaMtl = nil; // entire ane_fft_meta.bin on GPU (biases, ups, nc0, nc1, post)!
    id<MTLBuffer> gbAll = nil;   // [48 layers x 32 utts x C] float2

    // Aux offsets into metaMtl
    size_t upsW16[2] = {}, upsB[2] = {};
    size_t ncW[2] = {}, ncB[2] = {};
    size_t postW = 0, postB = 0;

    std::vector<SpecAdaEntry> adain;
    std::unordered_map<std::string, size_t> adaIdx;
    std::unordered_map<std::string, SpecConvEntry> convs;
    std::unordered_map<std::string, MLModel*> models;
    std::unordered_map<std::string, id> directModels;
    bool useDirect = false;

    ~AneFftBucket() {
        auto unmapPlan = [](SpecRbPlan& pl) {
            for (int j = 0; j < 3; ++j) {
                if (pl.c1[j].useDirect && pl.c1[j].directModel && pl.c1[j].directReq) {
                    ((void(*)(id, SEL, id))objc_msgSend)(pl.c1[j].directModel, sel_registerName("unmapIOSurfacesWithRequest:"), pl.c1[j].directReq);
                }
                if (pl.c2[j].useDirect && pl.c2[j].directModel && pl.c2[j].directReq) {
                    ((void(*)(id, SEL, id))objc_msgSend)(pl.c2[j].directModel, sel_registerName("unmapIOSurfacesWithRequest:"), pl.c2[j].directReq);
                }
            }
        };
        if (useDirect) {
            unmapPlan(planNr0);
            unmapPlan(planNr1);
            for (int i = 0; i < 6; ++i) unmapPlan(planRb[i]);
            if (hasUps1Ane && ups1Step.useDirect && ups1Step.directModel && ups1Step.directReq) {
                ((void(*)(id, SEL, id))objc_msgSend)(ups1Step.directModel, sel_registerName("unmapIOSurfacesWithRequest:"), ups1Step.directReq);
            }
            if (hasNc0Ane && nc0Step.useDirect && nc0Step.directModel && nc0Step.directReq) {
                ((void(*)(id, SEL, id))objc_msgSend)(nc0Step.directModel, sel_registerName("unmapIOSurfacesWithRequest:"), nc0Step.directReq);
            }
            if (hasUps0Ane && ups0Step.useDirect && ups0Step.directModel && ups0Step.directReq) {
                ((void(*)(id, SEL, id))objc_msgSend)(ups0Step.directModel, sel_registerName("unmapIOSurfacesWithRequest:"), ups0Step.directReq);
            }
        }
        for (auto& kv : directModels) {
            if (kv.second) {
                NSError* err = nil;
                ((BOOL(*)(id, SEL, unsigned int, NSError**))objc_msgSend)(
                    kv.second, sel_registerName("unloadWithQoS:error:"), 21u, &err);
            }
        }
    }

    // Time-domain buffers
    id<MTLBuffer> x0Buf = nil;      // [512, t0Max] half
    id<MTLBuffer> x0Nlc = nil;      // [t0Max, 512] half
    id<MTLBuffer> ym0 = nil;        // [t0Max, 20*256] half
    id<MTLBuffer> harNlc = nil;     // [t2Max, 22] half (staging for GPU prep)
    id<MTLBuffer> harBuf = nil;     // [22, t2Max] half
    id<MTLBuffer> onesBuf = nil;    // [256] float = 1.0f (default invSmooth)
    id<MTLBuffer> xs0Buf = nil;     // [256, t1Max] half
    id<MTLBuffer> x1Buf = nil;      // [256, t1Max] half
    id<MTLBuffer> s0Out = nil;      // [256, t1Max] half
    id<MTLBuffer> s0Nlc = nil;      // [t1Max, 256] half
    id<MTLBuffer> ym1 = nil;        // [t1Max, 12*128] half
    id<MTLBuffer> xs1Buf = nil;     // [128, t2Max] half
    id<MTLBuffer> x2Buf = nil;      // [128, t2Max] half
    id<MTLBuffer> s1Out = nil;      // [128, t2Max] half
    id<MTLBuffer> logitsBuf = nil;  // [22, t2Max] float32
    id<MTLBuffer> outAudioBuf = nil;// [t0Max * 300] float32 (GPU iSTFT output)
    id<MTLBuffer> postWSgBuf = nil; // [7, 16, 3, 8, 8] float32 (pre-packed conv_post weights)
    id<MTLBuffer> baseUttsBuf = nil;// [32] UttRangeHost
    id<MTLBuffer> f0GpuBuf = nil;   // [t0Max] float32 (for GPU source+STFT)
    id<MTLBuffer> phaseGpuBuf = nil;// [t0Max * 9] float32 (for GPU source+STFT)
    id<MTLBuffer> sigBuf = nil;     // [t0Max * 300 + 32 * 24] float32 Private (GPU harmonic source)
    id<MTLBuffer> srcDescsBuf = nil;// [32] SrcUttDescHost

    // Branch buffers: 3 for Stage 0 (br0[0] reused by nr0), 4 for Stage 1 (br1[0] reused by nr1 -> wait: nr1 overlaps Stage 0! So give nr1 its own SpecBranchBufs!)
    SpecBranchBufs brNr0, brNr1;
    SpecBranchBufs brS0[3];
    SpecBranchBufs brS1[3];

    SpecRbPlan planNr0, planNr1;
    SpecRbPlan planRb[6];

    // Optional polyphase ANE ups1, nc0, ups0 (eliminates GPU MPS ups0/ups1 + scalar GPU nc0!)
    bool hasUps1Ane = false;
    int ups1H = 1, ups1W = 0;
    std::unique_ptr<SharedSpecTensor> ups1In;
    std::unique_ptr<SharedSpecTensor> ups1Out;
    SpecStepBinding ups1Step;

    bool hasNc0Ane = false;
    int nc0H = 1, nc0W = 0;
    std::unique_ptr<SharedSpecTensor> nc0In;
    std::unique_ptr<SharedSpecTensor> nc0Out;
    SpecStepBinding nc0Step;

    bool hasUps0Ane = false;
    int ups0H = 1, ups0W = 0;
    std::unique_ptr<SharedSpecTensor> ups0In;
    std::unique_ptr<SharedSpecTensor> ups0Out;
    SpecStepBinding ups0Step;

    // Optional single-dispatch Stage-0 D1 (nc0 + nr0 + ups0 + add) for short latency buckets (T0max <= 400)
    bool hasS0PreAne = false;
    int s0PreT0 = 0, s0PreT1 = 0;
    MLModel* s0PreModel = nil;
    std::unique_ptr<SharedSpecTensor> d1X0In, d1HarIn, d1SIn, d1MaskIn, d1InvfIn, d1Out;
    SpecStepBinding s0PreStep;

    std::mutex callMutex;
};

struct AneFftItem {
    const float* xpre_nlc;   // [valid_xpre, 512]
    int valid_xpre;
    const float* har_nlc;    // [har_frames, 22]
    int har_frames;
    const float* style128;   // [128]
    float* out_audio;        // [valid_xpre * 300]
};

// Versioned extended item supporting mixed FP32, pre-activated FP16, and GPU-source modes:
//   is_f16 == 0: f32 raw xpre + f32 har
//   is_f16 == 1: f16 pre-activated xpre + f16 har
//   is_f16 == 2: f16 pre-activated xpre + f32 har
//   is_f16 == 3: f16 pre-activated xpre + f32 f0 -> GPU source_sig_gpu + stft_har_gpu (0 host har!)
struct AneFftItemEx {
    const float* xpre_nlc;       // non-null when is_f16 == 0
    const uint16_t* xpre_f16;    // non-null when is_f16 in {1, 2, 3} (already leaky_relu(0.1)'d!)
    int valid_xpre;
    const float* har_nlc;        // non-null when is_f16 in {0, 2}
    const uint16_t* har_f16;     // non-null when is_f16 == 1
    int har_frames;
    const float* style128;       // [128]
    float* out_audio;            // [valid_xpre * 300]
    int is_f16;
    const float* f0_arr;         // non-null when is_f16 == 3 ([valid_xpre] f32)
    const float* lin_w9;         // non-null when is_f16 == 3 ([9] f32)
    float lin_b;                 // used when is_f16 == 3
    uint64_t seed;               // used when is_f16 == 3
};

static char* dupErrFft(const std::string& s) {
    char* p = (char*)std::malloc(s.size() + 1);
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

static bool initBranchBufs(SpecBranchBufs& br, id<MTLDevice> dev, id<MTLCommandQueue> q, int C, int T_stride,
                           bool isDirect, int H_rows, int W_cols, int S_cap, std::string& errOut) {
    br.queue = q;
    size_t tdBytes = size_t(C) * T_stride * 2;
    br.ping[0] = [dev newBufferWithLength:tdBytes options:MTLResourceStorageModePrivate];
    br.ping[1] = [dev newBufferWithLength:tdBytes options:MTLResourceStorageModePrivate];
    br.part = [dev newBufferWithLength:size_t(C) * S_cap * 16 options:MTLResourceStorageModePrivate];
    br.ss = [dev newBufferWithLength:size_t(32) * C * 8 options:MTLResourceStorageModePrivate];
    br.tilesBuf[0] = [dev newBufferWithLength:size_t(S_cap) * sizeof(TileDescHost) options:MTLResourceStorageModeShared];
    br.tilesBuf[1] = [dev newBufferWithLength:size_t(S_cap) * sizeof(TileDescHost) options:MTLResourceStorageModeShared];
    br.uttsBuf[0] = [dev newBufferWithLength:32 * sizeof(UttRangeHost) options:MTLResourceStorageModeShared];
    br.uttsBuf[1] = [dev newBufferWithLength:32 * sizeof(UttRangeHost) options:MTLResourceStorageModeShared];
    br.specIn = std::make_unique<SharedSpecTensor>();
    br.specOut = std::make_unique<SharedSpecTensor>();
    const int cTot = isDirect ? C : (32 * 2 * C);
    if (!br.specIn->init2d(dev, cTot, H_rows, W_cols, errOut)) return false;
    if (!br.specOut->init2d(dev, cTot, H_rows, W_cols, errOut)) return false;
    if (br.specIn->rowStride < W_cols || br.specOut->rowStride < W_cols) {
        errOut = "IOSurface rowStride < W_cols";
        return false;
    }
    return br.ping[0] && br.ping[1] && br.part && br.ss &&
           br.tilesBuf[0] && br.tilesBuf[1] && br.uttsBuf[0] && br.uttsBuf[1];
}

// Build TileDesc + UttRange tile spans for (stage, k, dilation) across packed utterances.
// Uses time-major (interleaved-phase) ordering for d > 1 so neighboring SIMD groups touch
// complementary samples in the same 128-byte cache lines!
static uint32_t buildTiles(const UttRangeHost* baseUtts, int nUtts, int stage, int k, int d,
                           TileDescHost* outTiles, UttRangeHost* outUtts, uint32_t sCap) {
    uint32_t pad = uint32_t((k - 1) / 2);
    uint32_t m_step = uint32_t(64 - k + 1);
    uint32_t cur = 0;
    for (int u = 0; u < nUtts; ++u) {
        outUtts[u] = baseUtts[u];
        outUtts[u].tile_lo = cur;
        int t_lo = int(stage == 0 ? baseUtts[u].start1 : baseUtts[u].start2);
        int len = int(stage == 0 ? baseUtts[u].len1 : baseUtts[u].len2);
        int t_hi = t_lo + len;
        int maxNt = 0;
        for (int p = 0; p < d; ++p) {
            int lp = (len - p + d - 1) / d;
            if (lp > 0) maxNt = std::max(maxNt, (lp + int(m_step) - 1) / int(m_step));
        }
        for (int j = 0; j < maxNt; ++j) {
            for (int p = 0; p < d; ++p) {
                int lp = (len - p + d - 1) / d;
                if (lp <= 0) continue;
                int nt = (lp + int(m_step) - 1) / int(m_step);
                if (j >= nt) continue;
                if (cur >= sCap) return 0xFFFFFFFFu;
                TileDescHost td;
                td.utt = uint32_t(u);
                td.base_t = t_lo + p + j * int(m_step) * d;
                td.t_lo = t_lo;
                td.t_hi = t_hi;
                td.d = uint32_t(d);
                td.pad = pad;
                td.m_step = m_step;
                td.pad0 = 0;
                outTiles[cur++] = td;
            }
        }
        outUtts[u].tile_hi = cur;
    }
    return cur;
}

static uint32_t countTiles(const UttRangeHost* baseUtts, int nUtts, int stage, int k, int d) {
    uint32_t m_step = uint32_t(64 - k + 1);
    uint32_t cur = 0;
    for (int u = 0; u < nUtts; ++u) {
        int len = int(stage == 0 ? baseUtts[u].len1 : baseUtts[u].len2);
        for (int p = 0; p < d; ++p) {
            int lp = (len - p + d - 1) / d;
            if (lp > 0) cur += uint32_t((lp + int(m_step) - 1) / int(m_step));
        }
    }
    return cur;
}

// Build 64-output DirectTile descriptors for 1D-as-2D phase-packed direct conv [1, C, H, W].
// Guarantees `col_valid` is always even (100% coalesced half2 access) and every segment has
// `pad` left/right halo columns with zero cross-phase or cross-utterance leakage.
static uint32_t buildDirectTiles(const UttRangeHost* baseUtts, int nUtts, int stage, int k, int d,
                                 int H, int W, TileDescHost* outTiles, UttRangeHost* outUtts, uint32_t sCap) {
    const int pad = (k - 1) / 2;
    uint32_t cur = 0;
    int curR = 0;
    int curCol = 0;
    for (int u = 0; u < nUtts; ++u) {
        uint32_t tileStart = cur;
        if (outUtts) {
            outUtts[u] = baseUtts[u];
            outUtts[u].tile_lo = cur;
        }
        int t_lo = int(stage == 0 ? baseUtts[u].start1 : baseUtts[u].start2);
        int len = int(stage == 0 ? baseUtts[u].len1 : baseUtts[u].len2);
        int t_hi = t_lo + len;
        for (int p = 0; p < d; ++p) {
            int lp = (len - p + d - 1) / d;
            if (lp <= 0) continue;
            int pos = 0;
            while (pos < lp) {
                if (((curCol + pad) & 1) != 0) curCol += 1;
                int avail = W - curCol - 2 * pad;
                if (avail < 1) {
                    curR += 1;
                    curCol = ((pad & 1) != 0) ? 1 : 0;
                    if (curR >= H) return 0xFFFFFFFFu;
                    avail = W - curCol - 2 * pad;
                    if (avail < 1) return 0xFFFFFFFFu;
                }
                int take = std::min(lp - pos, avail);
                for (int off = 0; off < take; off += 64) {
                    int mLen = std::min(64, take - off);
                    bool isFirst = (off == 0);
                    bool isLast = (off + mLen == take);
                    int colValid = curCol + pad + off;
                    if (cur >= sCap) return 0xFFFFFFFFu;
                    if (outTiles) {
                        TileDescHost td;
                        td.utt = uint32_t(u);
                        td.base_t = t_lo + p + (pos + off) * d;
                        td.t_lo = t_lo;
                        td.t_hi = t_hi;
                        td.d = uint32_t(d);
                        td.pad = uint32_t(pad);
                        td.m_step = uint32_t(mLen);
                        td.pad0 = uint32_t(colValid) | (uint32_t(curR) << 16) |
                                  (isFirst ? 0x40000000u : 0u) | (isLast ? 0x80000000u : 0u);
                        outTiles[cur] = td;
                    }
                    cur++;
                }
                curCol += take + 2 * pad;
                pos += take;
            }
        }
        if (outTiles && cur > tileStart) {
            // Time-major tile ordering across dilation phases (p=0..d-1): adjacent SIMDs in the
            // same threadgroup access the exact same 128-byte cache lines in x/y instead of
            // thrashing DRAM with phase-major stride-3/5 scatter/gather!
            std::sort(outTiles + tileStart, outTiles + cur, [](const TileDescHost& a, const TileDescHost& b) {
                return a.base_t < b.base_t;
            });
        }
        if (outUtts) outUtts[u].tile_hi = cur;
    }
    return cur;
}

extern "C" {

AneFftBucket* ane_fft_bucket_load(const char* dir_c, const char* cache_dir_c, int t0_max, char** err_out) {
    @autoreleasepool {
        auto& ms = getFftMetal();
        if (!ms.initError.empty()) { if (err_out) *err_out = dupErrFft(ms.initError); return nullptr; }
        NSString* dir = @(dir_c);
        NSString* cacheDir = cache_dir_c ? @(cache_dir_c) : dir;
        NSData* pdata = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"ane_fft_plan.json"]];
        if (!pdata) { if (err_out) *err_out = dupErrFft("failed to read ane_fft_plan.json"); return nullptr; }
        NSError* err = nil;
        NSDictionary* plan = [NSJSONSerialization JSONObjectWithData:pdata options:0 error:&err];
        if (!plan) { if (err_out) *err_out = dupErrFft("invalid ane_fft_plan.json"); return nullptr; }

        NSDictionary* bInfo = nil;
        for (NSDictionary* bd in plan[@"buckets"]) {
            if ([bd[@"t0_max"] intValue] == t0_max) { bInfo = bd; break; }
        }
        if (!bInfo) { if (err_out) *err_out = dupErrFft("no bucket matching t0_max"); return nullptr; }

        auto* b = new AneFftBucket();
        b->t0Max = t0_max;
        b->t1Max = t0_max * 10;
        b->t2Max = t0_max * 60 + 64; // room for +1 per utterance up to 32 packed utterances
        b->s0Cap = [bInfo[@"s0"] intValue];
        b->s1Cap = [bInfo[@"s1"] intValue];
        b->maxUtts = bInfo[@"max_utts"] ? std::min(32, std::max(1, [bInfo[@"max_utts"] intValue])) : 32;

        NSData* mdata = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"ane_fft_meta.bin"]];
        if (!mdata) { delete b; if (err_out) *err_out = dupErrFft("failed to read ane_fft_meta.bin"); return nullptr; }
        b->metaBlob.resize(mdata.length);
        std::memcpy(b->metaBlob.data(), mdata.bytes, mdata.length);
        b->metaMtl = [ms.device newBufferWithBytes:b->metaBlob.data() length:b->metaBlob.size() options:MTLResourceStorageModeShared];

        NSDictionary* aux = plan[@"aux"];
        for (int i = 0; i < 2; ++i) {
            NSDictionary* u = aux[[NSString stringWithFormat:@"ups%d", i]];
            b->upsW16[i] = [u[@"w_f16"] unsignedLongValue];
            b->upsB[i] = [u[@"b_f32"] unsignedLongValue];
            NSDictionary* nc = aux[[NSString stringWithFormat:@"nc%d", i]];
            b->ncW[i] = [nc[@"w_f32"] unsignedLongValue];
            b->ncB[i] = [nc[@"b_f32"] unsignedLongValue];
        }
        b->postW = [aux[@"post"][@"w_f32"] unsignedLongValue];
        b->postB = [aux[@"post"][@"b_f32"] unsignedLongValue];

        size_t totalGb = 0;
        const size_t metaLen = b->metaBlob.size();
        for (NSDictionary* e in plan[@"adain"]) {
            SpecAdaEntry ae;
            ae.name = [e[@"name"] UTF8String];
            ae.stage = [e[@"stage"] intValue];
            ae.channels = [e[@"channels"] intValue];
            ae.eps = [e[@"eps"] floatValue];
            ae.fcW = [e[@"fc_w"] unsignedLongValue];
            ae.fcB = [e[@"fc_b"] unsignedLongValue];
            ae.alpha = [e[@"alpha"] unsignedLongValue];
            if (ae.channels <= 0 || ae.channels > 256 || !std::isfinite(ae.eps) || ae.eps < 0.0f) {
                delete b;
                if (err_out) *err_out = dupErrFft("invalid adain channels/eps in ane_fft_plan.json");
                return nullptr;
            }
            size_t fcWBytes = size_t(2 * ae.channels) * 128 * sizeof(float);
            size_t fcBBytes = size_t(2 * ae.channels) * sizeof(float);
            size_t alBytes = size_t(ae.channels) * sizeof(float);
            if (ae.fcW > metaLen || metaLen - ae.fcW < fcWBytes ||
                ae.fcB > metaLen || metaLen - ae.fcB < fcBBytes ||
                ae.alpha > metaLen || metaLen - ae.alpha < alBytes) {
                delete b;
                if (err_out) *err_out = dupErrFft("adain offset out of bounds in ane_fft_meta.bin");
                return nullptr;
            }
            ae.gbOffset = totalGb;
            size_t sz = size_t(32) * size_t(ae.channels) * 8; // 32 utts * C * float2
            totalGb += (sz + 255) & ~size_t(255);
            b->adaIdx[ae.name] = b->adain.size();
            b->adain.push_back(ae);
        }
        b->gbAll = [ms.device newBufferWithLength:std::max(totalGb, size_t(256)) options:MTLResourceStorageModeShared];

        for (NSDictionary* c in plan[@"convs"]) {
            SpecConvEntry ce;
            ce.name = [c[@"name"] UTF8String];
            ce.stage = [c[@"stage"] intValue];
            ce.channels = [c[@"channels"] intValue];
            ce.k = [c[@"k"] intValue];
            ce.dilation = [c[@"dilation"] intValue];
            ce.biasOff = [c[@"bias"] unsignedLongValue];
            ce.invSmoothOff = c[@"inv_smooth"] ? [c[@"inv_smooth"] unsignedLongValue] : SIZE_MAX;
            b->convs[ce.name] = ce;
        }

        // Locate or compile content-addressed ane_fft_t{t0_max}[_{plan_hash}].mlmodelc
        NSString* pkgName = bInfo[@"package"];
        NSString* planHash = bInfo[@"plan_hash"];
        BOOL hasHash = (planHash && [planHash length] > 0);
        NSString* baseStem = [pkgName stringByDeletingPathExtension];
        NSString* mlcName = [baseStem stringByAppendingPathExtension:@"mlmodelc"];
        NSString* cacheMlcName = hasHash
            ? [NSString stringWithFormat:@"%@_%@.mlmodelc", baseStem, planHash]
            : mlcName;
        NSString* mlcHashedInDir = [dir stringByAppendingPathComponent:cacheMlcName];
        NSString* mlcInDir = [dir stringByAppendingPathComponent:mlcName];
        NSString* mlcInCache = [cacheDir stringByAppendingPathComponent:cacheMlcName];
        NSFileManager* fm = [NSFileManager defaultManager];
        NSString* pkg = [dir stringByAppendingPathComponent:pkgName];
        BOOL hasPkg = [fm fileExistsAtPath:pkg];
        NSString* modelPath = nil;
        auto isFresh = [&](NSString* candidate) -> BOOL {
            if (![fm fileExistsAtPath:candidate]) return NO;
            if (!hasPkg) return YES;
            NSDate* dPkg = [fm attributesOfItemAtPath:pkg error:nil][NSFileModificationDate];
            NSDate* dCan = [fm attributesOfItemAtPath:candidate error:nil][NSFileModificationDate];
            if (dPkg && dCan && [dPkg compare:dCan] == NSOrderedDescending) return NO;
            return YES;
        };
        if (hasHash && [fm fileExistsAtPath:mlcHashedInDir]) {
            modelPath = mlcHashedInDir;
        } else if (hasHash && [fm fileExistsAtPath:mlcInCache]) {
            modelPath = mlcInCache;
        } else if ((!hasHash || !hasPkg) && isFresh(mlcInDir)) {
            modelPath = mlcInDir;
        } else if (!hasHash && isFresh(mlcInCache)) {
            modelPath = mlcInCache;
        } else {
            [fm createDirectoryAtPath:cacheDir withIntermediateDirectories:YES attributes:nil error:nil];
            NSURL* tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkg] error:&err];
            if (!tmp) {
                delete b;
                if (err_out) *err_out = dupErrFft(std::string("compileModelAtURL failed: ") + (err ? err.localizedDescription.UTF8String : ""));
                return nullptr;
            }
            NSError* moveErr = nil;
            if (![fm moveItemAtURL:tmp toURL:[NSURL fileURLWithPath:mlcInCache] error:&moveErr]) {
                // Another process may have concurrently installed the exact same content-addressed bundle.
                [fm removeItemAtURL:tmp error:nil];
                if (![fm fileExistsAtPath:mlcInCache]) {
                    delete b;
                    if (err_out) *err_out = dupErrFft(std::string("install compiled model failed: ") + (moveErr ? moveErr.localizedDescription.UTF8String : ""));
                    return nullptr;
                }
            }
            modelPath = mlcInCache;
        }

        NSDictionary* ups1AneDict = bInfo[@"ups1_ane"];
        if (ups1AneDict) {
            b->hasUps1Ane = true;
            b->ups1H = std::max(1, [ups1AneDict[@"h"] intValue]);
            b->ups1W = [ups1AneDict[@"w"] intValue];
        }
        NSDictionary* nc0AneDict = bInfo[@"nc0_ane"];
        if (nc0AneDict) {
            b->hasNc0Ane = true;
            b->nc0H = std::max(1, [nc0AneDict[@"h"] intValue]);
            b->nc0W = [nc0AneDict[@"w"] intValue];
        }
        NSDictionary* ups0AneDict = bInfo[@"ups0_ane"];
        if (ups0AneDict) {
            b->hasUps0Ane = true;
            b->ups0H = std::max(1, [ups0AneDict[@"h"] intValue]);
            b->ups0W = [ups0AneDict[@"w"] intValue];
        }
        NSDictionary* s0PreDict = bInfo[@"s0_pre_ane"];
        if (s0PreDict) {
            b->hasS0PreAne = true;
            b->s0PreT0 = [s0PreDict[@"t0_in"] intValue];
            b->s0PreT1 = [s0PreDict[@"t1"] intValue];
        }
        std::vector<std::string> allFnNames;
        allFnNames.reserve(b->convs.size() + 3);
        for (const auto& kv : b->convs) allFnNames.push_back(kv.first);
        if (b->hasUps1Ane) allFnNames.push_back("ups1");
        if (b->hasNc0Ane) allFnNames.push_back("nc0");
        if (b->hasUps0Ane) allFnNames.push_back("ups0");

        const bool wantDirect = []() {
            const char* e = std::getenv("KOKORO_ANE_DIRECT");
            return e && std::strcmp(e, "1") == 0;
        }();
        bool loadedDirect = false;
        if (wantDirect && getDirectAneClasses().ready) {
            const auto& dc = getDirectAneClasses();
            NSString* absModelPath = [[NSURL fileURLWithPath:modelPath] URLByStandardizingPath].path;
            NSString* milPath = [absModelPath stringByAppendingPathComponent:@"model.mil"];
            NSString* weightPath = [absModelPath stringByAppendingPathComponent:@"weights/weight.bin"];
            NSString* milFull = [NSString stringWithContentsOfFile:milPath encoding:NSUTF8StringEncoding error:&err];
            NSData* realW = [NSData dataWithContentsOfFile:weightPath options:NSDataReadingMappedIfSafe error:&err];
            if (milFull && realW) {
                loadedDirect = true;
                NSDictionary* wDict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": realW}};
                for (const auto& fnName : allFnNames) {
                    NSString* fnNs = @(fnName.c_str());
                    NSString* needle = [NSString stringWithFormat:@"func %@<", fnNs];
                    NSRange rFn = [milFull rangeOfString:needle];
                    if (rFn.location == NSNotFound) { loadedDirect = false; break; }
                    NSRange rEnd = [milFull rangeOfString:@"} ->" options:0 range:NSMakeRange(rFn.location, milFull.length - rFn.location)];
                    if (rEnd.location == NSNotFound) { loadedDirect = false; break; }
                    NSRange rSemi = [milFull rangeOfString:@";" options:0 range:NSMakeRange(rEnd.location, milFull.length - rEnd.location)];
                    if (rSemi.location == NSNotFound) { loadedDirect = false; break; }
                    NSString* fnBody = [[milFull substringWithRange:NSMakeRange(rFn.location, rSemi.location - rFn.location + 1)]
                                        stringByReplacingOccurrencesOfString:needle withString:@"func main<"];
                    NSString* milOne = [NSString stringWithFormat:
                        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3520.4.1\"}, {\"coremlc-version\", \"3520.5.1\"}})]\n{\n    %@\n}\n",
                        fnBody];
                    NSData* milData = [milOne dataUsingEncoding:NSUTF8StringEncoding];
                    id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(dc.clsDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, wDict, nil);
                    id inMem = desc ? ((id(*)(id, SEL, id))objc_msgSend)(dc.clsInMem, sel_registerName("inMemoryModelWithDescriptor:"), desc) : nil;
                    if (!inMem) { loadedDirect = false; break; }
                    BOOL exists = ((BOOL(*)(id, SEL))objc_msgSend)(inMem, sel_registerName("compiledModelExists"));
                    if (!exists) {
                        NSString* hexId = ((id(*)(id, SEL))objc_msgSend)(inMem, sel_registerName("hexStringIdentifier"));
                        NSString* tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
                        NSString* tmpWDir = [tmpDir stringByAppendingPathComponent:@"weights"];
                        [fm createDirectoryAtPath:tmpWDir withIntermediateDirectories:YES attributes:nil error:nil];
                        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
                        NSString* dstW = [tmpWDir stringByAppendingPathComponent:@"weight.bin"];
                        unlink(dstW.UTF8String);
                        if (symlink(weightPath.UTF8String, dstW.UTF8String) != 0) {
                            [realW writeToFile:dstW atomically:YES];
                        }
                        if (!((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(inMem, sel_registerName("compileWithQoS:options:error:"), 21u, @{}, &err)) {
                            loadedDirect = false;
                            break;
                        }
                    }
                    if (!((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(inMem, sel_registerName("loadWithQoS:options:error:"), 21u, @{}, &err)) {
                        loadedDirect = false;
                        break;
                    }
                    b->directModels[fnName] = inMem;
                }
                if (!loadedDirect) {
                    for (auto& kv : b->directModels) {
                        if (kv.second) ((BOOL(*)(id, SEL, unsigned int, NSError**))objc_msgSend)(kv.second, sel_registerName("unloadWithQoS:error:"), 21u, &err);
                    }
                    b->directModels.clear();
                }
            }
        }
        b->useDirect = loadedDirect;
        if (!loadedDirect) {
            NSURL* modelURL = [NSURL fileURLWithPath:modelPath];
            const size_t nFn = allFnNames.size();
            std::vector<MLModel*> loaded(nFn, nil);
            std::vector<std::string> loadErrs(nFn);
            auto* loadedPtr = loaded.data();
            auto* errsPtr = loadErrs.data();
            const auto* namesPtr = allFnNames.data();
            dispatch_apply(nFn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                @autoreleasepool {
                    NSError* lerr = nil;
                    MLModelConfiguration* cfg = [MLModelConfiguration new];
                    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    cfg.functionName = @(namesPtr[i].c_str());
                    MLModel* m = [MLModel modelWithContentsOfURL:modelURL configuration:cfg error:&lerr];
                    if (!m) {
                        errsPtr[i] = "load " + namesPtr[i] + ": " + (lerr ? lerr.localizedDescription.UTF8String : "");
                    } else {
                        loadedPtr[i] = m;
                    }
                }
            });
            for (size_t i = 0; i < nFn; ++i) {
                if (!loaded[i]) {
                    std::string em = loadErrs[i].empty() ? ("load " + allFnNames[i] + " failed") : loadErrs[i];
                    delete b;
                    if (err_out) *err_out = dupErrFft(em);
                    return nullptr;
                }
                b->models[allFnNames[i]] = loaded[i];
            }
        }

        // Allocate time-domain buffers (GPU-only intermediates use Private storage to stay hot in GPU L2/SLC!)
        b->x0Buf = [ms.device newBufferWithLength:size_t(512) * b->t0Max * 2 options:MTLResourceStorageModePrivate];
        b->x0Nlc = [ms.device newBufferWithLength:size_t(b->t0Max) * 512 * 2 options:MTLResourceStorageModeShared];
        b->ym0 = [ms.device newBufferWithLength:size_t(b->t0Max) * 20 * 256 * 2 options:MTLResourceStorageModePrivate];
        b->harNlc = [ms.device newBufferWithLength:size_t(b->t2Max) * 22 * 2 options:MTLResourceStorageModeShared];
        b->harBuf = [ms.device newBufferWithLength:size_t(22) * b->t2Max * 2 options:MTLResourceStorageModePrivate];
        {
            std::vector<float> ones(512, 1.0f);
            b->onesBuf = [ms.device newBufferWithBytes:ones.data() length:ones.size() * sizeof(float) options:MTLResourceStorageModeShared];
        }
        b->xs0Buf = [ms.device newBufferWithLength:size_t(256) * b->t1Max * 2 options:MTLResourceStorageModePrivate];
        b->x1Buf = [ms.device newBufferWithLength:size_t(256) * b->t1Max * 2 options:MTLResourceStorageModePrivate];
        b->s0Out = [ms.device newBufferWithLength:size_t(256) * b->t1Max * 2 options:MTLResourceStorageModePrivate];
        b->s0Nlc = [ms.device newBufferWithLength:size_t(b->t1Max) * 256 * 2 options:MTLResourceStorageModePrivate];
        b->ym1 = [ms.device newBufferWithLength:size_t(b->t1Max) * 12 * 128 * 2 options:MTLResourceStorageModePrivate];
        b->xs1Buf = [ms.device newBufferWithLength:size_t(128) * b->t2Max * 2 options:MTLResourceStorageModePrivate];
        b->x2Buf = [ms.device newBufferWithLength:size_t(128) * b->t2Max * 2 options:MTLResourceStorageModePrivate];
        b->s1Out = [ms.device newBufferWithLength:size_t(128) * b->t2Max * 2 options:MTLResourceStorageModePrivate];
        b->logitsBuf = [ms.device newBufferWithLength:size_t(22) * b->t2Max * 4 options:MTLResourceStorageModeShared];
        b->outAudioBuf = [ms.device newBufferWithLength:size_t(b->t0Max) * 300 * 4 options:MTLResourceStorageModeShared];
        b->baseUttsBuf = [ms.device newBufferWithLength:32 * sizeof(UttRangeHost) options:MTLResourceStorageModeShared];
        b->f0GpuBuf = [ms.device newBufferWithLength:size_t(b->t0Max) * sizeof(float) options:MTLResourceStorageModeShared];
        b->phaseGpuBuf = [ms.device newBufferWithLength:size_t(b->t0Max) * 9 * sizeof(float) options:MTLResourceStorageModeShared];
        b->sigBuf = [ms.device newBufferWithLength:(size_t(b->t0Max) * 300 + 32 * 24) * sizeof(float) options:MTLResourceStorageModePrivate];
        b->srcDescsBuf = [ms.device newBufferWithLength:32 * sizeof(SrcUttDescHost) options:MTLResourceStorageModeShared];
        if (!b->x0Buf || !b->x0Nlc || !b->ym0 || !b->harNlc || !b->harBuf || !b->onesBuf || !b->xs0Buf || !b->x1Buf ||
            !b->s0Out || !b->s0Nlc || !b->ym1 || !b->xs1Buf || !b->x2Buf || !b->s1Out ||
            !b->logitsBuf || !b->outAudioBuf || !b->baseUttsBuf || !b->f0GpuBuf || !b->phaseGpuBuf ||
            !b->sigBuf || !b->srcDescsBuf || !b->metaMtl || !b->gbAll) {
            delete b;
            if (err_out) *err_out = dupErrFft("Metal buffer allocation failed");
            return nullptr;
        }
        // Pre-pack conv_post weights [22, 128, 7] -> [7, 16, 3, 8, 8] float32 for simdgroup_float8x8
        {
            const size_t postWBytes = size_t(22) * 128 * 7 * sizeof(float);
            if (b->postW > metaLen || metaLen - b->postW < postWBytes) {
                delete b;
                if (err_out) *err_out = dupErrFft("postW offset out of bounds in ane_fft_meta.bin");
                return nullptr;
            }
            std::vector<float> wSg(7 * 16 * 3 * 64, 0.0f);
            const float* wRaw = (const float*)(b->metaBlob.data() + b->postW);
            for (int k = 0; k < 7; ++k) {
                for (int cb = 0; cb < 16; ++cb) {
                    for (int ob = 0; ob < 3; ++ob) {
                        float* tile = wSg.data() + ((k * 16 + cb) * 3 + ob) * 64;
                        for (int lc = 0; lc < 8; ++lc) {
                            int ci = cb * 8 + lc;
                            for (int lo = 0; lo < 8; ++lo) {
                                int co = ob * 8 + lo;
                                if (co < 22) tile[lc * 8 + lo] = wRaw[(co * 128 + ci) * 7 + k];
                            }
                        }
                    }
                }
            }
            b->postWSgBuf = [ms.device newBufferWithBytes:wSg.data()
                                                  length:wSg.size() * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
            if (!b->postWSgBuf) {
                delete b;
                if (err_out) *err_out = dupErrFft("Metal postWSgBuf allocation failed");
                return nullptr;
            }
        }

        NSDictionary* rbCfgDict = bInfo[@"rb_cfg"];
        struct RbShape { bool isDirect; int h; int w; int sCap; };
        auto getRbShape = [&](const std::string& rbName, int stage) -> RbShape {
            int defS = (stage == 0) ? b->s0Cap : b->s1Cap;
            if (rbCfgDict) {
                NSDictionary* c = rbCfgDict[@(rbName.c_str())];
                if (c) {
                    bool isDir = [c[@"mode"] isEqualToString:@"direct"];
                    int h = [c[@"h"] intValue];
                    int w = [c[@"w"] intValue];
                    int sc = [c[@"s_cap"] intValue];
                    return {isDir, std::max(1, h), w, sc};
                }
            }
            return {false, 1, defS, defS};
        };

        std::string bErr;
        bool ok = true;
        for (int qi = 0; qi < 4; ++qi) {
            b->queues[qi] = [ms.device newCommandQueue];
            if (!b->queues[qi]) { bErr = "per-bucket Metal queue alloc failed"; ok = false; break; }
        }
        auto shNr0 = getRbShape("nr0", 0);
        auto shNr1 = getRbShape("nr1", 1);
        ok = ok && initBranchBufs(b->brNr0, ms.device, b->queues[0], 256, b->t1Max, shNr0.isDirect, shNr0.h, shNr0.w, shNr0.sCap, bErr);
        ok = ok && initBranchBufs(b->brNr1, ms.device, b->queues[3], 128, b->t2Max, shNr1.isDirect, shNr1.h, shNr1.w, shNr1.sCap, bErr);
        RbShape shS0[3], shS1[3];
        for (int j = 0; j < 3; ++j) {
            shS0[j] = getRbShape("rb" + std::to_string(j), 0);
            shS1[j] = getRbShape("rb" + std::to_string(3 + j), 1);
            ok = ok && initBranchBufs(b->brS0[j], ms.device, b->queues[j], 256, b->t1Max, shS0[j].isDirect, shS0[j].h, shS0[j].w, shS0[j].sCap, bErr);
            ok = ok && initBranchBufs(b->brS1[j], ms.device, b->queues[j], 128, b->t2Max, shS1[j].isDirect, shS1[j].h, shS1[j].w, shS1[j].sCap, bErr);
        }
        if (!ok) { delete b; if (err_out) *err_out = dupErrFft(bErr); return nullptr; }

        auto bindRb = [&](SpecRbPlan& pl, const std::string& rbName, int stage, int C, int k, RbShape sh, id<MTLBuffer> startB, SpecBranchBufs* br) -> bool {
            pl.stage = stage;
            pl.channels = C;
            pl.k = k;
            pl.isDirect = sh.isDirect;
            pl.hRows = sh.h;
            pl.wCols = sh.w;
            pl.sCap = sh.sCap;
            pl.startBuf = startB;
            pl.buf = br;
            for (int j = 0; j < 3; ++j) {
                std::string n1 = rbName + "_c1_" + std::to_string(j);
                std::string n2 = rbName + "_c2_" + std::to_string(j);
                if (b->useDirect) {
                    auto it1 = b->directModels.find(n1), it2 = b->directModels.find(n2);
                    if (it1 == b->directModels.end() || it2 == b->directModels.end()) { bErr = "missing direct model " + n1; return false; }
                    if (!pl.c1[j].initDirect(n1, it1->second, br->specIn.get(), br->specOut.get(), bErr)) return false;
                    if (!pl.c2[j].initDirect(n2, it2->second, br->specIn.get(), br->specOut.get(), bErr)) return false;
                } else {
                    auto it1 = b->models.find(n1), it2 = b->models.find(n2);
                    if (it1 == b->models.end() || it2 == b->models.end()) { bErr = "missing model " + n1; return false; }
                    if (!pl.c1[j].init(n1, it1->second, br->specIn.get(), br->specOut.get(), bErr)) return false;
                    if (!pl.c2[j].init(n2, it2->second, br->specIn.get(), br->specOut.get(), bErr)) return false;
                }
                auto ia1 = b->adaIdx.find(n1), ia2 = b->adaIdx.find(n2);
                auto ic1 = b->convs.find(n1), ic2 = b->convs.find(n2);
                if (ia1 == b->adaIdx.end() || ia2 == b->adaIdx.end() || ic1 == b->convs.end() || ic2 == b->convs.end()) {
                    bErr = "missing plan metadata for " + n1;
                    return false;
                }
                const auto& a1 = b->adain[ia1->second];
                const auto& a2 = b->adain[ia2->second];
                pl.gbOff1[j] = a1.gbOffset; pl.eps1[j] = a1.eps;
                pl.gbOff2[j] = a2.gbOffset; pl.eps2[j] = a2.eps;
                pl.biasOff1[j] = ic1->second.biasOff;
                pl.biasOff2[j] = ic2->second.biasOff;
                pl.invSmoothOff1[j] = ic1->second.invSmoothOff;
                pl.invSmoothOff2[j] = ic2->second.invSmoothOff;
            }
            return true;
        };

        ok = ok && bindRb(b->planNr0, "nr0", 0, 256, 7, shNr0, b->xs0Buf, &b->brNr0);
        ok = ok && bindRb(b->planNr1, "nr1", 1, 128, 11, shNr1, b->xs1Buf, &b->brNr1);
        const int ks[3] = {3, 7, 11};
        for (int j = 0; j < 3; ++j) {
            ok = ok && bindRb(b->planRb[j], "rb" + std::to_string(j), 0, 256, ks[j], shS0[j], b->x1Buf, &b->brS0[j]);
            ok = ok && bindRb(b->planRb[3 + j], "rb" + std::to_string(3 + j), 1, 128, ks[j], shS1[j], b->x2Buf, &b->brS1[j]);
        }
        if (ok && b->hasUps1Ane) {
            b->ups1In = std::make_unique<SharedSpecTensor>();
            b->ups1Out = std::make_unique<SharedSpecTensor>();
            ok = ok && b->ups1In->init2d(ms.device, 256, b->ups1H, b->ups1W, bErr);
            ok = ok && b->ups1Out->init2d(ms.device, 768, b->ups1H, b->ups1W, bErr);
            if (ok) {
                if (b->useDirect) {
                    auto it = b->directModels.find("ups1");
                    ok = (it != b->directModels.end()) && b->ups1Step.initDirect("ups1", it->second, b->ups1In.get(), b->ups1Out.get(), bErr);
                } else {
                    auto it = b->models.find("ups1");
                    ok = (it != b->models.end()) && b->ups1Step.init("ups1", it->second, b->ups1In.get(), b->ups1Out.get(), bErr);
                }
            }
        }
        if (ok && b->hasNc0Ane) {
            b->nc0In = std::make_unique<SharedSpecTensor>();
            b->nc0Out = std::make_unique<SharedSpecTensor>();
            ok = ok && b->nc0In->init2d(ms.device, 132, b->nc0H, b->nc0W, bErr);
            ok = ok && b->nc0Out->init2d(ms.device, 256, b->nc0H, b->nc0W, bErr);
            if (ok) {
                if (b->useDirect) {
                    auto it = b->directModels.find("nc0");
                    ok = (it != b->directModels.end()) && b->nc0Step.initDirect("nc0", it->second, b->nc0In.get(), b->nc0Out.get(), bErr);
                } else {
                    auto it = b->models.find("nc0");
                    ok = (it != b->models.end()) && b->nc0Step.init("nc0", it->second, b->nc0In.get(), b->nc0Out.get(), bErr);
                }
            }
        }
        if (ok && b->hasUps0Ane) {
            b->ups0In = std::make_unique<SharedSpecTensor>();
            b->ups0Out = std::make_unique<SharedSpecTensor>();
            ok = ok && b->ups0In->init2d(ms.device, 512, b->ups0H, b->ups0W, bErr);
            ok = ok && b->ups0Out->init2d(ms.device, 2560, b->ups0H, b->ups0W, bErr);
            if (ok) {
                if (b->useDirect) {
                    auto it = b->directModels.find("ups0");
                    ok = (it != b->directModels.end()) && b->ups0Step.initDirect("ups0", it->second, b->ups0In.get(), b->ups0Out.get(), bErr);
                } else {
                    auto it = b->models.find("ups0");
                    ok = (it != b->models.end()) && b->ups0Step.init("ups0", it->second, b->ups0In.get(), b->ups0Out.get(), bErr);
                }
            }
        }
        if (ok && b->hasS0PreAne) {
            NSURL* modelURL = [NSURL fileURLWithPath:modelPath];
            MLModelConfiguration* cfg = [MLModelConfiguration new];
            cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            cfg.functionName = @"s0_pre";
            b->s0PreModel = [MLModel modelWithContentsOfURL:modelURL configuration:cfg error:&err];
            if (!b->s0PreModel) {
                ok = false;
                bErr = std::string("load s0_pre: ") + (err ? err.localizedDescription.UTF8String : "");
            } else {
                b->d1X0In = std::make_unique<SharedSpecTensor>();
                b->d1HarIn = std::make_unique<SharedSpecTensor>();
                b->d1SIn = std::make_unique<SharedSpecTensor>();
                b->d1MaskIn = std::make_unique<SharedSpecTensor>();
                b->d1InvfIn = std::make_unique<SharedSpecTensor>();
                b->d1Out = std::make_unique<SharedSpecTensor>();
                ok = ok && b->d1X0In->init2d(ms.device, 512, 1, b->s0PreT0, bErr);
                ok = ok && b->d1HarIn->init2d(ms.device, 132, 1, b->s0PreT1, bErr);
                ok = ok && b->d1SIn->init2d(ms.device, 128, 1, 1, bErr);
                ok = ok && b->d1MaskIn->init2d(ms.device, 1, 1, b->s0PreT1, bErr);
                ok = ok && b->d1InvfIn->init2d(ms.device, 1, 1, 1, bErr);
                ok = ok && b->d1Out->init2d(ms.device, 256, 1, b->s0PreT1, bErr);
                if (ok) {
                    ok = b->s0PreStep.initMulti("s0_pre", b->s0PreModel, {
                        {"x0_in", b->d1X0In.get()},
                        {"har_poly", b->d1HarIn.get()},
                        {"s_in", b->d1SIn.get()},
                        {"mask", b->d1MaskIn.get()},
                        {"invf", b->d1InvfIn.get()},
                    }, b->d1Out.get(), bErr);
                }
            }
        }
        if (!ok) { delete b; if (err_out) *err_out = dupErrFft(bErr); return nullptr; }
        return b;
    }
}

void ane_fft_bucket_free(AneFftBucket* b) {
    if (!b) return;
    @autoreleasepool { delete b; }
}

int ane_fft_bucket_synthesize_packed_ex(AneFftBucket* b, const AneFftItemEx* items, int n_items, char** err_out) {
    if (!b || !items || n_items < 1 || n_items > b->maxUtts) {
        if (err_out) *err_out = dupErrFft("invalid ane_fft args or n_items > max_utts");
        return -1;
    }
    bool allGpuHar = true;
    bool anyGpuHar = false;
    for (int u = 0; u < n_items; ++u) {
        const bool gpuHar = (items[u].is_f16 == 3);
        allGpuHar = allGpuHar && gpuHar;
        anyGpuHar = anyGpuHar || gpuHar;
        const bool xpreF16 = (items[u].is_f16 == 1 || items[u].is_f16 == 2 || gpuHar);
        const bool harF16 = (items[u].is_f16 == 1);
        const bool okPtrs = (xpreF16 ? (items[u].xpre_f16 != nullptr) : (items[u].xpre_nlc != nullptr))
            && (gpuHar ? (items[u].f0_arr != nullptr && items[u].lin_w9 != nullptr)
                       : (harF16 ? (items[u].har_f16 != nullptr) : (items[u].har_nlc != nullptr)))
            && items[u].style128 && items[u].out_audio;
        if (!okPtrs) {
            if (err_out) *err_out = dupErrFft("null pointer in ane_fft item");
            return -1;
        }
        if (items[u].valid_xpre <= 0 || (!gpuHar && items[u].har_frames < 0)) {
            if (err_out) *err_out = dupErrFft("invalid valid_xpre or har_frames in ane_fft item");
            return -1;
        }
    }
    if (anyGpuHar && !allGpuHar) {
        if (err_out) *err_out = dupErrFft("mixed gpu-har and host-har in same packed batch not supported");
        return -1;
    }
    std::lock_guard<std::mutex> guard(b->callMutex);
    @autoreleasepool {
        const bool prof = std::getenv("KOKORO_ANE_FFT_PROF") != nullptr;
        auto nowMs = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = prof ? nowMs() : 0.0;
        std::atomic<double> totFwdMs{0.0}, totAne1Ms{0.0}, totMidMs{0.0}, totAne2Ms{0.0}, totInv2Ms{0.0};
        std::atomic<double> totGpuHwMs{0.0}, totMetalWaitMs{0.0};
        std::atomic<uint64_t> s0ActSum{0}, s0CapSum{0}, s1ActSum{0}, s1CapSum{0};
        auto addAtomic = [](std::atomic<double>& a, double v) {
            double old = a.load();
            while (!a.compare_exchange_weak(old, old + v)) {}
        };
        auto* totFwdPtr = &totFwdMs; auto* totAne1Ptr = &totAne1Ms;
        auto* totMidPtr = &totMidMs; auto* totAne2Ptr = &totAne2Ms; auto* totInv2Ptr = &totInv2Ms;
        auto* totGpuHwPtr = &totGpuHwMs; auto* totMetalWaitPtr = &totMetalWaitMs;
        auto* s0ActPtr = &s0ActSum; auto* s0CapPtr = &s0CapSum;
        auto* s1ActPtr = &s1ActSum; auto* s1CapPtr = &s1CapSum;
        auto waitCb = [&](id<MTLCommandBuffer> cb, std::string& eOut, const char* tag) -> bool {
            double tw0 = prof ? nowMs() : 0.0;
            [cb waitUntilCompleted];
            if (prof) {
                addAtomic(*totMetalWaitPtr, nowMs() - tw0);
                double gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs) addAtomic(*totGpuHwPtr, (ge - gs) * 1000.0);
            }
            if (cb.status != MTLCommandBufferStatusCompleted) {
                eOut = std::string("Metal ") + tag + ": " + (cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed");
                return false;
            }
            return true;
        };
        auto& ms = getFftMetal();
        std::string errStr;
        UttRangeHost* baseUtts = (UttRangeHost*)b->baseUttsBuf.contents;
        int64_t cur0_64 = 0, cur1_64 = 0, cur2_64 = 0;
        uint32_t maxLen1 = 0, maxLen2 = 0;
        for (int u = 0; u < n_items; ++u) {
            int64_t l0 = int64_t(items[u].valid_xpre);
            int64_t l1 = l0 * 10;
            int64_t l2 = l0 * 60 + 1;
            if (cur0_64 + l0 > int64_t(b->t0Max) || cur2_64 + l2 > int64_t(b->t2Max)) {
                if (err_out) *err_out = dupErrFft("packed batch exceeds bucket capacity");
                return -1;
            }
            baseUtts[u] = {uint32_t(cur0_64), uint32_t(l0), uint32_t(cur1_64), uint32_t(l1), uint32_t(cur2_64), uint32_t(l2), 0, 0};
            cur0_64 += l0;
            cur1_64 += l1;
            cur2_64 += l2;
            maxLen1 = std::max(maxLen1, uint32_t(l1));
            maxLen2 = std::max(maxLen2, uint32_t(l2));
        }
        uint32_t cur0 = uint32_t(cur0_64);
        uint32_t cur1 = uint32_t(cur1_64);
        // Preflight tile/row counts for ALL 8 resblocks across ALL supported dilations {1, 3, 5}
        // BEFORE submitting any GPU/ANE work (tile counts are non-monotonic in dilation!).
        const SpecRbPlan* allPlans[8] = {
            &b->planNr0, &b->planNr1,
            &b->planRb[0], &b->planRb[1], &b->planRb[2],
            &b->planRb[3], &b->planRb[4], &b->planRb[5],
        };
        const int dils[3] = {1, 3, 5};
        for (int pi = 0; pi < 8; ++pi) {
            const SpecRbPlan* pl = allPlans[pi];
            for (int d : dils) {
                if (pl->isDirect) {
                    if (buildDirectTiles(baseUtts, n_items, pl->stage, pl->k, d, pl->hRows, pl->wCols, nullptr, nullptr, uint32_t(pl->sCap)) == 0xFFFFFFFFu) {
                        if (err_out) *err_out = dupErrFft("packed batch exceeds direct ANE capacity");
                        return -1;
                    }
                } else {
                    if (countTiles(baseUtts, n_items, pl->stage, pl->k, d) > uint32_t(pl->sCap)) {
                        if (err_out) *err_out = dupErrFft("packed batch exceeds spectral tile capacity");
                        return -1;
                    }
                }
            }
        }

        uint32_t maxLen0 = 0;
        for (int u = 0; u < n_items; ++u) maxLen0 = std::max(maxLen0, baseUtts[u].len0);
        const bool wantNc0Ane = []() {
            const char* e = std::getenv("KOKORO_ANE_NC0");
            return !(e && std::strcmp(e, "0") == 0);
        }();
        const bool wantUps0Ane = [&]() {
            const char* e = std::getenv("KOKORO_ANE_UPS0");
            if (e) return std::strcmp(e, "0") != 0;
            return b->t0Max >= 2400; // wins big on t2400 (eliminates 10.7 GFLOP MPS contention); GPU MPS overlaps free on <= t1200
        }();
        const bool wantD1Ane = [&]() {
            const char* e = std::getenv("KOKORO_ANE_D1");
            if (e) return std::strcmp(e, "0") != 0;
            return b->t0Max <= 256; // wins both speed (-1.83 ms) and SNR (+2.29 dB) on t256; split path wins on t400+
        }();
        const bool useD1Ane = wantD1Ane && b->hasS0PreAne && n_items == 1 &&
            int(baseUtts[0].len0) < b->s0PreT0 && int(baseUtts[0].len1) < b->s0PreT1;
        const bool useNc0Ane = !useD1Ane && wantNc0Ane && b->hasNc0Ane &&
            (cur1 + uint32_t(n_items)) <= uint32_t(b->nc0H) * uint32_t(b->nc0W - 1);
        const bool useUps0Ane = !useD1Ane && wantUps0Ane && b->hasUps0Ane &&
            (1u + cur0 + uint32_t(n_items)) < uint32_t(b->ups0W);

        // 1. Fast NEON linear copy + optional CPU phase_lo (0.02 ms) + single GPU cbPrep!
        const int t2Stride = b->t2Max;
        dispatch_queue_t qGlob = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        __fp16* x0NlcPtr = (__fp16*)b->x0Nlc.contents;
        __fp16* harNlcPtr = (__fp16*)b->harNlc.contents;
        float* f0GpuPtr = (float*)b->f0GpuBuf.contents;
        float* phaseGpuPtr = (float*)b->phaseGpuBuf.contents;
        SrcUttDescHost* srcDescs = (SrcUttDescHost*)b->srcDescsBuf.contents;
        uint32_t maxL = 0;
        if (allGpuHar) {
            uint32_t sigCur = 0;
            for (int u = 0; u < n_items; ++u) {
                const UttRangeHost& ur = baseUtts[u];
                uint32_t L = ur.len0 * 300u;
                maxL = std::max(maxL, L);
                uint64_t sd = items[u].seed;
                srcDescs[u] = {ur.start0, ur.len0, ur.start2, ur.len2, sigCur, uint32_t(sd & 0xFFFFFFFFu), uint32_t(sd >> 32), 0u};
                sigCur += L + 24u;
            }
        }
        dispatch_apply(n_items, qGlob, ^(size_t u) {
            const AneFftItemEx& it = items[u];
            const UttRangeHost& ur = baseUtts[u];
            const bool gpuHar = (it.is_f16 == 3);
            const bool xpreF16 = (it.is_f16 == 1 || it.is_f16 == 2 || gpuHar);
            const bool harF16 = (it.is_f16 == 1);
            // Copy/convert xpre -> x0Nlc (f16 items are ALREADY half(leaky_relu_0.1(xpre_f32))!)
            {
                __fp16* dst = x0NlcPtr + size_t(ur.start0) * 512;
                const size_t nEl = size_t(ur.len0) * 512;
                if (xpreF16) {
                    std::memcpy(dst, it.xpre_f16, nEl * 2);
                } else {
                    const float* src = it.xpre_nlc;
                    const float32x4_t vSlope = vdupq_n_f32(0.1f);
                    size_t i = 0;
                    for (; i + 8 <= nEl; i += 8) {
                        float32x4_t a = vld1q_f32(src + i);
                        float32x4_t b4 = vld1q_f32(src + i + 4);
                        a = vmaxq_f32(a, vmulq_f32(a, vSlope));
                        b4 = vmaxq_f32(b4, vmulq_f32(b4, vSlope));
                        vst1q_f16(dst + i, vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b4)));
                    }
                    for (; i < nEl; ++i) { float v = src[i]; dst[i] = (__fp16)(v > 0.0f ? v : v * 0.1f); }
                }
            }
            if (gpuHar) {
                // Copy f0 [len0] + compute exact low-rate phase_lo [len0, 9] in ~0.01 ms on CPU!
                const uint32_t d0 = ur.len0;
                const uint32_t L = d0 * 300u;
                std::memcpy(f0GpuPtr + ur.start0, it.f0_arr, size_t(d0) * sizeof(float));
                float randIni[9];
                randIni[0] = 0.0f;
                uint64_t st = it.seed ^ 0x9e3779b97f4a7c15ULL;
                for (int h = 1; h < 9; ++h) {
                    st += 0x9e3779b97f4a7c15ULL;
                    uint64_t z = st;
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    z = z ^ (z >> 31);
                    randIni[h] = float((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
                }
                const float scNear = float(1.0 / 300.0);
                const float scDown = float(1.0 / (1.0 / 300.0));
                float* phOut = phaseGpuPtr + size_t(ur.start0) * 9;
                auto radAt = [&](uint32_t idx, int h) -> float {
                    uint32_t fi = std::min(uint32_t(std::floor(float(idx) * scNear)), d0 - 1u);
                    float r = std::fmod((it.f0_arr[fi] * float(h + 1)) / 24000.0f, 1.0f);
                    if (r != 0.0f && r < 0.0f) r += 1.0f;
                    if (idx == 0u && h != 0) r += randIni[h];
                    return r;
                };
                for (int h = 0; h < 9; ++h) {
                    int64_t acc = 0;
                    for (uint32_t dd = 0; dd < d0; ++dd) {
                        float src = std::max(0.0f, std::fma(scDown, float(dd) + 0.5f, -0.5f));
                        uint32_t i0 = std::min(uint32_t(std::floor(src)), L - 1u);
                        float l1 = std::min(1.0f, std::max(0.0f, src - float(i0)));
                        float l0 = 1.0f - l1;
                        uint32_t i1 = i0 + (i0 < L - 1u ? 1u : 0u);
                        float v = std::fma(l0, radAt(i0, h), l1 * radAt(i1, h));
                        acc += int64_t(v * 281474976710656.0f);
                        float cs = float(acc) * 3.552713678800501e-15f;
                        phOut[size_t(dd) * 9 + h] = ((cs * 2.0f) * float(M_PI)) * 300.0f;
                    }
                }
            } else {
                // Copy/convert har -> harNlc
                const int hUse = std::min(int(ur.len2), it.har_frames);
                __fp16* dst = harNlcPtr + size_t(ur.start2) * 22;
                const size_t nEl = size_t(hUse) * 22;
                if (harF16) {
                    std::memcpy(dst, it.har_f16, nEl * 2);
                } else {
                    const float* src = it.har_nlc;
                    size_t i = 0;
                    for (; i + 8 <= nEl; i += 8) {
                        float32x4_t a = vld1q_f32(src + i);
                        float32x4_t b4 = vld1q_f32(src + i + 4);
                        vst1q_f16(dst + i, vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b4)));
                    }
                    for (; i < nEl; ++i) dst[i] = (__fp16)src[i];
                }
                if (hUse < int(ur.len2)) {
                    std::memset(dst + nEl, 0, size_t(int(ur.len2) - hUse) * 22 * 2);
                }
            }
        });

        id<MTLCommandBuffer> cbPrep = [b->queues[0] commandBufferWithUnretainedReferences];
        {
            id<MTLComputeCommandEncoder> e = [cbPrep computeCommandEncoder];
            if (allGpuHar) {
                SrcLinearHost sl = {};
                std::memcpy(sl.w, items[0].lin_w9, 9 * sizeof(float));
                sl.b = items[0].lin_b;
                sl.n_utts = uint32_t(n_items);
                sl.t2Stride = uint32_t(b->t2Max);
                // 1a. GPU Harmonic Source + Reflect-Pad -> Private sigBuf
                [e setComputePipelineState:ms.sourceSigPipe];
                [e setBuffer:b->f0GpuBuf offset:0 atIndex:0];
                [e setBuffer:b->phaseGpuBuf offset:0 atIndex:1];
                [e setBuffer:b->srcDescsBuf offset:0 atIndex:2];
                [e setBytes:&sl length:sizeof(sl) atIndex:3];
                [e setBuffer:b->sigBuf offset:0 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((maxL + 255) / 256, 1, n_items) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                // 1b. GPU 20-pt Hann STFT -> Private harBuf [22, t2Max]
                [e setComputePipelineState:ms.stftHarPipe];
                [e setBuffer:b->sigBuf offset:0 atIndex:0];
                [e setBuffer:b->srcDescsBuf offset:0 atIndex:1];
                [e setBytes:&sl length:sizeof(sl) atIndex:2];
                [e setBuffer:b->harBuf offset:0 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((maxLen2 + 127) / 128, 1, n_items) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (useD1Ane) {
                    uint32_t d1d[4] = {uint32_t(b->s0PreT1), uint32_t(b->d1HarIn->rowStride), uint32_t(b->t2Max), 0u};
                    [e setComputePipelineState:ms.prepD1HarPipe];
                    [e setBuffer:b->harBuf offset:0 atIndex:0];
                    [e setBuffer:b->baseUttsBuf offset:0 atIndex:1];
                    [e setBuffer:b->d1HarIn->buffer offset:0 atIndex:2];
                    [e setBytes:d1d length:16 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((uint32_t(b->s0PreT1) + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            } else {
                // harNlc -> harBuf
                uint32_t dHar[4] = {uint32_t(b->t2Max), uint32_t(n_items), 0u, 0u};
                [e setComputePipelineState:ms.prepHarPipe];
                [e setBuffer:b->harNlc offset:0 atIndex:0];
                [e setBuffer:b->baseUttsBuf offset:0 atIndex:1];
                [e setBuffer:b->harBuf offset:0 atIndex:2];
                [e setBytes:dHar length:16 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((maxLen2 + 63) / 64, 1, n_items) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (useUps0Ane) {
                uint32_t dU0[4] = {uint32_t(b->ups0In->rowStride), uint32_t(n_items), 0u, 0u};
                [e setComputePipelineState:ms.prepUps0Pipe];
                [e setBuffer:b->x0Nlc offset:0 atIndex:0];
                [e setBuffer:b->baseUttsBuf offset:0 atIndex:1];
                [e setBuffer:b->ups0In->buffer offset:0 atIndex:2];
                [e setBytes:dU0 length:16 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((maxLen0 + 1 + 31) / 32, 512 / 16, n_items) threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
            }
            if (useNc0Ane) {
                uint32_t dNc0[4] = {uint32_t(b->nc0H), uint32_t(b->nc0W - 1), uint32_t(b->nc0In->rowStride), uint32_t(n_items)};
                if (allGpuHar) {
                    uint32_t t2s = uint32_t(b->t2Max);
                    [e setComputePipelineState:ms.prepNc0HarBufPipe];
                    [e setBuffer:b->harBuf offset:0 atIndex:0];
                    [e setBuffer:b->baseUttsBuf offset:0 atIndex:1];
                    [e setBuffer:b->nc0In->buffer offset:0 atIndex:2];
                    [e setBytes:dNc0 length:16 atIndex:3];
                    [e setBytes:&t2s length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((maxLen1 + 1 + 63) / 64, 1, n_items) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [e setComputePipelineState:ms.prepNc0Pipe];
                    [e setBuffer:b->harNlc offset:0 atIndex:0];
                    [e setBuffer:b->baseUttsBuf offset:0 atIndex:1];
                    [e setBuffer:b->nc0In->buffer offset:0 atIndex:2];
                    [e setBytes:dNc0 length:16 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((maxLen1 + 1 + 63) / 64, 1, n_items) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            [e endEncoding];
            [cbPrep commit];
        }

        if (useD1Ane) {
            // Fill single-dispatch D1 (nc0 + nr0 + ups0 + add) zero-copy IOSurfaces directly
            const AneFftItemEx& it = items[0];
            const bool gpuHar = (it.is_f16 == 3);
            const bool xpreF16 = (it.is_f16 == 1 || it.is_f16 == 2 || gpuHar);
            const bool harF16 = (it.is_f16 == 1);
            const UttRangeHost& ur = baseUtts[0];
            const int len0 = int(ur.len0), len1 = int(ur.len1), hUse = std::min(int(ur.len2), it.har_frames);
            __fp16* x0p = (__fp16*)b->d1X0In->buffer.contents;
            const size_t x0Rs = size_t(b->d1X0In->rowStride);
            for (int c = 0; c < 512; ++c) {
                __fp16* row = x0p + size_t(c) * x0Rs;
                if (xpreF16) {
                    const __fp16* xh = (const __fp16*)it.xpre_f16;
                    for (int q = 0; q < len0; ++q) row[q] = xh[size_t(q) * 512 + c];
                } else {
                    for (int q = 0; q < len0; ++q) {
                        float v = it.xpre_nlc[size_t(q) * 512 + c];
                        row[q] = (__fp16)(v > 0.0f ? v : v * 0.1f);
                    }
                }
                if (len0 < b->s0PreT0) std::memset(row + len0, 0, size_t(b->s0PreT0 - len0) * 2);
            }
            if (!gpuHar) {
                __fp16* hpp = (__fp16*)b->d1HarIn->buffer.contents;
                const size_t hpRs = size_t(b->d1HarIn->rowStride);
                const int hpW = b->s0PreT1;
                for (int c = 0; c < 132; ++c) std::memset(hpp + size_t(c) * hpRs, 0, size_t(hpW) * 2);
                for (int q = 0; q <= len1 && q < hpW; ++q) {
                    for (int r = 0; r < 6; ++r) {
                        int idx = 6 * q + r - 3;
                        if (idx >= 0 && idx < hUse) {
                            if (harF16) {
                                const __fp16* hs = (const __fp16*)it.har_f16 + size_t(idx) * 22;
                                for (int ci = 0; ci < 22; ++ci) hpp[size_t(r * 22 + ci) * hpRs + q] = hs[ci];
                            } else {
                                const float* hs = it.har_nlc + size_t(idx) * 22;
                                for (int ci = 0; ci < 22; ++ci) hpp[size_t(r * 22 + ci) * hpRs + q] = (__fp16)hs[ci];
                            }
                        }
                    }
                }
            }
            const int hpW = b->s0PreT1;
            __fp16* sp = (__fp16*)b->d1SIn->buffer.contents;
            const size_t sRs = size_t(b->d1SIn->rowStride);
            for (int c = 0; c < 128; ++c) sp[size_t(c) * sRs] = (__fp16)it.style128[c];
            __fp16* mp = (__fp16*)b->d1MaskIn->buffer.contents;
            for (int q = 0; q < len1; ++q) mp[q] = (__fp16)1.0f;
            if (len1 < hpW) std::memset(mp + len1, 0, size_t(hpW - len1) * 2);
            ((__fp16*)b->d1InvfIn->buffer.contents)[0] = (__fp16)(float(hpW) / float(len1));
        }

        // 2. Style projections for all 48 AdaINs x n_items into gbAll
        uint8_t* gbBase = (uint8_t*)b->gbAll.contents;
        const uint8_t* mBase = b->metaBlob.data();
        for (size_t i = 0; i < b->adain.size(); ++i) {
            const auto& ae = b->adain[i];
            int c = ae.channels;
            float* gb = (float*)(gbBase + ae.gbOffset);
            const float* fcW = (const float*)(mBase + ae.fcW);
            const float* fcB = (const float*)(mBase + ae.fcB);
            const float* al = (const float*)(mBase + ae.alpha);
            for (int u = 0; u < n_items; ++u) {
                float h[512];
                vDSP_mmul(fcW, 1, items[u].style128, 1, h, 1, vDSP_Length(2 * c), 1, 128);
                float* gbu = gb + size_t(u) * 2 * c;
                for (int k = 0; k < c; ++k) {
                    float a = al[k];
                    gbu[2 * k] = (1.0f + h[k] + fcB[k]) * a;
                    gbu[2 * k + 1] = (h[c + k] + fcB[c + k]) * a;
                }
            }
        }
        if (!waitCb(cbPrep, errStr, "prep_gpu")) {
            if (err_out) *err_out = dupErrFft(errStr);
            return -1;
        }

        const uint32_t polyFlag = []() -> uint32_t {
            const char* e = std::getenv("KOKORO_ANE_POLY_SIN");
            return (e && std::strcmp(e, "0") == 0) ? 0u : 32u;
        }();
        const uint32_t h2Both = []() -> uint32_t {
            const char* e = std::getenv("KOKORO_ANE_FFT_H2");
            return (e && std::strcmp(e, "1") == 0) ? 64u : 0u;
        }();
        const uint32_t h2FwdFlag = [&]() -> uint32_t {
            const char* e = std::getenv("KOKORO_ANE_FFT_H2_FWD");
            if (e) return (std::strcmp(e, "1") == 0) ? 64u : 0u;
            return h2Both;
        }();
        const uint32_t h2InvFlag = [&]() -> uint32_t {
            const char* e = std::getenv("KOKORO_ANE_FFT_H2_INV");
            if (e) return (std::strcmp(e, "1") == 0) ? 64u : 0u;
            return h2Both;
        }();
        const bool wantNoHmid = []() -> bool {
            const char* e = std::getenv("KOKORO_ANE_NO_HMID");
            return !(e && std::strcmp(e, "0") == 0);
        }();
        const uint32_t fwdFlags = polyFlag | h2FwdFlag;
        const bool useTg32 = []() -> bool {
            const char* e = std::getenv("KOKORO_ANE_FFT_TG32");
            return e && std::strcmp(e, "1") == 0;
        }();
        const uint32_t envStripeC = []() -> uint32_t {
            const char* e = std::getenv("KOKORO_ANE_STRIPE_C");
            return e ? uint32_t(std::max(0, std::atoi(e))) : 0u;
        }();
        const uint32_t envStripeS0 = [&]() -> uint32_t {
            const char* e = std::getenv("KOKORO_ANE_STRIPE_S0");
            return e ? uint32_t(std::max(0, std::atoi(e))) : envStripeC;
        }();
        const uint32_t envStripeS1 = [&]() -> uint32_t {
            const char* e = std::getenv("KOKORO_ANE_STRIPE_S1");
            if (e) return uint32_t(std::max(0, std::atoi(e)));
            return envStripeC ? envStripeC : (b->t0Max >= 1200 ? 64u : 0u);
        }();
        double rbWallMs[8] = {}; // nr0, nr1, rb0..rb5

        // Helper: run one ResBlock completely on its own branch buffers & queue!
        // Returns final output MTLBuffer (`br->ping[0]` or `br->ping[1]`).
        auto runResBlock = [&](const SpecRbPlan& pl, id<MTLBuffer> customOut, id<MTLBuffer> mrfAcc0, id<MTLBuffer> mrfAcc1,
                               uint32_t finalLksFlag, bool skipInitStats, int profIdx, __strong id<MTLBuffer>& outBuf, std::string& eOut) -> bool {
            double tRb0 = prof ? nowMs() : 0.0;
            SpecBranchBufs* br = pl.buf;
            const int C = pl.channels;
            const uint32_t stageStripe = (pl.stage == 0) ? envStripeS0 : envStripeS1;
            const uint32_t stripeC = (stageStripe == 0u || stageStripe >= uint32_t(C)) ? uint32_t(C) : stageStripe;
            const uint32_t T_stride = uint32_t(pl.stage == 0 ? b->t1Max : b->t2Max);
            const uint32_t sCap = uint32_t(pl.sCap);
            const uint32_t hRows = uint32_t(pl.hRows);
            const uint32_t inRowStride = uint32_t(br->specIn->rowStride);
            const uint32_t outRowStride = uint32_t(br->specOut->rowStride);

            auto makeTiles = [&](int d, id<MTLBuffer> tBuf, id<MTLBuffer> uBuf) -> uint32_t {
                if (pl.isDirect) {
                    return buildDirectTiles(baseUtts, n_items, pl.stage, pl.k, d, pl.hRows, pl.wCols,
                                            (TileDescHost*)tBuf.contents, (UttRangeHost*)uBuf.contents, sCap);
                }
                return buildTiles(baseUtts, n_items, pl.stage, pl.k, d,
                                  (TileDescHost*)tBuf.contents, (UttRangeHost*)uBuf.contents, sCap);
            };
            auto encodeFwd = [&](id<MTLComputeCommandEncoder> e, id<MTLBuffer> xIn, id<MTLBuffer> tBuf, const FftParamsHost& fp, uint32_t cChunk, size_t invSmoothOff) {
                if (pl.isDirect) {
                    [e setComputePipelineState:ms.fwdDirectPipe];
                    [e setBuffer:xIn offset:0 atIndex:0];
                    [e setBuffer:br->ss offset:0 atIndex:1];
                    [e setBuffer:tBuf offset:0 atIndex:2];
                    [e setBuffer:br->specIn->buffer offset:0 atIndex:3];
                    [e setBytes:&fp length:sizeof(fp) atIndex:4];
                    if (invSmoothOff != SIZE_MAX) {
                        [e setBuffer:b->metaMtl offset:invSmoothOff atIndex:5];
                    } else {
                        [e setBuffer:b->onesBuf offset:0 atIndex:5];
                    }
                    [e dispatchThreadgroups:MTLSizeMake((fp.S_active + 7) / 8, 1, cChunk) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                } else if (useTg32) {
                    [e setComputePipelineState:ms.fwd64Tg32Pipe];
                    [e setBuffer:xIn offset:0 atIndex:0];
                    [e setBuffer:br->ss offset:0 atIndex:1];
                    [e setBuffer:tBuf offset:0 atIndex:2];
                    [e setBuffer:ms.tw64 offset:0 atIndex:3];
                    [e setBuffer:br->specIn->buffer offset:0 atIndex:4];
                    [e setBytes:&fp length:sizeof(fp) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake((fp.S_active + 31) / 32, 1, cChunk) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                } else {
                    [e setComputePipelineState:ms.fwd64Pipe];
                    [e setBuffer:xIn offset:0 atIndex:0];
                    [e setBuffer:br->ss offset:0 atIndex:1];
                    [e setBuffer:tBuf offset:0 atIndex:2];
                    [e setBuffer:ms.tw64 offset:0 atIndex:3];
                    [e setBuffer:br->specIn->buffer offset:0 atIndex:4];
                    [e setBytes:&fp length:sizeof(fp) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake((fp.S_active + 63) / 64, 1, cChunk) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
            };
            auto encodeInv = [&](id<MTLComputeCommandEncoder> e, size_t biasOff, id<MTLBuffer> resB, id<MTLBuffer> a0, id<MTLBuffer> a1,
                                 id<MTLBuffer> tBuf, id<MTLBuffer> yOut, const FftParamsHost& fp, uint32_t cChunk) {
                if (pl.isDirect) {
                    [e setComputePipelineState:ms.invDirectPipe];
                    [e setBuffer:br->specOut->buffer offset:0 atIndex:0];
                    [e setBuffer:b->metaMtl offset:biasOff atIndex:1];
                    [e setBuffer:resB offset:0 atIndex:2];
                    [e setBuffer:a0 offset:0 atIndex:3];
                    [e setBuffer:a1 offset:0 atIndex:4];
                    [e setBuffer:tBuf offset:0 atIndex:5];
                    [e setBuffer:yOut offset:0 atIndex:6];
                    [e setBuffer:br->part offset:0 atIndex:7];
                    [e setBytes:&fp length:sizeof(fp) atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake((fp.S_active + 7) / 8, 1, cChunk) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                } else if (useTg32) {
                    [e setComputePipelineState:ms.inv64Tg32Pipe];
                    [e setBuffer:br->specOut->buffer offset:0 atIndex:0];
                    [e setBuffer:b->metaMtl offset:biasOff atIndex:1];
                    [e setBuffer:resB offset:0 atIndex:2];
                    [e setBuffer:a0 offset:0 atIndex:3];
                    [e setBuffer:a1 offset:0 atIndex:4];
                    [e setBuffer:tBuf offset:0 atIndex:5];
                    [e setBuffer:ms.tw64 offset:0 atIndex:6];
                    [e setBuffer:yOut offset:0 atIndex:7];
                    [e setBuffer:br->part offset:0 atIndex:8];
                    [e setBytes:&fp length:sizeof(fp) atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake((fp.S_active + 31) / 32, 1, cChunk) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                } else {
                    [e setComputePipelineState:ms.inv64Pipe];
                    [e setBuffer:br->specOut->buffer offset:0 atIndex:0];
                    [e setBuffer:b->metaMtl offset:biasOff atIndex:1];
                    [e setBuffer:resB offset:0 atIndex:2];
                    [e setBuffer:a0 offset:0 atIndex:3];
                    [e setBuffer:a1 offset:0 atIndex:4];
                    [e setBuffer:tBuf offset:0 atIndex:5];
                    [e setBuffer:ms.tw64 offset:0 atIndex:6];
                    [e setBuffer:yOut offset:0 atIndex:7];
                    [e setBuffer:br->part offset:0 atIndex:8];
                    [e setBytes:&fp length:sizeof(fp) atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake((fp.S_active + 63) / 64, 1, cChunk) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
            };

            // Prebuild c2 tiles once (always d=1)
            uint32_t sC2 = makeTiles(1, br->tilesBuf[1], br->uttsBuf[1]);
            if (sC2 == 0xFFFFFFFFu) { eOut = "tile cap exceeded (c2)"; return false; }

            id<MTLBuffer> xCur = pl.startBuf;
            // Fused initial_stats + fwd(c1[0]) in ONE single Metal command buffer!
            uint32_t sC1_cur = sC2;
            id<MTLBuffer> tBuf1 = br->tilesBuf[1];
            id<MTLBuffer> uBuf1 = br->uttsBuf[1];
            {
                double tp0 = prof ? nowMs() : 0.0;
                FftParamsHost fpInit = {uint32_t(C), T_stride, 0, inRowStride, uint32_t(pl.stage), uint32_t(n_items), pl.eps1[0], sCap, hRows, 0u};
                FftParamsHost fpFwd0 = {uint32_t(C), T_stride, sC1_cur, inRowStride, fwdFlags, uint32_t(n_items), pl.eps1[0], sCap, hRows, 0u};
                id<MTLCommandBuffer> cb = [br->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                if (!skipInitStats) {
                    [e setComputePipelineState:ms.initStatsPipe];
                    [e setBuffer:pl.startBuf offset:0 atIndex:0];
                    [e setBuffer:b->gbAll offset:pl.gbOff1[0] atIndex:1];
                    [e setBuffer:b->baseUttsBuf offset:0 atIndex:2];
                    [e setBuffer:br->ss offset:0 atIndex:3];
                    [e setBytes:&fpInit length:sizeof(fpInit) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(C, n_items, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encodeFwd(e, xCur, tBuf1, fpFwd0, uint32_t(C), pl.invSmoothOff1[0]);
                [e endEncoding];
                [cb commit];
                if (!waitCb(cb, eOut, "init+fwd0")) return false;
                if (prof) addAtomic(*totFwdPtr, nowMs() - tp0);
            }

            for (int j = 0; j < 3; ++j) {
                if (prof) {
                    if (pl.stage == 0) { s0ActPtr->fetch_add(sC1_cur + sC2); s0CapPtr->fetch_add(2 * sCap); }
                    else { s1ActPtr->fetch_add(sC1_cur + sC2); s1CapPtr->fetch_add(2 * sCap); }
                }

                // c1 ANE conv (specIn -> specOut)
                double tp1 = prof ? nowMs() : 0.0;
                if (!pl.c1[j].run(eOut)) return false;
                double tp2 = prof ? nowMs() : 0.0;

                // c1 epilogue + finalize_tile_stats + c2 prologue in ONE Metal CB,
                // channel-striped in SLC-resident chunks so hMid stays hot in L2/SLC!
                // For Direct d=1, k=3 (rb0[0], rb3[0]): bypass hMid completely via specOut -> specIn!
                id<MTLBuffer> hMid = br->ping[0];
                {
                    id<MTLCommandBuffer> cb = [br->queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    const bool useNoHmid = wantNoHmid && pl.isDirect && j == 0 && pl.k == 3;
                    for (uint32_t c0 = 0; c0 < uint32_t(C); c0 += stripeC) {
                        uint32_t cChunk = std::min(stripeC, uint32_t(C) - c0);
                        FftParamsHost fpInv = {uint32_t(C), T_stride, sC1_cur, outRowStride, 2u | h2InvFlag /*STATS*/, uint32_t(n_items), pl.eps2[j], sCap, hRows, c0};
                        if (useNoHmid) {
                            [e setComputePipelineState:ms.invDirectStatsOnlyPipe];
                            [e setBuffer:br->specOut->buffer offset:0 atIndex:0];
                            [e setBuffer:b->metaMtl offset:pl.biasOff1[j] atIndex:1];
                            [e setBuffer:tBuf1 offset:0 atIndex:2];
                            [e setBuffer:br->part offset:0 atIndex:3];
                            [e setBytes:&fpInv length:sizeof(fpInv) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake((fpInv.S_active + 7) / 8, 1, cChunk) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                            [e setComputePipelineState:ms.finStatsPipe];
                            [e setBuffer:br->part offset:0 atIndex:0];
                            [e setBuffer:b->gbAll offset:pl.gbOff2[j] atIndex:1];
                            [e setBuffer:uBuf1 offset:0 atIndex:2];
                            [e setBuffer:br->ss offset:0 atIndex:3];
                            [e setBytes:&fpInv length:sizeof(fpInv) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(cChunk, n_items, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            // T_stride carries specOut rowStride; row_stride carries specIn rowStride!
                            FftParamsHost fpBypass = {uint32_t(C), outRowStride, sC2, inRowStride, fwdFlags, uint32_t(n_items), pl.eps2[j], sCap, hRows, c0};
                            [e setComputePipelineState:ms.fwdDirectFromSpecPipe];
                            [e setBuffer:br->specOut->buffer offset:0 atIndex:0];
                            [e setBuffer:b->metaMtl offset:pl.biasOff1[j] atIndex:1];
                            [e setBuffer:br->ss offset:0 atIndex:2];
                            [e setBuffer:br->tilesBuf[1] offset:0 atIndex:3];
                            [e setBuffer:br->specIn->buffer offset:0 atIndex:4];
                            [e setBytes:&fpBypass length:sizeof(fpBypass) atIndex:5];
                            if (pl.invSmoothOff2[j] != SIZE_MAX) {
                                [e setBuffer:b->metaMtl offset:pl.invSmoothOff2[j] atIndex:6];
                            } else {
                                [e setBuffer:b->onesBuf offset:0 atIndex:6];
                            }
                            [e dispatchThreadgroups:MTLSizeMake((fpBypass.S_active + 7) / 8, 1, cChunk) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        } else {
                            FftParamsHost fpFwd = {uint32_t(C), T_stride, sC2, inRowStride, fwdFlags, uint32_t(n_items), pl.eps2[j], sCap, hRows, c0};
                            encodeInv(e, pl.biasOff1[j], xCur, xCur, xCur, tBuf1, hMid, fpInv, cChunk);
                            [e setComputePipelineState:ms.finStatsPipe];
                            [e setBuffer:br->part offset:0 atIndex:0];
                            [e setBuffer:b->gbAll offset:pl.gbOff2[j] atIndex:1];
                            [e setBuffer:uBuf1 offset:0 atIndex:2];
                            [e setBuffer:br->ss offset:0 atIndex:3];
                            [e setBytes:&fpInv length:sizeof(fpInv) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(cChunk, n_items, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            encodeFwd(e, hMid, br->tilesBuf[1], fpFwd, cChunk, pl.invSmoothOff2[j]);
                        }
                    }
                    [e endEncoding];
                    [cb commit];
                    if (!waitCb(cb, eOut, "c1->c2")) return false;
                }
                double tp3 = prof ? nowMs() : 0.0;

                // c2 ANE conv
                if (!pl.c2[j].run(eOut)) return false;
                double tp4 = prof ? nowMs() : 0.0;

                // c2 epilogue + finStats + next c1 prologue in ONE Metal CB (SLC-striped when !isLast)!
                bool isLast = (j == 2);
                id<MTLBuffer> yDst = (isLast && customOut) ? customOut : br->ping[1];
                uint32_t flags = 1u /*RES*/ | (isLast ? 0u : 2u /*STATS*/);
                if (isLast && mrfAcc0 && mrfAcc1) {
                    flags |= 4u /*AVG3*/ | finalLksFlag;
                }
                uint32_t sC1_next = sC2;
                id<MTLBuffer> tBufNext = br->tilesBuf[1];
                id<MTLBuffer> uBufNext = br->uttsBuf[1];
                if (!isLast) {
                    int dNext = pl.dil1[j + 1];
                    sC1_next = (dNext == 1) ? sC2 : makeTiles(dNext, br->tilesBuf[0], br->uttsBuf[0]);
                    if (sC1_next == 0xFFFFFFFFu) { eOut = "tile cap exceeded (c1_next)"; return false; }
                    tBufNext = (dNext == 1) ? br->tilesBuf[1] : br->tilesBuf[0];
                    uBufNext = (dNext == 1) ? br->uttsBuf[1] : br->uttsBuf[0];
                }
                {
                    id<MTLCommandBuffer> cb = [br->queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    if (isLast) {
                        FftParamsHost fpInv = {uint32_t(C), T_stride, sC2, outRowStride, flags | h2InvFlag, uint32_t(n_items), 1e-5f, sCap, hRows, 0u};
                        encodeInv(e, pl.biasOff2[j], xCur, (mrfAcc0 ? mrfAcc0 : xCur), (mrfAcc1 ? mrfAcc1 : xCur),
                                  br->tilesBuf[1], yDst, fpInv, uint32_t(C));
                    } else {
                        for (uint32_t c0 = 0; c0 < uint32_t(C); c0 += stripeC) {
                            uint32_t cChunk = std::min(stripeC, uint32_t(C) - c0);
                            FftParamsHost fpInv = {uint32_t(C), T_stride, sC2, outRowStride, flags | h2InvFlag, uint32_t(n_items), pl.eps1[j + 1], sCap, hRows, c0};
                            encodeInv(e, pl.biasOff2[j], xCur, xCur, xCur, br->tilesBuf[1], yDst, fpInv, cChunk);
                            [e setComputePipelineState:ms.finStatsPipe];
                            [e setBuffer:br->part offset:0 atIndex:0];
                            [e setBuffer:b->gbAll offset:pl.gbOff1[j + 1] atIndex:1];
                            [e setBuffer:br->uttsBuf[1] offset:0 atIndex:2];
                            [e setBuffer:br->ss offset:0 atIndex:3];
                            [e setBytes:&fpInv length:sizeof(fpInv) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(cChunk, n_items, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            FftParamsHost fpFwdNext = {uint32_t(C), T_stride, sC1_next, inRowStride, fwdFlags, uint32_t(n_items), pl.eps1[j + 1], sCap, hRows, c0};
                            encodeFwd(e, yDst, tBufNext, fpFwdNext, cChunk, pl.invSmoothOff1[j + 1]);
                        }
                    }
                    [e endEncoding];
                    [cb commit];
                    if (!waitCb(cb, eOut, isLast ? "inv2_last" : "c2->c1_next")) return false;
                }
                if (prof) {
                    double tp5 = nowMs();
                    addAtomic(*totAne1Ptr, tp2 - tp1);
                    addAtomic(*totMidPtr, tp3 - tp2);
                    addAtomic(*totAne2Ptr, tp4 - tp3);
                    addAtomic(*totInv2Ptr, tp5 - tp4);
                }
                xCur = yDst;
                sC1_cur = sC1_next;
                tBuf1 = tBufNext;
                uBuf1 = uBufNext;
            }
            outBuf = xCur;
            if (prof && profIdx >= 0 && profIdx < 8) rbWallMs[profIdx] = nowMs() - tRb0;
            return true;
        };

        double tPrep = prof ? nowMs() : 0.0;
        const int nr1At = [&]() {
            const char* e = std::getenv("KOKORO_ANE_FFT_NR1_AT");
            if (e) return std::atoi(e);
            if (useD1Ane) return 0; // D1 uses 0% GPU, so overlap nc1 + nr1 right at t=0!
            return (b->t0Max <= 400) ? 1 : 0; // short buckets win with nr1 during mrf0; long buckets hide nr1 behind nr0+mrf0
        }();
        static const int mrfConc = []() {
            const char* e = std::getenv("KOKORO_ANE_FFT_MRF_CONC");
            int v = e ? std::atoi(e) : 3;
            return (v >= 1 && v <= 3) ? v : 3;
        }();
        static const bool gpuIstft = []() {
            const char* e = std::getenv("KOKORO_ANE_FFT_CPU_ISTFT");
            return !(e && std::strcmp(e, "1") == 0);
        }();

        // Helper to launch Stage-1 noise branch (nc1 -> nr1) asynchronously on queue 3!
        id<MTLBuffer> xs1Out = nil;
        bool n1Ok = true;
        std::string n1Err;
        auto* runRbPtr = &runResBlock;
        __strong id<MTLBuffer>* xs1OutPtr = &xs1Out;
        bool* n1OkPtr = &n1Ok;
        std::string* n1ErrPtr = &n1Err;
        dispatch_group_t n1Grp = dispatch_group_create();
        auto launchNr1 = [&]() {
            dispatch_group_async(n1Grp, qGlob, ^{
                @autoreleasepool {
                    id<MTLCommandBuffer> cbNc1 = [b->queues[3] commandBufferWithUnretainedReferences];
                    {
                        DirectConvParamsHost dp = {22, 128, 1, 1, 0, uint32_t(b->t2Max), uint32_t(b->t2Max), 1, uint32_t(n_items)};
                        id<MTLComputeCommandEncoder> e = [cbNc1 computeCommandEncoder];
                        [e setComputePipelineState:ms.nc1Pipe];
                        [e setBuffer:b->harBuf offset:0 atIndex:0];
                        [e setBuffer:b->metaMtl offset:b->ncW[1] atIndex:1];
                        [e setBuffer:b->metaMtl offset:b->ncB[1] atIndex:2];
                        [e setBuffer:b->baseUttsBuf offset:0 atIndex:3];
                        [e setBuffer:b->xs1Buf offset:0 atIndex:4];
                        [e setBytes:&dp length:sizeof(dp) atIndex:5];
                        [e dispatchThreads:MTLSizeMake(maxLen2, 8, n_items) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        [e endEncoding];
                        [cbNc1 commit];
                    }
                    std::string e;
                    bool ok = (*runRbPtr)(b->planNr1, nil, nil, nil, 0, false, 1, *xs1OutPtr, e);
                    [cbNc1 waitUntilCompleted];
                    if (ok && cbNc1.status != MTLCommandBufferStatusCompleted) {
                        ok = false;
                        e = std::string("Metal nc1: ") + (cbNc1.error ? cbNc1.error.localizedDescription.UTF8String : "failed");
                    }
                    if (!ok) {
                        *n1OkPtr = false;
                        *n1ErrPtr = e;
                    }
                }
            });
        };
        if (nr1At == 0) launchNr1();

        // Helper: fuse shared 3-way MRF initial moments into the x1Buf/x2Buf writer CB (reads x1/x2 ONCE instead of 3x!)
        auto encodeInitStats3 = [&](id<MTLComputeCommandEncoder> e, int stageIdx, id<MTLBuffer> xBuf) {
            uint32_t C = (stageIdx == 0) ? 256u : 128u;
            uint32_t T_s = (stageIdx == 0) ? uint32_t(b->t1Max) : uint32_t(b->t2Max);
            const SpecRbPlan& p0 = b->planRb[stageIdx * 3 + 0];
            const SpecRbPlan& p1 = b->planRb[stageIdx * 3 + 1];
            const SpecRbPlan& p2 = b->planRb[stageIdx * 3 + 2];
            InitStats3ParamsHost sp = {C, T_s, uint32_t(stageIdx), uint32_t(n_items), p0.eps1[0], p1.eps1[0], p2.eps1[0], 0u};
            [e setComputePipelineState:ms.initStats3Pipe];
            [e setBuffer:xBuf offset:0 atIndex:0];
            [e setBuffer:b->gbAll offset:p0.gbOff1[0] atIndex:1];
            [e setBuffer:b->gbAll offset:p1.gbOff1[0] atIndex:2];
            [e setBuffer:b->gbAll offset:p2.gbOff1[0] atIndex:3];
            [e setBuffer:b->baseUttsBuf offset:0 atIndex:4];
            [e setBuffer:p0.buf->ss offset:0 atIndex:5];
            [e setBuffer:p1.buf->ss offset:0 atIndex:6];
            [e setBuffer:p2.buf->ss offset:0 atIndex:7];
            [e setBytes:&sp length:sizeof(sp) atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(C, n_items, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        // 4. Stage 0 prep: single-dispatch D1 (short buckets) OR polyphase ANE nc0/ups0 OR GPU MPS ups0 + scalar nc0!
        if (useD1Ane) {
            if (!b->s0PreStep.run(errStr)) {
                dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
            uint32_t dims[4] = {baseUtts[0].len1, uint32_t(b->t1Max), uint32_t(b->d1Out->rowStride), 0u};
            id<MTLCommandBuffer> cb = [b->queues[0] commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ms.d1ToX1Pipe];
            [e setBuffer:b->d1Out->buffer offset:0 atIndex:0];
            [e setBuffer:b->x1Buf offset:0 atIndex:1];
            [e setBytes:dims length:16 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((baseUtts[0].len1 + 31) / 32, 256 / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            encodeInitStats3(e, 0, b->x1Buf);
            [e endEncoding];
            [cb commit];
            if (!waitCb(cb, errStr, "d1_to_x1")) {
                dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
        } else {
        id<MTLCommandBuffer> cbUps0 = nil;
        id<MTLCommandBuffer> cbNc0 = nil;
        dispatch_group_t u0Grp = dispatch_group_create();
        bool u0Ok = true;
        std::string u0Err;
        bool* u0OkPtr = &u0Ok;
        std::string* u0ErrPtr = &u0Err;

        if (!useUps0Ane) {
            cbUps0 = [b->queues[1] commandBufferWithUnretainedReferences];
            MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:cur0 columns:512 rowBytes:512 * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:20 * 256 columns:512 rowBytes:512 * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:cur0 columns:20 * 256 rowBytes:20 * 256 * 2 dataType:MPSDataTypeFloat16];
            MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:b->x0Nlc descriptor:dA];
            MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:b->metaMtl offset:b->upsW16[0] descriptor:dB];
            MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:b->ym0 descriptor:dC];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:ms.device transposeLeft:NO transposeRight:YES resultRows:cur0 resultColumns:20 * 256 interiorColumns:512 alpha:1.0 beta:0.0];
            [mm encodeToCommandBuffer:cbUps0 leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            [cbUps0 commit];
        }

        if (useNc0Ane) {
            if (!b->nc0Step.run(errStr)) {
                if (cbUps0) [cbUps0 waitUntilCompleted];
                dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
            cbNc0 = [b->queues[0] commandBufferWithUnretainedReferences];
            uint32_t dims[4] = {uint32_t(b->nc0H), uint32_t(b->nc0W), uint32_t(b->t1Max), uint32_t(b->nc0Out->rowStride)};
            id<MTLComputeCommandEncoder> e = [cbNc0 computeCommandEncoder];
            [e setComputePipelineState:ms.nc0ToXs0Pipe];
            [e setBuffer:b->nc0Out->buffer offset:0 atIndex:0];
            [e setBuffer:b->baseUttsBuf offset:0 atIndex:1];
            [e setBuffer:b->xs0Buf offset:0 atIndex:2];
            [e setBytes:dims length:16 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((maxLen1 + 31) / 32, 256 / 8, n_items) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [e endEncoding];
            [cbNc0 commit];
        } else {
            cbNc0 = [b->queues[0] commandBufferWithUnretainedReferences];
            DirectConvParamsHost dp = {22, 256, 12, 6, 3, uint32_t(b->t2Max), uint32_t(b->t1Max), 0, uint32_t(n_items)};
            id<MTLComputeCommandEncoder> e = [cbNc0 computeCommandEncoder];
            [e setComputePipelineState:ms.nc0Pipe];
            [e setBuffer:b->harBuf offset:0 atIndex:0];
            [e setBuffer:b->metaMtl offset:b->ncW[0] atIndex:1];
            [e setBuffer:b->metaMtl offset:b->ncB[0] atIndex:2];
            [e setBuffer:b->baseUttsBuf offset:0 atIndex:3];
            [e setBuffer:b->xs0Buf offset:0 atIndex:4];
            [e setBytes:&dp length:sizeof(dp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((maxLen1 + 63) / 64, 4, n_items) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [e endEncoding];
            [cbNc0 commit];
        }

        // Launch polyphase ANE ups0 asynchronously while nr0 runs its GPU init+fwd0 & convs!
        if (useUps0Ane) {
            dispatch_group_async(u0Grp, qGlob, ^{
                @autoreleasepool {
                    std::string e;
                    if (!b->ups0Step.run(e)) {
                        *u0OkPtr = false;
                        *u0ErrPtr = e;
                    }
                }
            });
        }

        id<MTLBuffer> xs0Out = nil;
        bool nr0Ok = runResBlock(b->planNr0, nil, nil, nil, 0, false, 0, xs0Out, errStr);
        [cbNc0 waitUntilCompleted];
        if (nr0Ok && cbNc0.status != MTLCommandBufferStatusCompleted) {
            nr0Ok = false;
            errStr = std::string("Metal nc0: ") + (cbNc0.error ? cbNc0.error.localizedDescription.UTF8String : "failed");
        }
        if (!nr0Ok) {
            if (cbUps0) [cbUps0 waitUntilCompleted];
            dispatch_group_wait(u0Grp, DISPATCH_TIME_FOREVER);
            dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
            if (err_out) *err_out = dupErrFft(errStr);
            return -1;
        }
        if (useUps0Ane) {
            dispatch_group_wait(u0Grp, DISPATCH_TIME_FOREVER);
            if (!u0Ok) {
                dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                if (err_out) *err_out = dupErrFft(u0Err);
                return -1;
            }
            uint32_t dims[4] = {1u, uint32_t(b->ups0W), uint32_t(b->t1Max), uint32_t(b->ups0Out->rowStride)};
            id<MTLCommandBuffer> cb = [b->queues[0] commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ms.ups0UnshufflePipe];
            [e setBuffer:b->ups0Out->buffer offset:0 atIndex:0];
            [e setBuffer:xs0Out offset:0 atIndex:1];
            [e setBuffer:b->baseUttsBuf offset:0 atIndex:2];
            [e setBuffer:b->x1Buf offset:0 atIndex:3];
            [e setBytes:dims length:16 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((maxLen0 + 1 + 31) / 32, 256 / 4, n_items) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            encodeInitStats3(e, 0, b->x1Buf);
            [e endEncoding];
            [cb commit];
            if (!waitCb(cb, errStr, "ups0_unshuffle")) {
                dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
        } else {
            if (!waitCb(cbUps0, errStr, "ups0")) {
                dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
            // Join ups0 + xs0Out -> x1Buf
            UpsParamsHost up = {256, 10, 5, 20, uint32_t(b->t1Max), 0, uint32_t(n_items), 0};
            id<MTLCommandBuffer> cb = [b->queues[0] commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ms.upsAddPipe];
            [e setBuffer:b->ym0 offset:0 atIndex:0];
            [e setBuffer:b->metaMtl offset:b->upsB[0] atIndex:1];
            [e setBuffer:xs0Out offset:0 atIndex:2];
            [e setBuffer:b->baseUttsBuf offset:0 atIndex:3];
            [e setBuffer:b->x1Buf offset:0 atIndex:4];
            [e setBytes:&up length:sizeof(up) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((maxLen1 + 31) / 32, 256 / 32, n_items) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            encodeInitStats3(e, 0, b->x1Buf);
            [e endEncoding];
            [cb commit];
            if (!waitCb(cb, errStr, "ups0_add")) {
                dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
        }
        }

        if (nr1At != 0) launchNr1();

        double tNr0 = prof ? nowMs() : 0.0;
        // 5. Stage 0 MRF: run rb0, rb1, rb2 with configurable concurrency (default 3)
        auto runMrfParallel = [&](int stageIdx, __strong id<MTLBuffer>* outs, std::string& eOut) -> bool {
            if (mrfConc == 1) {
                for (int j = 0; j < 3; ++j) {
                    if (!runResBlock(b->planRb[stageIdx * 3 + j], nil, nil, nil, 0, true, 2 + stageIdx * 3 + j, outs[j], eOut)) return false;
                }
                return true;
            }
            std::string errs[3];
            bool oks[3] = {true, true, true};
            std::string* errsPtr = errs;
            bool* oksPtr = oks;
            dispatch_semaphore_t sem = (mrfConc < 3) ? dispatch_semaphore_create(mrfConc) : nil;
            dispatch_group_t g = dispatch_group_create();
            for (int j = 0; j < 3; ++j) {
                const SpecRbPlan* plJ = &b->planRb[stageIdx * 3 + j];
                int pIdx = 2 + stageIdx * 3 + j;
                dispatch_group_async(g, qGlob, ^{
                    @autoreleasepool {
                        if (sem) dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                        if (!(*runRbPtr)(*plJ, nil, nil, nil, 0, true, pIdx, outs[j], errsPtr[j])) {
                            oksPtr[j] = false;
                        }
                        if (sem) dispatch_semaphore_signal(sem);
                    }
                });
            }
            dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
            for (int j = 0; j < 3; ++j) {
                if (!oks[j]) { eOut = errs[j]; return false; }
            }
            return true;
        };

        id<MTLBuffer> mrf0[3] = {nil, nil, nil};
        if (!runMrfParallel(0, mrf0, errStr)) {
            dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
            if (err_out) *err_out = dupErrFft(errStr);
            return -1;
        }

        double tMrf0 = prof ? nowMs() : 0.0;
        double tUps1Ane = tMrf0;
        double tWaitN1 = tMrf0;

        // Average mrf0[0..2] / 3 + LeakyReLU(0.1) -> ups1 (ANE polyphase when available, else MPS GEMM) + xs1Out -> x2Buf
        // Wait for nr1 AFTER avg3_to_ups1 + ups1Step so nr1 overlaps Stage-0->Stage-1 upsampling too!
        if (b->hasUps1Ane && (cur1 + uint32_t(n_items)) <= uint32_t(b->ups1H) * uint32_t(b->ups1W - 2)) {
            {
                uint32_t dims[4] = {uint32_t(b->ups1H), uint32_t(b->ups1W), uint32_t(b->t1Max), uint32_t(b->ups1In->rowStride)};
                id<MTLCommandBuffer> cb = [b->queues[0] commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e0 = [cb computeCommandEncoder];
                [e0 setComputePipelineState:ms.avg3ToUps1Pipe];
                [e0 setBuffer:mrf0[0] offset:0 atIndex:0];
                [e0 setBuffer:mrf0[1] offset:0 atIndex:1];
                [e0 setBuffer:mrf0[2] offset:0 atIndex:2];
                [e0 setBuffer:b->baseUttsBuf offset:0 atIndex:3];
                [e0 setBuffer:b->ups1In->buffer offset:0 atIndex:4];
                [e0 setBytes:dims length:16 atIndex:5];
                [e0 dispatchThreadgroups:MTLSizeMake((maxLen1 + 1 + 31) / 32, 256 / 8, n_items) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [e0 endEncoding];
                [cb commit];
                if (!waitCb(cb, errStr, "avg3_to_ups1")) {
                    dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                    if (err_out) *err_out = dupErrFft(errStr);
                    return -1;
                }
            }
            if (!b->ups1Step.run(errStr)) {
                dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
            tUps1Ane = prof ? nowMs() : 0.0;
            dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
            if (!n1Ok) { if (err_out) *err_out = dupErrFft(n1Err); return -1; }
            tWaitN1 = prof ? nowMs() : 0.0;
            {
                uint32_t dims[4] = {uint32_t(b->ups1H), uint32_t(b->ups1W), uint32_t(b->t2Max), uint32_t(b->ups1Out->rowStride)};
                id<MTLCommandBuffer> cb = [b->queues[0] commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e0 = [cb computeCommandEncoder];
                [e0 setComputePipelineState:ms.ups1UnshufflePipe];
                [e0 setBuffer:b->ups1Out->buffer offset:0 atIndex:0];
                [e0 setBuffer:xs1Out offset:0 atIndex:1];
                [e0 setBuffer:b->baseUttsBuf offset:0 atIndex:2];
                [e0 setBuffer:b->x2Buf offset:0 atIndex:3];
                [e0 setBytes:dims length:16 atIndex:4];
                [e0 dispatchThreadgroups:MTLSizeMake((maxLen1 + 1 + 31) / 32, 128 / 4, n_items) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                encodeInitStats3(e0, 1, b->x2Buf);
                [e0 endEncoding];
                [cb commit];
                if (!waitCb(cb, errStr, "ups1_unshuffle")) {
                    if (err_out) *err_out = dupErrFft(errStr);
                    return -1;
                }
            }
        } else {
            dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
            if (!n1Ok) { if (err_out) *err_out = dupErrFft(n1Err); return -1; }
            tUps1Ane = tMrf0;
            tWaitN1 = prof ? nowMs() : 0.0;
            uint32_t avgDims[4] = {256, cur1, uint32_t(b->t1Max), 0};
            id<MTLCommandBuffer> cb = [b->queues[0] commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e0 = [cb computeCommandEncoder];
            [e0 setComputePipelineState:ms.avg3NlcPipe];
            [e0 setBuffer:mrf0[0] offset:0 atIndex:0];
            [e0 setBuffer:mrf0[1] offset:0 atIndex:1];
            [e0 setBuffer:mrf0[2] offset:0 atIndex:2];
            [e0 setBuffer:b->s0Nlc offset:0 atIndex:3];
            [e0 setBytes:avgDims length:16 atIndex:4];
            [e0 dispatchThreadgroups:MTLSizeMake((cur1 + 31) / 32, 256 / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [e0 endEncoding];

            MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:cur1 columns:256 rowBytes:256 * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:12 * 128 columns:256 rowBytes:256 * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:cur1 columns:12 * 128 rowBytes:12 * 128 * 2 dataType:MPSDataTypeFloat16];
            MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:b->s0Nlc descriptor:dA];
            MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:b->metaMtl offset:b->upsW16[1] descriptor:dB];
            MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:b->ym1 descriptor:dC];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:ms.device transposeLeft:NO transposeRight:YES resultRows:cur1 resultColumns:12 * 128 interiorColumns:256 alpha:1.0 beta:0.0];
            [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];

            UpsParamsHost up = {128, 6, 3, 12, uint32_t(b->t2Max), 1, uint32_t(n_items), 0};
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ms.upsAddPipe];
            [e setBuffer:b->ym1 offset:0 atIndex:0];
            [e setBuffer:b->metaMtl offset:b->upsB[1] atIndex:1];
            [e setBuffer:xs1Out offset:0 atIndex:2];
            [e setBuffer:b->baseUttsBuf offset:0 atIndex:3];
            [e setBuffer:b->x2Buf offset:0 atIndex:4];
            [e setBytes:&up length:sizeof(up) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((maxLen2 + 31) / 32, 128 / 32, n_items) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            encodeInitStats3(e, 1, b->x2Buf);
            [e endEncoding];
            [cb commit];
            if (!waitCb(cb, errStr, "ups1_add")) {
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
        }
        double tUps1 = prof ? nowMs() : 0.0;
        // 7. Stage 1 MRF: run rb3, rb4, rb5 CONCURRENTLY!
        id<MTLBuffer> mrf1[3] = {nil, nil, nil};
        if (!runMrfParallel(1, mrf1, errStr)) {
            if (err_out) *err_out = dupErrFft(errStr);
            return -1;
        }
        double tMrf1 = prof ? nowMs() : 0.0;
        double tPost0 = tMrf1;

        // 8 & 9. Matrix-accelerated simdgroup_float8x8 conv_post + fused single-pass GPU iSTFT in ONE CB!
        uint32_t maxOutSamples = 0;
        for (int u = 0; u < n_items; ++u) maxOutSamples = std::max(maxOutSamples, baseUtts[u].len0 * 300u);
        {
            DirectConvParamsHost dp = {128, 22, 7, 1, 3, uint32_t(b->t2Max), uint32_t(b->t2Max), 2, uint32_t(n_items)};
            id<MTLCommandBuffer> cb = [b->queues[0] commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ms.convPostSgPipe];
            [e setBuffer:mrf1[0] offset:0 atIndex:0];
            [e setBuffer:mrf1[1] offset:0 atIndex:1];
            [e setBuffer:mrf1[2] offset:0 atIndex:2];
            [e setBuffer:b->postWSgBuf offset:0 atIndex:3];
            [e setBuffer:b->metaMtl offset:b->postB atIndex:4];
            [e setBuffer:b->baseUttsBuf offset:0 atIndex:5];
            [e setBuffer:b->logitsBuf offset:0 atIndex:6];
            [e setBytes:&dp length:sizeof(dp) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((maxLen2 + 31) / 32, n_items, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (gpuIstft) {
                uint32_t idims[4] = {uint32_t(b->t2Max), uint32_t(n_items), 0, 0};
                [e setComputePipelineState:ms.istftGpuPipe];
                [e setBuffer:b->logitsBuf offset:0 atIndex:0];
                [e setBuffer:ms.istftBasisBuf offset:0 atIndex:1];
                [e setBuffer:ms.istftWinSqBuf offset:0 atIndex:2];
                [e setBuffer:b->baseUttsBuf offset:0 atIndex:3];
                [e setBuffer:b->outAudioBuf offset:0 atIndex:4];
                [e setBytes:idims length:16 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((maxOutSamples + 319) / 320, n_items, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [e endEncoding];
            [cb commit];
            if (!waitCb(cb, errStr, "conv_post+istft")) {
                if (err_out) *err_out = dupErrFft(errStr);
                return -1;
            }
        }
        double tIstft0 = prof ? nowMs() : 0.0;
        if (gpuIstft) {
            const float* gpuAudio = (const float*)b->outAudioBuf.contents;
            for (int u = 0; u < n_items; ++u) {
                std::memcpy(items[u].out_audio, gpuAudio + size_t(baseUtts[u].start0) * 300,
                            size_t(baseUtts[u].len0) * 300 * sizeof(float));
            }
        } else {
        // Fallback CPU iSTFT (KOKORO_ANE_FFT_CPU_ISTFT=1)
        constexpr int bins = 11, nfft = 20, hop = 5, pad = 10, TILE = 256;
        const float* logBase = (const float*)b->logitsBuf.contents;
        const float* basis = ms.istftBasis.data();
        const float* winSq = ms.istftWinSq.data();

        auto runIstftOne = [&](int u, int maxParts) {
            const AneFftItemEx& it = items[u];
            const UttRangeHost& ur = baseUtts[u];
            const int frames = int(ur.len2);
            const int outSamples = it.valid_xpre * 300;
            int nParts = std::min(maxParts, std::max(1, outSamples / 16384));
            dispatch_apply(nParts, qGlob, ^(size_t part) {
                int sLo = int((int64_t(part) * outSamples) / nParts);
                int sHi = int((int64_t(part + 1) * outSamples) / nParts);
                std::memset(it.out_audio + sLo, 0, size_t(sHi - sLo) * sizeof(float));
                int fLo = std::max(0, (sLo + pad - nfft + 1 + hop - 1) / hop);
                int fHi = std::min(frames, (sHi - 1 + pad) / hop + 1);

                float tileReIm[TILE * 2 * bins];
                float tileFrames[TILE * nfft];
                for (int f0 = fLo; f0 < fHi; f0 += TILE) {
                    int nf = std::min(TILE, fHi - f0);
                    for (int fi = 0; fi < nf; ++fi) {
                        int t = int(ur.start2) + f0 + fi;
                        float* dst = tileReIm + size_t(fi) * 2 * bins;
                        for (int k = 0; k < bins; ++k) {
                            float mag = std::exp(logBase[size_t(k) * t2Stride + t]);
                            float ph = std::sin(logBase[size_t(bins + k) * t2Stride + t]);
                            dst[k] = mag * std::cos(ph);
                            dst[bins + k] = mag * std::sin(ph);
                        }
                    }
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                nf, nfft, 2 * bins, 1.0f, tileReIm, 2 * bins, basis, nfft, 0.0f, tileFrames, nfft);
                    for (int fi = 0; fi < nf; ++fi) {
                        int base = (f0 + fi) * hop - pad;
                        const float* fr = tileFrames + size_t(fi) * nfft;
                        int lo = std::max(0, sLo - base);
                        int hi = std::min(nfft, sHi - base);
                        for (int n = lo; n < hi; ++n) it.out_audio[base + n] += fr[n];
                    }
                }
                constexpr float inv15 = 1.0f / 1.5f;
                int intLo = std::max(sLo, 10);
                int intHi = std::min(sHi, outSamples - 10);
                for (int i = intLo; i < intHi; ++i) it.out_audio[i] *= inv15;
                for (int i = sLo; i < std::min(sHi, 10); ++i) {
                    float e = 0.0f;
                    for (int f = 0; f < std::min(frames, 6); ++f) {
                        int n = i - (f * hop - pad);
                        if (n >= 0 && n < nfft) e += winSq[n];
                    }
                    if (e > 1e-8f) it.out_audio[i] /= e;
                }
                for (int i = std::max(sLo, outSamples - 10); i < sHi; ++i) {
                    float e = 0.0f;
                    for (int f = std::max(0, frames - 6); f < frames; ++f) {
                        int n = i - (f * hop - pad);
                        if (n >= 0 && n < nfft) e += winSq[n];
                    }
                    if (e > 1e-8f) it.out_audio[i] /= e;
                }
            });
        };

        if (n_items == 1) {
            runIstftOne(0, 8);
        } else {
            dispatch_apply(n_items, qGlob, ^(size_t u) { runIstftOne(int(u), 2); });
        }
        }

        if (prof) {
            double tEnd = nowMs();
            double eta0 = s0CapSum.load() ? (100.0 * double(s0ActSum.load()) / double(s0CapSum.load())) : 0.0;
            double eta1 = s1CapSum.load() ? (100.0 * double(s1ActSum.load()) / double(s1CapSum.load())) : 0.0;
            fprintf(stderr,
                    "PROF total=%.2fms | prep=%.2f nr0+ups0=%.2f mrf0=%.2f ups1Ane=%.2f n1Join=%.2f ups1Unsh=%.2f mrf1=%.2f post+istft=%.2f copy=%.2f | rb=[nr0:%.2f nr1:%.2f rb0:%.2f rb1:%.2f rb2:%.2f rb3:%.2f rb4:%.2f rb5:%.2f] | gpuCbSum=%.2f eta0=%.1f%% eta1=%.1f%%\n",
                    tEnd - t0, tPrep - t0, tNr0 - tPrep, tMrf0 - tNr0, tUps1Ane - tMrf0, tWaitN1 - tUps1Ane,
                    tUps1 - tWaitN1, tMrf1 - tUps1, tIstft0 - tPost0, tEnd - tIstft0,
                    rbWallMs[0], rbWallMs[1], rbWallMs[2], rbWallMs[3], rbWallMs[4], rbWallMs[5], rbWallMs[6], rbWallMs[7],
                    totGpuHwMs.load(), eta0, eta1);
        }
        return 0;
    }
}

int ane_fft_bucket_synthesize_packed(AneFftBucket* b, const AneFftItem* items, int n_items, char** err_out) {
    if (!b || !items || n_items < 1 || n_items > b->maxUtts) {
        if (err_out) *err_out = dupErrFft("invalid ane_fft args or n_items > max_utts");
        return -1;
    }
    std::vector<AneFftItemEx> ex(n_items);
    for (int u = 0; u < n_items; ++u) {
        ex[u] = {items[u].xpre_nlc, nullptr, items[u].valid_xpre, items[u].har_nlc, nullptr,
                 items[u].har_frames, items[u].style128, items[u].out_audio, 0, nullptr, nullptr, 0.0f, 0};
    }
    return ane_fft_bucket_synthesize_packed_ex(b, ex.data(), n_items, err_out);
}

// =================================================================================================
// Cycle 8 Breakthrough: Fused 5-Block Decoder Frontend (F0_conv + N_conv + asr_res + encode +
// decode[0..3] + LeakyReLU(0.1)) on M4 ANE via zero-copy IOSurfaces (`ane_front.mlpackage`).
// Runs 5.3x faster than GPU solo (0.80 / 1.53 / 3.05 / 7.33 ms for T=128/256/512/1024) at 51.66 dB
// SNR with 0% Metal GPU and 0% CPU SME usage!
// =================================================================================================

struct AneFrontBucket {
    int T = 0;
    bool hasF0n = false;
    bool hasNOnly = false;
    MLModel* model = nil;
    std::unique_ptr<SharedSpecTensor> asrIn;
    std::unique_ptr<SharedSpecTensor> sharedIn; // used when hasF0n || hasNOnly ([512, T])
    std::unique_ptr<SharedSpecTensor> f0In;     // used when !hasF0n ([1, 2T])
    std::unique_ptr<SharedSpecTensor> nIn;      // used when !hasF0n && !hasNOnly ([1, 2T])
    std::unique_ptr<SharedSpecTensor> sIn;      // s (or s_dec)
    std::unique_ptr<SharedSpecTensor> sPredIn;  // used when hasF0n || hasNOnly ([128, 1])
    std::unique_ptr<SharedSpecTensor> maskIn;
    std::unique_ptr<SharedSpecTensor> invfIn;
    std::unique_ptr<SharedSpecTensor> outT;     // [512, 2T] or [513, 2T] when hasF0n
    SpecStepBinding step;
    std::mutex mtx;
};

struct AneFront {
    std::vector<std::unique_ptr<AneFrontBucket>> buckets; // sorted ascending by T
    int maxT = 0;
    bool hasF0n = false;
    bool hasNOnly = false;
};

static inline void f32ToF16Row(const float* src, __fp16* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = vld1q_f32(src + i);
        float32x4_t b = vld1q_f32(src + i + 4);
        vst1q_f16(dst + i, vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
    }
    for (; i < n; ++i) dst[i] = (__fp16)src[i];
}

// Cache-tiled 8x8 NEON transpose of [512, len2] (stride outRs) fp16 -> [len2, 512] u16.
static void transpose512CFirstToNlc(const uint16_t* src, size_t outRs, int len2, uint16_t* dst) {
    int t = 0;
    for (; t + 8 <= len2; t += 8) {
        for (int c = 0; c < 512; c += 8) {
            const uint16_t* s0 = src + size_t(c) * outRs + t;
            uint16x8_t r0 = vld1q_u16(s0 + 0 * outRs);
            uint16x8_t r1 = vld1q_u16(s0 + 1 * outRs);
            uint16x8_t r2 = vld1q_u16(s0 + 2 * outRs);
            uint16x8_t r3 = vld1q_u16(s0 + 3 * outRs);
            uint16x8_t r4 = vld1q_u16(s0 + 4 * outRs);
            uint16x8_t r5 = vld1q_u16(s0 + 5 * outRs);
            uint16x8_t r6 = vld1q_u16(s0 + 6 * outRs);
            uint16x8_t r7 = vld1q_u16(s0 + 7 * outRs);
            // Stage 1: 16-bit transpose pairs
            uint16x8_t a0 = vtrn1q_u16(r0, r1), a1 = vtrn2q_u16(r0, r1);
            uint16x8_t a2 = vtrn1q_u16(r2, r3), a3 = vtrn2q_u16(r2, r3);
            uint16x8_t a4 = vtrn1q_u16(r4, r5), a5 = vtrn2q_u16(r4, r5);
            uint16x8_t a6 = vtrn1q_u16(r6, r7), a7 = vtrn2q_u16(r6, r7);
            // Stage 2: 32-bit transpose quads
            uint32x4_t b0 = vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
            uint32x4_t b2 = vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
            uint32x4_t b1 = vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
            uint32x4_t b3 = vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
            uint32x4_t b4 = vtrn1q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
            uint32x4_t b6 = vtrn2q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
            uint32x4_t b5 = vtrn1q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
            uint32x4_t b7 = vtrn2q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
            // Stage 3: 64-bit transpose octets -> columns become rows [t+0..t+7][c..c+7]
            uint16_t* d0 = dst + size_t(t) * 512 + c;
            vst1q_u16(d0 + 0 * 512, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4))));
            vst1q_u16(d0 + 4 * 512, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4))));
            vst1q_u16(d0 + 1 * 512, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5))));
            vst1q_u16(d0 + 5 * 512, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5))));
            vst1q_u16(d0 + 2 * 512, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6))));
            vst1q_u16(d0 + 6 * 512, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6))));
            vst1q_u16(d0 + 3 * 512, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7))));
            vst1q_u16(d0 + 7 * 512, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7))));
        }
    }
    for (; t < len2; ++t) {
        uint16_t* row = dst + size_t(t) * 512;
        for (int c = 0; c < 512; ++c) {
            row[c] = src[size_t(c) * outRs + t];
        }
    }
}

AneFront* ane_front_load(const char* dir_c, const char* cache_dir_c, char** err_out) {
    @autoreleasepool {
        auto& ms = getFftMetal();
        if (!ms.initError.empty()) { if (err_out) *err_out = dupErrFft(ms.initError); return nullptr; }
        NSString* dir = @(dir_c);
        NSString* cacheDir = cache_dir_c ? @(cache_dir_c) : dir;
        NSString* planPath = [dir stringByAppendingPathComponent:@"ane_front_plan.json"];
        NSData* pdata = [NSData dataWithContentsOfFile:planPath];
        if (!pdata) { if (err_out) *err_out = dupErrFft("failed to read ane_front_plan.json"); return nullptr; }
        NSError* err = nil;
        NSDictionary* plan = [NSJSONSerialization JSONObjectWithData:pdata options:0 error:&err];
        if (!plan) { if (err_out) *err_out = dupErrFft("invalid ane_front_plan.json"); return nullptr; }
        NSArray* bArr = plan[@"buckets"];
        NSString* pkgName = plan[@"pkg"] ?: @"ane_front.mlpackage";
        const bool hasF0n = plan[@"has_f0n"] ? [plan[@"has_f0n"] boolValue] : false;
        const bool hasNOnly = !hasF0n && (plan[@"has_n_only"] ? [plan[@"has_n_only"] boolValue] : false);
        if (!bArr || bArr.count == 0) { if (err_out) *err_out = dupErrFft("ane_front_plan.json: empty buckets"); return nullptr; }

        std::vector<int> ts;
        ts.reserve(bArr.count);
        for (NSNumber* num in bArr) {
            int t = [num intValue];
            if (t > 0) ts.push_back(t);
        }
        std::sort(ts.begin(), ts.end());
        if (ts.empty()) { if (err_out) *err_out = dupErrFft("ane_front_plan.json: no valid buckets"); return nullptr; }

        NSFileManager* fm = [NSFileManager defaultManager];
        NSString* baseStem = [pkgName stringByDeletingPathExtension];
        NSString* mlcName = hasF0n
            ? [NSString stringWithFormat:@"%@_f0n.mlmodelc", baseStem]
            : (hasNOnly
                ? [NSString stringWithFormat:@"%@_nonly.mlmodelc", baseStem]
                : [baseStem stringByAppendingPathExtension:@"mlmodelc"]);
        NSString* pkg = [dir stringByAppendingPathComponent:pkgName];
        NSString* mlcInDir = [dir stringByAppendingPathComponent:mlcName];
        NSString* mlcInCache = [cacheDir stringByAppendingPathComponent:mlcName];
        BOOL hasPkg = [fm fileExistsAtPath:pkg];
        auto isFresh = [&](NSString* cand) -> BOOL {
            if (![fm fileExistsAtPath:cand]) return NO;
            if (!hasPkg) return YES;
            NSDate* dPkg = [fm attributesOfItemAtPath:pkg error:nil][NSFileModificationDate];
            NSDate* dCan = [fm attributesOfItemAtPath:cand error:nil][NSFileModificationDate];
            return !(dPkg && dCan && [dPkg compare:dCan] == NSOrderedDescending);
        };
        NSString* modelPath = nil;
        if (isFresh(mlcInDir)) {
            modelPath = mlcInDir;
        } else if (isFresh(mlcInCache)) {
            modelPath = mlcInCache;
        } else {
            if (!hasPkg) { if (err_out) *err_out = dupErrFft("missing ane_front.mlpackage"); return nullptr; }
            [fm createDirectoryAtPath:cacheDir withIntermediateDirectories:YES attributes:nil error:nil];
            NSURL* tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkg] error:&err];
            if (!tmp) {
                if (err_out) *err_out = dupErrFft(std::string("compile ane_front failed: ") + (err ? err.localizedDescription.UTF8String : ""));
                return nullptr;
            }
            [fm removeItemAtPath:mlcInCache error:nil];
            NSError* moveErr = nil;
            if (![fm moveItemAtURL:tmp toURL:[NSURL fileURLWithPath:mlcInCache] error:&moveErr]) {
                [fm removeItemAtURL:tmp error:nil];
                if (![fm fileExistsAtPath:mlcInCache]) {
                    if (err_out) *err_out = dupErrFft(std::string("install ane_front mlmodelc failed: ") + (moveErr ? moveErr.localizedDescription.UTF8String : ""));
                    return nullptr;
                }
            }
            modelPath = mlcInCache;
        }

        NSURL* modelURL = [NSURL fileURLWithPath:modelPath];
        const size_t nB = ts.size();
        std::vector<MLModel*> loaded(nB, nil);
        std::vector<std::string> loadErrs(nB);
        auto* loadedPtr = loaded.data();
        auto* errsPtr = loadErrs.data();
        const int* tsPtr = ts.data();
        dispatch_apply(nB, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                NSError* lerr = nil;
                MLModelConfiguration* cfg = [MLModelConfiguration new];
                cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                cfg.functionName = [NSString stringWithFormat:@"front_t%d", tsPtr[i]];
                MLModel* m = [MLModel modelWithContentsOfURL:modelURL configuration:cfg error:&lerr];
                if (!m) {
                    errsPtr[i] = "load front_t" + std::to_string(tsPtr[i]) + ": " + (lerr ? lerr.localizedDescription.UTF8String : "");
                } else {
                    loadedPtr[i] = m;
                }
            }
        });

        auto* f = new AneFront();
        f->hasF0n = hasF0n;
        f->hasNOnly = hasNOnly;
        std::string bErr;
        for (size_t i = 0; i < nB; ++i) {
            if (!loaded[i]) {
                std::string em = loadErrs[i].empty() ? "ane_front load failed" : loadErrs[i];
                delete f;
                if (err_out) *err_out = dupErrFft(em);
                return nullptr;
            }
            auto fb = std::make_unique<AneFrontBucket>();
            int T = ts[i];
            fb->T = T;
            fb->hasF0n = hasF0n;
            fb->hasNOnly = hasNOnly;
            fb->model = loaded[i];
            fb->asrIn = std::make_unique<SharedSpecTensor>();
            fb->sIn = std::make_unique<SharedSpecTensor>();
            fb->maskIn = std::make_unique<SharedSpecTensor>();
            fb->invfIn = std::make_unique<SharedSpecTensor>();
            fb->outT = std::make_unique<SharedSpecTensor>();
            bool ok = fb->asrIn->init2d(ms.device, 512, 1, T, bErr)
                && fb->sIn->init2d(ms.device, 128, 1, 1, bErr)
                && fb->maskIn->init2d(ms.device, 1, 1, T, bErr)
                && fb->invfIn->init2d(ms.device, 1, 1, 1, bErr);
            if (hasF0n) {
                fb->sharedIn = std::make_unique<SharedSpecTensor>();
                fb->sPredIn = std::make_unique<SharedSpecTensor>();
                ok = ok
                    && fb->sharedIn->init2d(ms.device, 512, 1, T, bErr)
                    && fb->sPredIn->init2d(ms.device, 128, 1, 1, bErr)
                    && fb->outT->init2d(ms.device, 513, 1, 2 * T, bErr)
                    && fb->step.initMulti("front_t" + std::to_string(T), fb->model, {
                        {"asr", fb->asrIn.get()},
                        {"shared", fb->sharedIn.get()},
                        {"s_dec", fb->sIn.get()},
                        {"s_pred", fb->sPredIn.get()},
                        {"mask", fb->maskIn.get()},
                        {"invf", fb->invfIn.get()},
                    }, fb->outT.get(), bErr);
            } else if (hasNOnly) {
                fb->sharedIn = std::make_unique<SharedSpecTensor>();
                fb->f0In = std::make_unique<SharedSpecTensor>();
                fb->sPredIn = std::make_unique<SharedSpecTensor>();
                ok = ok
                    && fb->sharedIn->init2d(ms.device, 512, 1, T, bErr)
                    && fb->f0In->init2d(ms.device, 1, 1, 2 * T, bErr)
                    && fb->sPredIn->init2d(ms.device, 128, 1, 1, bErr)
                    && fb->outT->init2d(ms.device, 512, 1, 2 * T, bErr)
                    && fb->step.initMulti("front_t" + std::to_string(T), fb->model, {
                        {"asr", fb->asrIn.get()},
                        {"shared", fb->sharedIn.get()},
                        {"f0", fb->f0In.get()},
                        {"s_dec", fb->sIn.get()},
                        {"s_pred", fb->sPredIn.get()},
                        {"mask", fb->maskIn.get()},
                        {"invf", fb->invfIn.get()},
                    }, fb->outT.get(), bErr);
            } else {
                fb->f0In = std::make_unique<SharedSpecTensor>();
                fb->nIn = std::make_unique<SharedSpecTensor>();
                ok = ok
                    && fb->f0In->init2d(ms.device, 1, 1, 2 * T, bErr)
                    && fb->nIn->init2d(ms.device, 1, 1, 2 * T, bErr)
                    && fb->outT->init2d(ms.device, 512, 1, 2 * T, bErr)
                    && fb->step.initMulti("front_t" + std::to_string(T), fb->model, {
                        {"asr", fb->asrIn.get()},
                        {"f0", fb->f0In.get()},
                        {"n", fb->nIn.get()},
                        {"s", fb->sIn.get()},
                        {"mask", fb->maskIn.get()},
                        {"invf", fb->invfIn.get()},
                    }, fb->outT.get(), bErr);
            }
            if (!ok) {
                delete f;
                if (err_out) *err_out = dupErrFft(bErr);
                return nullptr;
            }
            f->maxT = std::max(f->maxT, T);
            f->buckets.push_back(std::move(fb));
        }
        return f;
    }
}

void ane_front_free(AneFront* f) {
    if (!f) return;
    @autoreleasepool { delete f; }
}

int ane_front_max_frames(const AneFront* f) {
    return f ? f->maxT : 0;
}

int ane_front_has_f0n(const AneFront* f) {
    return (f && f->hasF0n) ? 1 : 0;
}

int ane_front_run_n_only(
    AneFront* f,
    const float* asr_ncl,
    const float* shared_nlc,
    const float* f0,
    const float* ref_s256,
    int frames,
    uint16_t* out_xpre_f16_nlc,
    char** err_out
) {
    if (!f || !f->hasNOnly || !asr_ncl || !shared_nlc || !f0 || !ref_s256 || !out_xpre_f16_nlc || frames <= 0) {
        if (err_out) *err_out = dupErrFft("invalid ane_front_run_n_only args");
        return -1;
    }
    AneFrontBucket* bk = nullptr;
    for (auto& p : f->buckets) {
        if (p->T >= frames) { bk = p.get(); break; }
    }
    if (!bk) {
        if (err_out) *err_out = dupErrFft("frames exceed ane_front max bucket");
        return -1;
    }
    std::lock_guard<std::mutex> guard(bk->mtx);
    @autoreleasepool {
        const int T = bk->T;
        const int F = frames;
        const int F2 = 2 * F;
        const int T2 = 2 * T;
        __fp16* asrDst = (__fp16*)bk->asrIn->buffer.contents;
        const size_t asrRs = size_t(bk->asrIn->rowStride);
        for (int c = 0; c < 512; ++c) {
            __fp16* row = asrDst + size_t(c) * asrRs;
            f32ToF16Row(asr_ncl + size_t(c) * size_t(F), row, F);
            if (F < T) std::memset(row + F, 0, size_t(T - F) * 2);
        }
        __fp16* shDst = (__fp16*)bk->sharedIn->buffer.contents;
        const size_t shRs = size_t(bk->sharedIn->rowStride);
        int t = 0;
        for (; t + 8 <= F; t += 8) {
            for (int c = 0; c < 512; c += 8) {
                uint16x8_t r[8];
                for (int k = 0; k < 8; ++k) {
                    const float* s = shared_nlc + size_t(t + k) * 512 + c;
                    float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(s)), vcvt_f16_f32(vld1q_f32(s + 4)));
                    r[k] = vreinterpretq_u16_f16(h);
                }
                uint16x8_t a0 = vtrn1q_u16(r[0], r[1]), a1 = vtrn2q_u16(r[0], r[1]);
                uint16x8_t a2 = vtrn1q_u16(r[2], r[3]), a3 = vtrn2q_u16(r[2], r[3]);
                uint16x8_t a4 = vtrn1q_u16(r[4], r[5]), a5 = vtrn2q_u16(r[4], r[5]);
                uint16x8_t a6 = vtrn1q_u16(r[6], r[7]), a7 = vtrn2q_u16(r[6], r[7]);
                uint32x4_t b0 = vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
                uint32x4_t b2 = vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
                uint32x4_t b1 = vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
                uint32x4_t b3 = vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
                uint32x4_t b4 = vtrn1q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
                uint32x4_t b6 = vtrn2q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
                uint32x4_t b5 = vtrn1q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
                uint32x4_t b7 = vtrn2q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
                uint16_t* d = (uint16_t*)(shDst + size_t(c) * shRs + t);
                vst1q_u16(d + 0 * shRs, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4))));
                vst1q_u16(d + 4 * shRs, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4))));
                vst1q_u16(d + 1 * shRs, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5))));
                vst1q_u16(d + 5 * shRs, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5))));
                vst1q_u16(d + 2 * shRs, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6))));
                vst1q_u16(d + 6 * shRs, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6))));
                vst1q_u16(d + 3 * shRs, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7))));
                vst1q_u16(d + 7 * shRs, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7))));
            }
        }
        for (; t < F; ++t) {
            const float* s = shared_nlc + size_t(t) * 512;
            for (int c = 0; c < 512; ++c) shDst[size_t(c) * shRs + t] = (__fp16)s[c];
        }
        if (F < T) {
            for (int c = 0; c < 512; ++c) std::memset(shDst + size_t(c) * shRs + F, 0, size_t(T - F) * 2);
        }
        __fp16* f0Dst = (__fp16*)bk->f0In->buffer.contents;
        f32ToF16Row(f0, f0Dst, F2);
        if (F2 < T2) std::memset(f0Dst + F2, 0, size_t(T2 - F2) * 2);
        __fp16* sdDst = (__fp16*)bk->sIn->buffer.contents;
        const size_t sdRs = size_t(bk->sIn->rowStride);
        __fp16* spDst = (__fp16*)bk->sPredIn->buffer.contents;
        const size_t spRs = size_t(bk->sPredIn->rowStride);
        for (int c = 0; c < 128; ++c) {
            sdDst[size_t(c) * sdRs] = (__fp16)ref_s256[c];
            spDst[size_t(c) * spRs] = (__fp16)ref_s256[128 + c];
        }
        __fp16* mDst = (__fp16*)bk->maskIn->buffer.contents;
        const __fp16 oneH = (__fp16)1.0f;
        for (int i = 0; i < F; ++i) mDst[i] = oneH;
        if (F < T) std::memset(mDst + F, 0, size_t(T - F) * 2);
        ((__fp16*)bk->invfIn->buffer.contents)[0] = (__fp16)(float(T) / float(F));

        std::string errStr;
        if (!bk->step.run(errStr)) {
            if (err_out) *err_out = dupErrFft(errStr);
            return -1;
        }
        const uint16_t* outSrc = (const uint16_t*)bk->outT->buffer.contents;
        transpose512CFirstToNlc(outSrc, size_t(bk->outT->rowStride), F2, out_xpre_f16_nlc);
        return 0;
    }
}

int ane_front_run_f0n(
    AneFront* f,
    const float* asr_ncl,
    const float* shared_nlc,
    const float* ref_s256,
    int frames,
    uint16_t* out_xpre_f16_nlc,
    float* out_f0,
    char** err_out
) {
    if (!f || !f->hasF0n || !asr_ncl || !shared_nlc || !ref_s256 || !out_xpre_f16_nlc || !out_f0 || frames <= 0) {
        if (err_out) *err_out = dupErrFft("invalid ane_front_run_f0n args");
        return -1;
    }
    AneFrontBucket* bk = nullptr;
    for (auto& p : f->buckets) {
        if (p->T >= frames) { bk = p.get(); break; }
    }
    if (!bk) {
        if (err_out) *err_out = dupErrFft("frames exceed ane_front max bucket");
        return -1;
    }
    std::lock_guard<std::mutex> guard(bk->mtx);
    @autoreleasepool {
        const bool prof = std::getenv("KOKORO_ANE_FRONT_PROF") != nullptr;
        auto nowMs = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = prof ? nowMs() : 0.0;
        const int T = bk->T;
        const int F = frames;
        const int F2 = 2 * F;
        // Pack asr [512, F] -> asrIn [512, T] fp16
        __fp16* asrDst = (__fp16*)bk->asrIn->buffer.contents;
        const size_t asrRs = size_t(bk->asrIn->rowStride);
        for (int c = 0; c < 512; ++c) {
            __fp16* row = asrDst + size_t(c) * asrRs;
            f32ToF16Row(asr_ncl + size_t(c) * size_t(F), row, F);
            if (F < T) std::memset(row + F, 0, size_t(T - F) * 2);
        }
        // Pack shared [F, 512] (NLC) -> sharedIn [512, T] fp16 (cache-tiled 8x8 f32->f16 transpose!)
        __fp16* shDst = (__fp16*)bk->sharedIn->buffer.contents;
        const size_t shRs = size_t(bk->sharedIn->rowStride);
        int t = 0;
        for (; t + 8 <= F; t += 8) {
            for (int c = 0; c < 512; c += 8) {
                uint16x8_t r[8];
                for (int k = 0; k < 8; ++k) {
                    const float* s = shared_nlc + size_t(t + k) * 512 + c;
                    float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(s)), vcvt_f16_f32(vld1q_f32(s + 4)));
                    r[k] = vreinterpretq_u16_f16(h);
                }
                uint16x8_t a0 = vtrn1q_u16(r[0], r[1]), a1 = vtrn2q_u16(r[0], r[1]);
                uint16x8_t a2 = vtrn1q_u16(r[2], r[3]), a3 = vtrn2q_u16(r[2], r[3]);
                uint16x8_t a4 = vtrn1q_u16(r[4], r[5]), a5 = vtrn2q_u16(r[4], r[5]);
                uint16x8_t a6 = vtrn1q_u16(r[6], r[7]), a7 = vtrn2q_u16(r[6], r[7]);
                uint32x4_t b0 = vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
                uint32x4_t b2 = vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
                uint32x4_t b1 = vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
                uint32x4_t b3 = vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
                uint32x4_t b4 = vtrn1q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
                uint32x4_t b6 = vtrn2q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
                uint32x4_t b5 = vtrn1q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
                uint32x4_t b7 = vtrn2q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
                uint16_t* d = (uint16_t*)(shDst + size_t(c) * shRs + t);
                vst1q_u16(d + 0 * shRs, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4))));
                vst1q_u16(d + 4 * shRs, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4))));
                vst1q_u16(d + 1 * shRs, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5))));
                vst1q_u16(d + 5 * shRs, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5))));
                vst1q_u16(d + 2 * shRs, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6))));
                vst1q_u16(d + 6 * shRs, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6))));
                vst1q_u16(d + 3 * shRs, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7))));
                vst1q_u16(d + 7 * shRs, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7))));
            }
        }
        for (; t < F; ++t) {
            const float* s = shared_nlc + size_t(t) * 512;
            for (int c = 0; c < 512; ++c) shDst[size_t(c) * shRs + t] = (__fp16)s[c];
        }
        if (F < T) {
            for (int c = 0; c < 512; ++c) std::memset(shDst + size_t(c) * shRs + F, 0, size_t(T - F) * 2);
        }
        // Pack s_dec [128, 1] and s_pred [128, 1]
        __fp16* sdDst = (__fp16*)bk->sIn->buffer.contents;
        const size_t sdRs = size_t(bk->sIn->rowStride);
        __fp16* spDst = (__fp16*)bk->sPredIn->buffer.contents;
        const size_t spRs = size_t(bk->sPredIn->rowStride);
        for (int c = 0; c < 128; ++c) {
            sdDst[size_t(c) * sdRs] = (__fp16)ref_s256[c];
            spDst[size_t(c) * spRs] = (__fp16)ref_s256[128 + c];
        }
        // Pack mask [T] and invf [1]
        __fp16* mDst = (__fp16*)bk->maskIn->buffer.contents;
        const __fp16 oneH = (__fp16)1.0f;
        for (int i = 0; i < F; ++i) mDst[i] = oneH;
        if (F < T) std::memset(mDst + F, 0, size_t(T - F) * 2);
        ((__fp16*)bk->invfIn->buffer.contents)[0] = (__fp16)(float(T) / float(F));

        double tPack = prof ? nowMs() : 0.0;
        std::string errStr;
        if (!bk->step.run(errStr)) {
            if (err_out) *err_out = dupErrFft(errStr);
            return -1;
        }
        double tRun = prof ? nowMs() : 0.0;
        const uint16_t* outSrc = (const uint16_t*)bk->outT->buffer.contents;
        const size_t outRs = size_t(bk->outT->rowStride);
        transpose512CFirstToNlc(outSrc, outRs, F2, out_xpre_f16_nlc);
        const __fp16* f0Row = (const __fp16*)(outSrc + size_t(512) * outRs);
        int i = 0;
        for (; i + 8 <= F2; i += 8) {
            float16x8_t h = vld1q_f16(f0Row + i);
            vst1q_f32(out_f0 + i, vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(out_f0 + i + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
        for (; i < F2; ++i) out_f0[i] = float(f0Row[i]);
        if (prof) {
            double tEnd = nowMs();
            fprintf(stderr, "[ane-front-f0n] F=%d T=%d pack=%.2fms ane=%.2fms xpose=%.2fms tot=%.2fms\n",
                    F, T, tPack - t0, tRun - tPack, tEnd - tRun, tEnd - t0);
        }
        return 0;
    }
}

int ane_front_run(
    AneFront* f,
    const float* asr_ncl,
    const float* f0,
    const float* n,
    const float* style128,
    int frames,
    uint16_t* out_xpre_f16_nlc,
    char** err_out
) {
    if (!f || !asr_ncl || !f0 || !n || !style128 || !out_xpre_f16_nlc || frames <= 0) {
        if (err_out) *err_out = dupErrFft("invalid ane_front_run args");
        return -1;
    }
    AneFrontBucket* bk = nullptr;
    for (auto& p : f->buckets) {
        if (p->T >= frames) { bk = p.get(); break; }
    }
    if (!bk) {
        if (err_out) *err_out = dupErrFft("frames exceed ane_front max bucket");
        return -1;
    }
    std::lock_guard<std::mutex> guard(bk->mtx);
    @autoreleasepool {
        const bool prof = std::getenv("KOKORO_ANE_FRONT_PROF") != nullptr;
        auto nowMs = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = prof ? nowMs() : 0.0;
        const int T = bk->T;
        const int F = frames;
        const int F2 = 2 * F;
        const int T2 = 2 * T;
        // Pack asr [512, F] -> asrIn [512, T] fp16
        __fp16* asrDst = (__fp16*)bk->asrIn->buffer.contents;
        const size_t asrRs = size_t(bk->asrIn->rowStride);
        for (int c = 0; c < 512; ++c) {
            __fp16* row = asrDst + size_t(c) * asrRs;
            f32ToF16Row(asr_ncl + size_t(c) * size_t(F), row, F);
            if (F < T) std::memset(row + F, 0, size_t(T - F) * 2);
        }
        // Pack f0, n [2F] -> [2T] fp16
        __fp16* f0Dst = (__fp16*)bk->f0In->buffer.contents;
        __fp16* nDst = (__fp16*)bk->nIn->buffer.contents;
        f32ToF16Row(f0, f0Dst, F2);
        f32ToF16Row(n, nDst, F2);
        if (F2 < T2) {
            std::memset(f0Dst + F2, 0, size_t(T2 - F2) * 2);
            std::memset(nDst + F2, 0, size_t(T2 - F2) * 2);
        }
        // Pack s [128, 1] fp16
        __fp16* sDst = (__fp16*)bk->sIn->buffer.contents;
        const size_t sRs = size_t(bk->sIn->rowStride);
        for (int c = 0; c < 128; ++c) sDst[size_t(c) * sRs] = (__fp16)style128[c];
        // Pack mask [T] and invf [1]
        __fp16* mDst = (__fp16*)bk->maskIn->buffer.contents;
        const __fp16 oneH = (__fp16)1.0f;
        for (int i = 0; i < F; ++i) mDst[i] = oneH;
        if (F < T) std::memset(mDst + F, 0, size_t(T - F) * 2);
        ((__fp16*)bk->invfIn->buffer.contents)[0] = (__fp16)(float(T) / float(F));

        double tPack = prof ? nowMs() : 0.0;
        std::string errStr;
        if (!bk->step.run(errStr)) {
            if (err_out) *err_out = dupErrFft(errStr);
            return -1;
        }
        double tRun = prof ? nowMs() : 0.0;
        const uint16_t* outSrc = (const uint16_t*)bk->outT->buffer.contents;
        transpose512CFirstToNlc(outSrc, size_t(bk->outT->rowStride), F2, out_xpre_f16_nlc);
        if (prof) {
            double tEnd = nowMs();
            fprintf(stderr, "[ane-front] F=%d T=%d pack=%.2fms ane=%.2fms xpose=%.2fms tot=%.2fms\n",
                    F, T, tPack - t0, tRun - tPack, tEnd - tRun, tEnd - t0);
        }
        return 0;
    }
}

} // extern "C"

#ifdef ANE_FFT_STANDALONE
int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <bundle_dir> <t0_max> <input_dump.bin>\n", argv[0]);
        return 1;
    }
    const char* dir = argv[1];
    int t0Max = atoi(argv[2]);
    const char* binPath = argv[3];

    auto tLoad0 = std::chrono::steady_clock::now();
    char* err = nullptr;
    AneFftBucket* b = ane_fft_bucket_load(dir, dir, t0Max, &err);
    auto tLoad1 = std::chrono::steady_clock::now();
    if (!b) { fprintf(stderr, "load failed: %s\n", err ? err : "?"); return 1; }
    printf("Loaded t0Max=%d in %.3f s\n", t0Max, std::chrono::duration<double>(tLoad1 - tLoad0).count());

    // Read binary fixture: int32 n_items, then per item: int32 valid_xpre, int32 har_frames, float xpre[valid_xpre*512], float har[har_frames*22], float style[128], float ref_audio[valid_xpre*300]
    FILE* f = fopen(binPath, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", binPath); return 1; }
    int32_t nItems = 0;
    fread(&nItems, 4, 1, f);
    struct HostItem {
        int32_t vx, hf;
        std::vector<float> xpre, har, style, ref, out;
    };
    std::vector<HostItem> hi(nItems);
    std::vector<AneFftItem> items(nItems);
    for (int u = 0; u < nItems; ++u) {
        fread(&hi[u].vx, 4, 1, f);
        fread(&hi[u].hf, 4, 1, f);
        hi[u].xpre.resize(size_t(hi[u].vx) * 512);
        hi[u].har.resize(size_t(hi[u].hf) * 22);
        hi[u].style.resize(128);
        hi[u].ref.resize(size_t(hi[u].vx) * 300);
        hi[u].out.resize(size_t(hi[u].vx) * 300);
        fread(hi[u].xpre.data(), 4, hi[u].xpre.size(), f);
        fread(hi[u].har.data(), 4, hi[u].har.size(), f);
        fread(hi[u].style.data(), 4, 128, f);
        fread(hi[u].ref.data(), 4, hi[u].ref.size(), f);
        items[u] = {hi[u].xpre.data(), hi[u].vx, hi[u].har.data(), hi[u].hf, hi[u].style.data(), hi[u].out.data()};
    }
    fclose(f);

    // Warmup
    for (int i = 0; i < 3; ++i) {
        if (ane_fft_bucket_synthesize_packed(b, items.data(), nItems, &err) != 0) {
            fprintf(stderr, "synth err: %s\n", err ? err : "?");
            return 1;
        }
    }
    // Check SNR per item
    double totalSec = 0.0;
    for (int u = 0; u < nItems; ++u) {
        double num = 0.0, den = 0.0, mx = 0.0;
        for (size_t i = 0; i < hi[u].ref.size(); ++i) {
            double d = double(hi[u].out[i]) - double(hi[u].ref[i]);
            num += d * d;
            den += double(hi[u].ref[i]) * double(hi[u].ref[i]);
            mx = std::max(mx, std::abs(d));
        }
        double snr = 10.0 * std::log10(den / std::max(num, 1e-18));
        double sec = double(hi[u].ref.size()) / 24000.0;
        totalSec += sec;
        printf("  item %d (%.2fs, T0=%d): audio_SNR = %.2f dB, max_err = %.5f\n", u, sec, hi[u].vx, snr, mx);
    }

    // Benchmark 15 runs
    std::vector<double> ts;
    for (int i = 0; i < 15; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        if (ane_fft_bucket_synthesize_packed(b, items.data(), nItems, &err) != 0) {
            fprintf(stderr, "bench synth err iter %d: %s\n", i, err ? err : "?");
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    printf("BENCH (%.2fs audio, %d packed items): min=%.2f ms  med=%.2f ms  p90=%.2f ms  (%.1fx RT!)\n",
           totalSec, nItems, ts[0], ts[7], ts[13], (totalSec * 1000.0) / ts[7]);
    ane_fft_bucket_free(b);
    return 0;
}
#endif
