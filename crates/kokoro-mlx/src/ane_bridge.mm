// Native Objective-C++ bridge for the folded Neural Engine + Metal hybrid iSTFTNet generator.
//
// Design and Metal kernels adapted from mattmireles/kokoro-coreml (Apache License 2.0; see
// THIRD_PARTY.md). Convolutions execute on the Apple Neural Engine via multi-function Core ML
// packages (`hybrid_generator_r{rows}.mlmodelc`), while masked AdaIN statistics, AdaIN+Snake
// activations, polyphase unshuffle, and residual branch joins run on Metal over shared
// IOSurface-backed fp16 tensors (zero copies between ANE and GPU).
//
// Round 6/7 optimizations over the reference Swift loader:
// - Sequential multi-function Core ML load (~0.75 s per bucket vs ~2.7 s with concurrentPerform).
// - All 53 Core ML calls pre-bound at bucket load (pre-allocated MLDictionaryFeatureProvider and
//   MLPredictionOptions per step: zero ObjC/NSDictionary/std::string allocations per utterance).
// - Single combined 256-byte-aligned AdaIN parameter MTLBuffer (`gbAll`) instead of 48 separate pages.
// - Per-branch MTLCommandQueues with `commandBufferWithUnretainedReferences`, specialized
//   `unshuffle10`/`unshuffle6` kernels, and a fused 1-pass `join3` MRF kernel (3x less MRF join
//   DRAM traffic and 4 fewer CPU<->GPU sync round-trips per utterance).
// - Direct tiled NEON f32->fp16 input folding & closed-form fp16 mask generation (eliminates ~33 MB
//   per-call scratch) and 256-frame L1/L2-tiled `cblas_sgemm` iSTFT writing directly to `out_audio`
//   (eliminates ~62 MB per-call transient vector allocations).

#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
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

static const char* kHybridKernelSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void stats(device const half4 *x [[buffer(0)]], device const half *sm [[buffer(1)]],
                  device float2 *partial [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
                  uint2 gid [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                  uint2 tc2 [[threads_per_threadgroup]]) {
    uint N = dims.x, C = dims.y, W = dims.z, W4 = W / 4;
    uint c = gid.x, n = gid.y, tid = tid2.x, tcount = tc2.x;
    uint d = dims.w, Q = W / d;
    device const half4 *row = x + (n * C + c) * W4;
    device const half *m = sm + n * W;
    float k = row[0].x;
    float s = 0, q = 0;
    for (uint i4 = tid; i4 < W4; i4 += tcount) {
        float4 v = float4(row[i4]) - k, mk;
        if (d == 1) {
            mk = float4(((device const half4 *)m)[i4]);
        } else {
            uint i = i4 * 4, w = (i % Q) * d + i / Q;
            mk = float4(m[w], m[w + d], m[w + 2 * d], m[w + 3 * d]);
        }
        s += dot(v, mk); q += dot(v * v, mk);
    }
    float2 acc = simd_sum(float2(s, q));
    threadgroup float2 sh[32];
    if (simd_is_first()) sh[tid / 32] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 t = 0;
        for (uint i = 0; i < (tcount + 31) / 32; i++) t += sh[i];
        partial[(c * N + n) * 2] = t;
        partial[(c * N + n) * 2 + 1] = float2(k, 0);
    }
}

kernel void stats_add(device half4 *x [[buffer(0)]], device const half *sm [[buffer(1)]],
                      device float2 *partial [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
                      device const half4 *r [[buffer(4)]],
                      uint2 gid [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                      uint2 tc2 [[threads_per_threadgroup]]) {
    uint N = dims.x, C = dims.y, W = dims.z, W4 = W / 4;
    uint c = gid.x, n = gid.y, tid = tid2.x, tcount = tc2.x;
    uint base = (n * C + c) * W4;
    device const half4 *m = (device const half4 *)(sm + n * W);
    threadgroup float shift;
    if (tid == 0) shift = float(half(float(x[base].x) + float(r[base].x)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k = shift;
    float s = 0, q = 0;
    for (uint i4 = tid; i4 < W4; i4 += tcount) {
        half4 sum = half4(float4(x[base + i4]) + float4(r[base + i4]));
        x[base + i4] = sum;
        float4 v = float4(sum) - k, mk = float4(m[i4]);
        s += dot(v, mk); q += dot(v * v, mk);
    }
    float2 acc = simd_sum(float2(s, q));
    threadgroup float2 sh[32];
    if (simd_is_first()) sh[tid / 32] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 t = 0;
        for (uint i = 0; i < (tcount + 31) / 32; i++) t += sh[i];
        partial[(c * N + n) * 2] = t;
        partial[(c * N + n) * 2 + 1] = float2(k, 0);
    }
}

struct PackMeta {
    uint n_utts;
    uint pad0;
    float eps;
    float pad1;
    uint utt_start[16];
    uint utt_end[16];
    float utt_count[16];
    float row_count[16];
};

kernel void finalize(device const float2 *partial [[buffer(0)]], device const float2 *gb [[buffer(1)]],
                     device float2 *ss [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
                     constant PackMeta &meta [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    uint N = dims.x, C = dims.y;
    uint c = gid.x, u = gid.y;
    if (c >= C || u >= meta.n_utts) return;
    uint r0 = meta.utt_start[u], r1 = meta.utt_end[u];
    float count = meta.utt_count[u];
    float eps = meta.eps;
    float total = 0, total_q = 0;
    float ref = partial[(c * N + r0) * 2 + 1].x;
    for (uint n = r0; n < r1; n++) {
        float2 sq = partial[(c * N + n) * 2];
        float kn = partial[(c * N + n) * 2 + 1].x;
        float cn = meta.row_count[n];
        float d = kn - ref;
        total += sq.x + d * cn;
        total_q += sq.y + 2 * d * sq.x + d * d * cn;
    }
    float mean_r = total / count;
    float var = max(total_q / count - mean_r * mean_r, 0.0f);
    float2 g = gb[u * C + c];
    float scale = g.x * rsqrt(var + eps);
    float2 out_ss = float2(scale, g.y - (mean_r + ref) * scale);
    for (uint n = r0; n < r1; n++) {
        ss[n * C + c] = out_ss;
    }
    if (u + 1u == meta.n_utts) {
        for (uint n = r1; n < N; n++) {
            ss[n * C + c] = float2(0.0f, 0.0f);
        }
    }
}

kernel void apply_phase(device const half4 *x [[buffer(0)]], device const half4 *zm [[buffer(1)]],
                        device const float2 *ss [[buffer(2)]], device half4 *out [[buffer(3)]],
                        constant uint4 &dims [[buffer(4)]], constant uint2 &pd [[buffer(5)]],
                        uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float tile[256 * 5];
    uint C = dims.y, W = dims.z, c = C - 1 - tg.y, n = dims.x - 1 - tg.z;
    uint D = max(pd.x, pd.y), Q4 = W / D / 4, q04 = tg.x * 64;
    uint row4 = (n * C + c) * (W / 4), mrow4 = n * (W / 4);
    uint cols4 = min(64u, Q4 - q04);
    uint nat4 = cols4 * D;
    uint natBase4 = q04 * D;
    float2 sc = ss[n * C + c];
    if (pd.y > 1) {
        for (uint k = t; k < nat4; k += 64) {
            float4 z = (float4(x[row4 + natBase4 + k]) * sc.x + sc.y) * float4(zm[mrow4 + natBase4 + k]);
            float4 sz = sin(z);
            float4 v = z + sz * sz;
            tile[4 * k] = v.x; tile[4 * k + 1] = v.y; tile[4 * k + 2] = v.z; tile[4 * k + 3] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < cols4) {
            for (uint p = 0; p < D; p++) {
                uint b = 4 * t * D + p;
                out[row4 + p * Q4 + q04 + t] = half4(tile[b], tile[b + D], tile[b + 2 * D], tile[b + 3 * D]);
            }
        }
    } else {
        if (t < cols4) {
            for (uint p = 0; p < D; p++) {
                float4 v = float4(x[row4 + p * Q4 + q04 + t]);
                uint b = 4 * t * D + p;
                tile[b] = v.x; tile[b + D] = v.y; tile[b + 2 * D] = v.z; tile[b + 3 * D] = v.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = t; k < nat4; k += 64) {
            float4 v = float4(tile[4 * k], tile[4 * k + 1], tile[4 * k + 2], tile[4 * k + 3]);
            float4 z = (v * sc.x + sc.y) * float4(zm[mrow4 + natBase4 + k]);
            float4 sz = sin(z);
            out[row4 + natBase4 + k] = half4(z + sz * sz);
        }
    }
}

kernel void apply(device const half4 *x [[buffer(0)]], device const half4 *zm [[buffer(1)]],
                  device const float2 *ss [[buffer(2)]], device half4 *out [[buffer(3)]],
                  constant uint4 &dims [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
    uint C = dims.y, W4 = dims.z / 4;
    if (gid.x >= W4) return;
    uint n = dims.x - 1 - gid.z, c = C - 1 - gid.y;
    uint idx = (n * C + c) * W4 + gid.x;
    float2 p = ss[n * C + c];
    float4 z = (float4(x[idx]) * p.x + p.y) * float4(zm[n * W4 + gid.x]);
    float4 sz = sin(z);
    out[idx] = half4(z + sz * sz);
}

// Specialized s=10 (no reflect, offset=0) and s=6 (reflect, offset=p.w), with optional fused
// deferred residual `xsRem` from `nr0`/`nr1` (eliminates trailing `metalJoin` GPU round-trips).
kernel void unshuffle10(device const half *poly [[buffer(0)]], device const half *xs [[buffer(1)]],
                        device const half *zm [[buffer(2)]], device half *out [[buffer(3)]],
                        constant uint4 &dims [[buffer(4)]], constant uint4 &p [[buffer(5)]],
                        device const half *xsRem [[buffer(6)]],
                        uint3 gid [[thread_position_in_grid]]) {
    uint C = dims.y, W = dims.z, w = gid.x, c = gid.y, n = gid.z;
    if (w >= W) return;
    uint Q = p.z;
    float v = 0.0f;
    if (w < Q * 10u) {
        uint q = w / 10u;
        uint r = w - q * 10u;
        v = float(poly[((n * C + c) * 10u + r) * Q + q]);
    }
    uint idx = (n * C + c) * W + w;
    float xv = float(xs[idx]) + (p.y ? float(xsRem[idx]) : 0.0f);
    out[idx] = half((v + xv) * float(zm[n * W + w]));
}

kernel void unshuffle6(device const half *poly [[buffer(0)]], device const half *xs [[buffer(1)]],
                       device const half *zm [[buffer(2)]], device half *out [[buffer(3)]],
                       constant uint4 &dims [[buffer(4)]], constant uint4 &p [[buffer(5)]],
                       device const half *xsRem [[buffer(6)]],
                       uint3 gid [[thread_position_in_grid]]) {
    uint C = dims.y, W = dims.z, w = gid.x, c = gid.y, n = gid.z;
    if (w >= W) return;
    uint Q = p.z, wg = w + p.w;
    uint j = (wg == 0u) ? 1u : (wg - 1u);
    float v = 0.0f;
    if (j < Q * 6u) {
        uint q = j / 6u;
        uint r = j - q * 6u;
        v = float(poly[((n * C + c) * 6u + r) * Q + q]);
    }
    uint idx = (n * C + c) * W + w;
    float xv = float(xs[idx]) + (p.y ? float(xsRem[idx]) : 0.0f);
    out[idx] = half((v + xv) * float(zm[n * W + w]));
}

kernel void join(device const half4 *a [[buffer(0)]], device const half4 *b [[buffer(1)]],
                 device const half4 *zm [[buffer(2)]], device half4 *out [[buffer(3)]],
                 constant uint4 &dims [[buffer(4)]], constant float2 &mode [[buffer(5)]],
                 uint3 gid [[thread_position_in_grid]]) {
    uint C = dims.y, W4 = dims.z / 4;
    if (gid.x >= W4) return;
    uint idx = (gid.z * C + gid.y) * W4 + gid.x;
    float4 m = float4(zm[gid.z * W4 + gid.x]);
    int md = (int)mode.x;
    if (md == 0) out[idx] = a[idx];
    else if (md == 1) out[idx] = half4(float4(out[idx]) + float4(a[idx]));
    else if (md == 2) out[idx] = half4((float4(out[idx]) + float4(a[idx])) * m * mode.y);
    else if (md == 3) out[idx] = half4((float4(a[idx]) + float4(b[idx])) * m);
    else if (md == 4) out[idx] = half4(float4(a[idx]) + float4(b[idx]));
    else if (md == 5) out[idx] = half4(float4(out[idx]) + float4(a[idx]) + float4(b[idx]));
    else out[idx] = half4((float4(out[idx]) + float4(a[idx]) + float4(b[idx])) * m * mode.y);
}

// Fused 1-pass MRF 3-branch average + deferred residual add + zero mask (`out` may alias `y0`).
kernel void join3(device const half4 *y0 [[buffer(0)]], device const half4 *r0 [[buffer(1)]],
                  device const half4 *y1 [[buffer(2)]], device const half4 *r1 [[buffer(3)]],
                  device const half4 *y2 [[buffer(4)]], device const half4 *r2 [[buffer(5)]],
                  device const half4 *zm [[buffer(6)]], device half4 *out [[buffer(7)]],
                  constant uint4 &dims [[buffer(8)]], constant uint &flags [[buffer(9)]],
                  uint3 gid [[thread_position_in_grid]]) {
    uint C = dims.y, W4 = dims.z / 4;
    if (gid.x >= W4) return;
    uint idx = (gid.z * C + gid.y) * W4 + gid.x;
    float4 s = float4(y0[idx]) + float4(y1[idx]) + float4(y2[idx]);
    if (flags & 1u) s += float4(r0[idx]);
    if (flags & 2u) s += float4(r1[idx]);
    if (flags & 4u) s += float4(r2[idx]);
    out[idx] = half4(s * float4(zm[gid.z * W4 + gid.x]) * (1.0f / 3.0f));
}
)METAL";

struct SharedMetal {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandQueue> queues[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> statsPipe = nil;
    id<MTLComputePipelineState> statsAddPipe = nil;
    id<MTLComputePipelineState> finalizePipe = nil;
    id<MTLComputePipelineState> applyPipe = nil;
    id<MTLComputePipelineState> applyPhasePipe = nil;
    id<MTLComputePipelineState> joinPipe = nil;
    id<MTLComputePipelineState> join3Pipe = nil;
    id<MTLComputePipelineState> unshuffle10Pipe = nil;
    id<MTLComputePipelineState> unshuffle6Pipe = nil;
    std::vector<float> istftBasis; // [20 * 22]
    std::string initError;
};

static SharedMetal& getSharedMetal() {
    static SharedMetal ctx;
    static std::once_flag once;
    std::call_once(once, []() {
        @autoreleasepool {
            ctx.device = MTLCreateSystemDefaultDevice();
            if (!ctx.device) { ctx.initError = "no Metal device"; return; }
            ctx.queue = [ctx.device newCommandQueue];
            if (!ctx.queue) { ctx.initError = "no Metal command queue"; return; }
            for (int qi = 0; qi < 4; ++qi) {
                ctx.queues[qi] = [ctx.device newCommandQueue];
                if (!ctx.queues[qi]) { ctx.initError = "no Metal branch command queue"; return; }
            }
            NSError* err = nil;
            id<MTLLibrary> lib = [ctx.device newLibraryWithSource:@(kHybridKernelSource) options:nil error:&err];
            if (!lib) {
                ctx.initError = std::string("Metal shader compile: ") + (err ? err.localizedDescription.UTF8String : "unknown");
                return;
            }
            auto mk = [&](NSString* name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                if (!fn) { ctx.initError = std::string("missing kernel ") + name.UTF8String; return nil; }
                NSError* pe = nil;
                id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithFunction:fn error:&pe];
                if (!pso) { ctx.initError = std::string("pipeline ") + name.UTF8String + ": " + (pe ? pe.localizedDescription.UTF8String : ""); }
                return pso;
            };
            ctx.statsPipe = mk(@"stats");
            ctx.statsAddPipe = mk(@"stats_add");
            ctx.finalizePipe = mk(@"finalize");
            ctx.applyPipe = mk(@"apply");
            ctx.applyPhasePipe = mk(@"apply_phase");
            ctx.joinPipe = mk(@"join");
            ctx.join3Pipe = mk(@"join3");
            ctx.unshuffle10Pipe = mk(@"unshuffle10");
            ctx.unshuffle6Pipe = mk(@"unshuffle6");

            // Precompute inverse STFT basis (n_fft=20, hop=5, bins=11, periodic Hann).
            const int nfft = 20, hop = 5, bins = 11;
            double win[nfft];
            for (int n = 0; n < nfft; ++n) win[n] = 0.5 - 0.5 * std::cos(2.0 * M_PI * n / nfft);
            double psum[hop] = {0};
            for (int off = 0; off < nfft; off += hop) {
                for (int i = 0; i < hop; ++i) psum[i] += win[off + i] * win[off + i];
            }
            double ola = 0.0;
            for (int i = 0; i < hop; ++i) ola += psum[i];
            ola /= double(hop);
            ctx.istftBasis.resize(nfft * 2 * bins);
            for (int n = 0; n < nfft; ++n) {
                for (int k = 0; k < bins; ++k) {
                    double scale = (k == 0 || k == bins - 1) ? (1.0 / nfft) : (2.0 / nfft);
                    double w = win[n] * scale / ola;
                    double angle = 2.0 * M_PI * double(k * n) / double(nfft);
                    ctx.istftBasis[n * 2 * bins + k] = float(std::cos(angle) * w);
                    ctx.istftBasis[n * 2 * bins + bins + k] = float(-std::sin(angle) * w);
                }
            }
        }
    });
    return ctx;
}

static char* dupErr(const std::string& s) {
    char* p = (char*)std::malloc(s.size() + 1);
    if (p) { std::memcpy(p, s.c_str(), s.size() + 1); }
    return p;
}

static bool aneCpuAdainEnabled() {
    static bool en = []() { const char* e = std::getenv("KOKORO_ANE_CPU_ADAIN"); return e && e[0] == '1'; }();
    return en;
}

static inline float32x4_t neon_snake_f32(float32x4_t z) {
    const float32x4_t inv_pi = vdupq_n_f32(0.31830988618379067f);
    const float32x4_t pi_hi  = vdupq_n_f32(3.1415925025939941f);
    const float32x4_t pi_lo  = vdupq_n_f32(1.5099579909783764e-7f);
    float32x4_t k = vrndnq_f32(vmulq_f32(z, inv_pi));
    float32x4_t t = vfmsq_f32(z, k, pi_hi);
    t = vfmsq_f32(t, k, pi_lo);
    float32x4_t t2 = vmulq_f32(t, t);
    float32x4_t p = vdupq_n_f32(2.7557314e-6f);
    p = vfmaq_f32(vdupq_n_f32(-1.9841269e-4f), p, t2);
    p = vfmaq_f32(vdupq_n_f32( 8.3333331e-3f), p, t2);
    p = vfmaq_f32(vdupq_n_f32(-1.6666667e-1f), p, t2);
    float32x4_t s = vfmaq_f32(t, vmulq_f32(t, t2), p);
    return vfmaq_f32(z, s, s);
}

static inline float scalar_snake_f32(float z) {
    float s = std::sinf(z);
    return z + s * s;
}

struct MaskSpan {
    int lo = 0;
    int hi = 0;
};

struct PackMetaHost {
    uint32_t n_utts = 0;
    uint32_t pad0 = 0;
    float eps = 1e-5f;
    float pad1 = 0.0f;
    uint32_t utt_start[16] = {0};
    uint32_t utt_end[16] = {0};
    float utt_count[16] = {0};
    float row_count[16] = {0};
};

extern "C" struct AnePackedItem {
    const float* xpre_nlc;
    int valid_xpre;
    const float* har_nlc;
    int har_frames;
    const float* style128;
    float* out_audio;
    int row_start;
    int row_count;
};

static inline void fillFp16Row(uint16_t* row, int w, int lo, int hi) {
    if (lo > 0) std::memset(row, 0, size_t(lo) * 2);
    int j = lo;
    uint16x8_t one = vdupq_n_u16(0x3C00u);
    for (; j + 8 <= hi; j += 8) vst1q_u16(row + j, one);
    for (; j < hi; ++j) row[j] = 0x3C00u;
    if (hi < w) std::memset(row + hi, 0, size_t(w - hi) * 2);
}

// Closed-form fp16 step-function mask fill for 1..r packed utterances sharing one ANE bucket.
static void fillMasksFp16Packed(uint16_t* smDst, uint16_t* zmDst, int r, int core, int halo,
                                int rate, int crop, int wDst, const AnePackedItem* items, int nItems,
                                bool plusOneValid, PackMetaHost& meta,
                                std::vector<MaskSpan>& smSpans, std::vector<MaskSpan>& zmSpans) {
    smSpans.assign(r, {0, 0});
    zmSpans.assign(r, {0, 0});
    meta = PackMetaHost{};
    meta.n_utts = uint32_t(nItems);
    const int span = core * rate;
    int rowToUtt[16];
    for (int rn = 0; rn < 16; ++rn) rowToUtt[rn] = -1;
    for (int u = 0; u < nItems; ++u) {
        meta.utt_start[u] = uint32_t(items[u].row_start);
        meta.utt_end[u] = uint32_t(items[u].row_start + items[u].row_count);
        for (int rn = items[u].row_start; rn < items[u].row_start + items[u].row_count; ++rn) {
            rowToUtt[rn] = u;
        }
    }
    for (int rn = 0; rn < r; ++rn) {
        int u = rowToUtt[rn];
        if (u < 0) {
            std::memset(smDst + size_t(rn) * wDst, 0, size_t(wDst) * 2);
            std::memset(zmDst + size_t(rn) * wDst, 0, size_t(wDst) * 2);
            meta.row_count[rn] = 0.0f;
            continue;
        }
        const AnePackedItem& it = items[u];
        const int localRn = rn - it.row_start;
        const int localRows = it.row_count;
        const int valid = it.valid_xpre * rate + (plusOneValid ? 1 : 0);
        const int baseGi = (localRn * core - halo) * rate + crop;
        const int zlo = std::clamp(-baseGi, 0, wDst);
        const int zhi = std::clamp(valid - baseGi, 0, wDst);
        const int giLo = localRn * span;
        const int giHi = (localRn == localRows - 1) ? valid : std::min((localRn + 1) * span, valid);
        const int slo = std::clamp(giLo - baseGi, 0, wDst);
        const int shi = std::clamp(std::max(giLo, giHi) - baseGi, 0, wDst);
        fillFp16Row(smDst + size_t(rn) * wDst, wDst, slo, shi);
        fillFp16Row(zmDst + size_t(rn) * wDst, wDst, zlo, zhi);
        smSpans[rn] = {slo, shi};
        zmSpans[rn] = {zlo, zhi};
        float rc = float(shi - slo);
        meta.row_count[rn] = rc;
        meta.utt_count[u] += rc;
    }
}

struct SharedTensor {
    id<MTLBuffer> buffer = nil;
    MLMultiArray* array = nil;
    CVPixelBufferRef pixelBuffer = nullptr;
    int rows = 0;
    int channels = 0;
    int width = 0;

    SharedTensor() = default;
    ~SharedTensor() {
        if (pixelBuffer) { CVPixelBufferRelease(pixelBuffer); pixelBuffer = nullptr; }
    }
    SharedTensor(const SharedTensor&) = delete;
    SharedTensor& operator=(const SharedTensor&) = delete;

    bool init(id<MTLDevice> dev, int r, int c, int w, std::string& errOut) {
        rows = r; channels = c; width = w;
        NSArray<NSNumber*>* shape = @[@(r), @(c), @(1), @(w)];
        if ((w * 2) % 64 != 0) {
            buffer = [dev newBufferWithLength:size_t(r) * c * w * 2 options:MTLResourceStorageModeShared];
            if (!buffer) { errOut = "MTLBuffer alloc failed"; return false; }
            NSError* err = nil;
            array = [[MLMultiArray alloc] initWithDataPointer:buffer.contents
                                                        shape:shape
                                                     dataType:MLMultiArrayDataTypeFloat16
                                                      strides:@[@(c * w), @(w), @(w), @(1)]
                                                  deallocator:nil
                                                        error:&err];
            if (!array) { errOut = err ? err.localizedDescription.UTF8String : "MLMultiArray init failed"; return false; }
            return true;
        }
        NSDictionary* attrs = @{
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
        };
        CVReturn cvr = CVPixelBufferCreate(kCFAllocatorDefault, w, r * c, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)attrs, &pixelBuffer);
        if (cvr != kCVReturnSuccess || !pixelBuffer) {
            errOut = "CVPixelBufferCreate failed";
            return false;
        }
        IOSurfaceRef surf = CVPixelBufferGetIOSurface(pixelBuffer);
        void* base = IOSurfaceGetBaseAddress(surf);
        size_t bpr = IOSurfaceGetBytesPerRow(surf);
        size_t totalBytes = bpr * size_t(r) * c;
        if (bpr != size_t(w) * 2) {
            errOut = "unexpected IOSurface row stride";
            return false;
        }
        buffer = [dev newBufferWithBytesNoCopy:base length:totalBytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!buffer) { errOut = "newBufferWithBytesNoCopy failed"; return false; }
        array = [[MLMultiArray alloc] initWithPixelBuffer:pixelBuffer shape:shape];
        if (!array) { errOut = "MLMultiArray initWithPixelBuffer failed"; return false; }
        return true;
    }
};

struct AdaINEntry {
    std::string name;
    int channels;
    float eps;
    int weight;
    int bias;
    int alpha;
    size_t gbOffset = 0; // byte offset into combined `gbAll` MTLBuffer (256-byte aligned)
};

struct Chain {
    SharedTensor* t1 = nullptr;
    SharedTensor* ping[2] = {nullptr, nullptr};
    id<MTLBuffer> partial = nil;
    id<MTLBuffer> ss = nil;
    id<MTLCommandQueue> queue = nil;
};

struct FoldedDirectAneClasses {
    bool ready = false;
    Class clsDesc = nil;
    Class clsInMem = nil;
    Class clsReq = nil;
    Class clsSurf = nil;
};

static const FoldedDirectAneClasses& getFoldedDirectAne() {
    static FoldedDirectAneClasses dc;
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

// Pre-bound Core ML or Direct _ANEInMemoryModel step: zero ObjC allocations per call.
struct StepBinding {
    std::string name;
    MLModel* model = nil;
    MLDictionaryFeatureProvider* prov = nil;
    MLPredictionOptions* opts = nil;
    id directModel = nil;
    id directReq = nil;
    bool useDirect = false;

    bool init1(const std::string& fn, MLModel* m, const char* inName, SharedTensor* inT, SharedTensor* outT, std::string& errOut) {
        name = fn;
        model = m;
        useDirect = false;
        opts = [MLPredictionOptions new];
        opts.outputBackings = @{@"y": outT->array};
        NSError* err = nil;
        NSDictionary* dict = @{@(inName): [MLFeatureValue featureValueWithMultiArray:inT->array]};
        prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&err];
        if (!prov) { errOut = fn + ": provider init: " + (err ? err.localizedDescription.UTF8String : ""); return false; }
        return true;
    }

    bool initDirect1(const std::string& fn, id dm, SharedTensor* inT, SharedTensor* outT, std::string& errOut) {
        if (!inT->pixelBuffer || !outT->pixelBuffer) {
            errOut = fn + ": direct ANE requires IOSurface-backed tensors";
            return false;
        }
        const auto& dc = getFoldedDirectAne();
        name = fn;
        directModel = dm;
        useDirect = true;
        IOSurfaceRef sIn = CVPixelBufferGetIOSurface(inT->pixelBuffer);
        IOSurfaceRef sOut = CVPixelBufferGetIOSurface(outT->pixelBuffer);
        id inObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(dc.clsSurf, sel_registerName("objectWithIOSurface:"), sIn);
        id outObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(dc.clsSurf, sel_registerName("objectWithIOSurface:"), sOut);
        directReq = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            dc.clsReq, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
            @[inObj], @[@0], @[outObj], @[@0], nil, nil, @0);
        if (!directReq) { errOut = fn + ": DirectANE req failed"; return false; }
        NSError* err = nil;
        BOOL okMap = ((BOOL(*)(id, SEL, id, BOOL, NSError**))objc_msgSend)(
            directModel, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), directReq, YES, &err);
        if (!okMap) {
            errOut = fn + ": DirectANE map: " + (err ? err.localizedDescription.UTF8String : "failed");
            return false;
        }
        return true;
    }

    bool init2(const std::string& fn, MLModel* m, const char* in1, SharedTensor* t1, const char* in2, SharedTensor* t2, SharedTensor* outT, std::string& errOut) {
        name = fn;
        model = m;
        useDirect = false;
        opts = [MLPredictionOptions new];
        opts.outputBackings = @{@"y": outT->array};
        NSError* err = nil;
        NSDictionary* dict = @{
            @(in1): [MLFeatureValue featureValueWithMultiArray:t1->array],
            @(in2): [MLFeatureValue featureValueWithMultiArray:t2->array],
        };
        prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&err];
        if (!prov) { errOut = fn + ": provider2 init: " + (err ? err.localizedDescription.UTF8String : ""); return false; }
        return true;
    }

    inline bool run(std::string& errOut) const {
        if (useDirect) {
            NSError* err = nil;
            BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError**))objc_msgSend)(
                directModel, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, directReq, &err);
            if (!ok) { errOut = name + ": DirectANE: " + (err ? err.localizedDescription.UTF8String : "failed"); return false; }
            return true;
        }
        @autoreleasepool {
            NSError* err = nil;
            id<MLFeatureProvider> res = [model predictionFromFeatures:prov options:opts error:&err];
            if (!res) { errOut = name + ": " + (err ? err.localizedDescription.UTF8String : "predict err"); return false; }
        }
        return true;
    }
};

// Pre-resolved 3-step residual block execution plan (zero string/hash lookups per call).
struct ResBlockPlan {
    Chain* ch = nullptr;
    SharedTensor* start = nullptr;
    size_t gbOff1[3] = {0, 0, 0};
    size_t gbOff2[3] = {0, 0, 0};
    float eps1[3] = {1e-5f, 1e-5f, 1e-5f};
    float eps2[3] = {1e-5f, 1e-5f, 1e-5f};
    int phaseD[3] = {1, 1, 1};
    StepBinding c1[3];
    StepBinding c2[3];
};

struct AneBucket {
    int rows = 0;
    int core = 224;
    int halo = 8;
    int w0 = 240;
    int w1 = 2400;
    int w2 = 14880;
    int extra2 = 480;
    int q6 = 2496;
    int harPad = 3;
    int crop2 = 240;
    bool residGpu = true;
    int w2s() const { return w2 - 2 * crop2; }

    std::vector<AdaINEntry> adain;
    std::unordered_map<std::string, size_t> adaIndex;
    std::unordered_map<std::string, int> phase;
    std::vector<float> table;
    std::unordered_map<std::string, MLModel*> models;
    std::unordered_map<std::string, id> directModels;
    bool useDirect = false;
    std::unordered_map<std::string, std::unique_ptr<SharedTensor>> pool;
    std::unordered_map<std::string, Chain> chains;

    // Single combined 256-byte-aligned AdaIN style buffer (48 layers packed into ~48 KB).
    id<MTLBuffer> gbAll = nil;

    // Pre-allocated fixed tensor & chain pointers (resolved once in ane_bucket_load).
    SharedTensor *xIn = nullptr, *harIn = nullptr, *har6In = nullptr;
    SharedTensor *m1s = nullptr, *m1z = nullptr, *m2s = nullptr, *m2z = nullptr;
    SharedTensor *x1 = nullptr, *poly0 = nullptr, *x2 = nullptr, *poly1 = nullptr, *logits = nullptr;
    Chain *n1Ch = nullptr, *s1Ch[3] = {nullptr, nullptr, nullptr}, *s2Ch[3] = {nullptr, nullptr, nullptr};

    // Pre-bound Core ML execution plan for all 53 functions.
    StepBinding stepUps0, stepNc0, stepNc1, stepUps1, stepPost;
    ResBlockPlan planNr0, planNr1, planRb[6];

    // Closed-form mask spans (reused across calls, tiny: r <= 16 entries).
    std::vector<MaskSpan> sm1Spans, zm1Spans, sm2Spans, zm2Spans;
    std::mutex callMutex; // one synthesis per bucket at a time (pooled buffers)

    ~AneBucket() {
        auto unmapStep = [](StepBinding& sb) {
            if (sb.useDirect && sb.directModel && sb.directReq) {
                ((void(*)(id, SEL, id))objc_msgSend)(sb.directModel, sel_registerName("unmapIOSurfacesWithRequest:"), sb.directReq);
            }
        };
        auto unmapRb = [&](ResBlockPlan& rp) {
            for (int k = 0; k < 3; ++k) { unmapStep(rp.c1[k]); unmapStep(rp.c2[k]); }
        };
        if (useDirect) {
            unmapStep(stepUps0); unmapStep(stepNc0); unmapStep(stepNc1); unmapStep(stepUps1); unmapStep(stepPost);
            unmapRb(planNr0); unmapRb(planNr1);
            for (int i = 0; i < 6; ++i) unmapRb(planRb[i]);
        }
        for (auto& kv : directModels) {
            if (kv.second) {
                NSError* err = nil;
                ((BOOL(*)(id, SEL, unsigned int, NSError**))objc_msgSend)(kv.second, sel_registerName("unloadWithQoS:error:"), 21u, &err);
            }
        }
    }

    SharedTensor* pooled(const std::string& key, int c, int w, std::string& errOut) {
        auto it = pool.find(key);
        if (it != pool.end()) return it->second.get();
        auto t = std::make_unique<SharedTensor>();
        if (!t->init(getSharedMetal().device, rows, c, w, errOut)) return nullptr;
        SharedTensor* p = t.get();
        pool.emplace(key, std::move(t));
        return p;
    }

    Chain* getChain(const std::string& name, int c, int w, std::string& errOut) {
        auto it = chains.find(name);
        if (it != chains.end()) return &it->second;
        Chain ch;
        ch.t1 = pooled(name + ".t1", c, w, errOut); if (!ch.t1) return nullptr;
        ch.ping[0] = pooled(name + ".p0", c, w, errOut); if (!ch.ping[0]) return nullptr;
        ch.ping[1] = pooled(name + ".p1", c, w, errOut); if (!ch.ping[1]) return nullptr;
        auto& sm = getSharedMetal();
        ch.partial = [sm.device newBufferWithLength:size_t(256) * rows * 16 options:MTLResourceStorageModeShared];
        ch.ss = [sm.device newBufferWithLength:size_t(rows) * 256 * 8 options:MTLResourceStorageModeShared];
        int qi = (name == "n1") ? 0 : (name.back() == '0' ? 1 : (name.back() == '1' ? 2 : 3));
        ch.queue = sm.queues[qi];
        auto res = chains.emplace(name, ch);
        return &res.first->second;
    }

    bool bindResBlock(ResBlockPlan& plan, const std::string& prefix, SharedTensor* start, Chain* ch, std::string& errOut) {
        plan.ch = ch;
        plan.start = start;
        SharedTensor* x = start;
        for (int k = 0; k < 3; ++k) {
            std::string n1 = prefix + "_n1_" + std::to_string(k);
            std::string n2 = prefix + "_n2_" + std::to_string(k);
            std::string c1 = prefix + "_c1_" + std::to_string(k);
            std::string c2 = prefix + "_c2_" + std::to_string(k);
            auto a1 = adaIndex.find(n1), a2 = adaIndex.find(n2);
            if (a1 == adaIndex.end() || a2 == adaIndex.end()) { errOut = "missing AdaIN " + n1 + "/" + n2; return false; }
            plan.gbOff1[k] = adain[a1->second].gbOffset;
            plan.gbOff2[k] = adain[a2->second].gbOffset;
            plan.eps1[k] = adain[a1->second].eps;
            plan.eps2[k] = adain[a2->second].eps;
            auto pit = phase.find(c1);
            plan.phaseD[k] = (pit != phase.end()) ? pit->second : 1;

            SharedTensor* next = ch->ping[k % 2];
            if (useDirect && residGpu) {
                auto dm1 = directModels.find(c1), dm2 = directModels.find(c2);
                if (dm1 == directModels.end() || dm2 == directModels.end()) { errOut = "missing direct " + c1 + "/" + c2; return false; }
                if (!plan.c1[k].initDirect1(c1, dm1->second, ch->t1, next, errOut)) return false;
                if (!plan.c2[k].initDirect1(c2, dm2->second, ch->t1, next, errOut)) return false;
            } else {
                auto m1 = models.find(c1), m2 = models.find(c2);
                if (m1 == models.end() || m2 == models.end()) { errOut = "missing model " + c1 + "/" + c2; return false; }
                if (!plan.c1[k].init1(c1, m1->second, "t", ch->t1, next, errOut)) return false;
                if (residGpu) {
                    if (!plan.c2[k].init1(c2, m2->second, "t", ch->t1, next, errOut)) return false;
                } else {
                    if (!plan.c2[k].init2(c2, m2->second, "t", ch->t1, "r", x, next, errOut)) return false;
                }
            }
            x = next;
        }
        return true;
    }

    bool cpuAdaSnake(SharedTensor* xT, SharedTensor* outT, const std::vector<MaskSpan>& smSpans,
                     const std::vector<MaskSpan>& zmSpans, size_t gbOffset, const PackMetaHost& meta, float eps,
                     int dIn, int dOut, SharedTensor* residual) {
        const int N = xT->rows, C = xT->channels, W = xT->width;
        __fp16* xBase = (__fp16*)xT->buffer.contents;
        __fp16* outBase = (__fp16*)outT->buffer.contents;
        const __fp16* rBase = residual ? (const __fp16*)residual->buffer.contents : nullptr;
        const float* gb = (const float*)((const uint8_t*)gbAll.contents + gbOffset);
        const MaskSpan* smP = smSpans.data();
        const MaskSpan* zmP = zmSpans.data();
        const PackMetaHost metaCopy = meta;

        static const int envTasks = []() {
            const char* e = std::getenv("KOKORO_ANE_CPU_TASKS");
            if (!e) return 4;
            int v = std::atoi(e);
            return (v >= 1 && v <= 8) ? v : 4;
        }();
        const int nTasks = (C >= 64) ? envTasks : 1;
        const int perC = (C + nTasks - 1) / nTasks;
        dispatch_queue_t qGlob = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(nTasks, qGlob, ^(size_t taskIdx) {
            int c0 = int(taskIdx) * perC;
            int c1 = std::min(C, c0 + perC);
            for (int c = c0; c < c1; ++c) {
                int maxUsedRow = 0;
                for (uint32_t u = 0; u < metaCopy.n_utts; ++u) {
                    const int r0 = int(metaCopy.utt_start[u]);
                    const int r1 = int(metaCopy.utt_end[u]);
                    if (r1 > maxUsedRow) maxUsedRow = r1;
                    const float count = metaCopy.utt_count[u];
                    double sum = 0.0, sum2 = 0.0;
                    if (dIn == 1) {
                        if (rBase) {
                            for (int n = r0; n < r1; ++n) {
                                __fp16* row = xBase + (size_t(n) * C + c) * W;
                                const __fp16* rrow = rBase + (size_t(n) * C + c) * W;
                                const int slo = smP[n].lo, shi = smP[n].hi;
                                int i = 0;
                                for (; i + 8 <= slo; i += 8) {
                                    float16x8_t xv = vld1q_f16(row + i), rv = vld1q_f16(rrow + i);
                                    float32x4_t s0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(xv)), vcvt_f32_f16(vget_low_f16(rv)));
                                    float32x4_t s1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(xv)), vcvt_f32_f16(vget_high_f16(rv)));
                                    vst1q_f16(row + i, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                                }
                                for (; i < slo; ++i) row[i] = (__fp16)((float)row[i] + (float)rrow[i]);
                                if (slo < shi) {
                                    float k = (float)(__fp16)((float)row[slo] + (float)rrow[slo]);
                                    float32x4_t vk = vdupq_n_f32(k);
                                    float32x4_t vs0 = vdupq_n_f32(0.0f), vq0 = vdupq_n_f32(0.0f);
                                    float32x4_t vs1 = vdupq_n_f32(0.0f), vq1 = vdupq_n_f32(0.0f);
                                    int j = slo;
                                    for (; j + 8 <= shi; j += 8) {
                                        float16x8_t xv = vld1q_f16(row + j), rv = vld1q_f16(rrow + j);
                                        float32x4_t s0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(xv)), vcvt_f32_f16(vget_low_f16(rv)));
                                        float32x4_t s1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(xv)), vcvt_f32_f16(vget_high_f16(rv)));
                                        float16x8_t hsum = vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1));
                                        vst1q_f16(row + j, hsum);
                                        // Accumulate stats from the stored fp16-rounded values so
                                        // vector and scalar tails match the exact normalized tensor.
                                        float32x4_t v0 = vsubq_f32(vcvt_f32_f16(vget_low_f16(hsum)), vk);
                                        float32x4_t v1 = vsubq_f32(vcvt_f32_f16(vget_high_f16(hsum)), vk);
                                        vs0 = vaddq_f32(vs0, v0); vq0 = vfmaq_f32(vq0, v0, v0);
                                        vs1 = vaddq_f32(vs1, v1); vq1 = vfmaq_f32(vq1, v1, v1);
                                    }
                                    double rs = (double)vaddvq_f32(vaddq_f32(vs0, vs1));
                                    double rq = (double)vaddvq_f32(vaddq_f32(vq0, vq1));
                                    for (; j < shi; ++j) {
                                        __fp16 hs = (__fp16)((float)row[j] + (float)rrow[j]);
                                        row[j] = hs;
                                        double v = (double)(float)hs - (double)k;
                                        rs += v; rq += v * v;
                                    }
                                    double cn = double(shi - slo);
                                    sum += rs + (double)k * cn;
                                    sum2 += rq + 2.0 * (double)k * rs + (double)k * (double)k * cn;
                                }
                                i = std::max(slo, shi);
                                for (; i + 8 <= W; i += 8) {
                                    float16x8_t xv = vld1q_f16(row + i), rv = vld1q_f16(rrow + i);
                                    float32x4_t s0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(xv)), vcvt_f32_f16(vget_low_f16(rv)));
                                    float32x4_t s1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(xv)), vcvt_f32_f16(vget_high_f16(rv)));
                                    vst1q_f16(row + i, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                                }
                                for (; i < W; ++i) row[i] = (__fp16)((float)row[i] + (float)rrow[i]);
                            }
                        } else {
                            for (int n = r0; n < r1; ++n) {
                                const int slo = smP[n].lo, shi = smP[n].hi;
                                if (slo >= shi) continue;
                                const __fp16* row = xBase + (size_t(n) * C + c) * W;
                                float k = (float)row[slo];
                                float32x4_t vk = vdupq_n_f32(k);
                                float32x4_t vs0 = vdupq_n_f32(0.0f), vq0 = vdupq_n_f32(0.0f);
                                float32x4_t vs1 = vdupq_n_f32(0.0f), vq1 = vdupq_n_f32(0.0f);
                                int j = slo;
                                for (; j + 8 <= shi; j += 8) {
                                    float16x8_t hv = vld1q_f16(row + j);
                                    float32x4_t v0 = vsubq_f32(vcvt_f32_f16(vget_low_f16(hv)), vk);
                                    float32x4_t v1 = vsubq_f32(vcvt_f32_f16(vget_high_f16(hv)), vk);
                                    vs0 = vaddq_f32(vs0, v0); vq0 = vfmaq_f32(vq0, v0, v0);
                                    vs1 = vaddq_f32(vs1, v1); vq1 = vfmaq_f32(vq1, v1, v1);
                                }
                                double rs = (double)vaddvq_f32(vaddq_f32(vs0, vs1));
                                double rq = (double)vaddvq_f32(vaddq_f32(vq0, vq1));
                                for (; j < shi; ++j) {
                                    double v = (double)(float)row[j] - (double)k;
                                    rs += v; rq += v * v;
                                }
                                double cn = double(shi - slo);
                                sum += rs + (double)k * cn;
                                sum2 += rq + 2.0 * (double)k * rs + (double)k * (double)k * cn;
                            }
                        }
                    } else {
                        const int Q = W / dIn;
                        for (int n = r0; n < r1; ++n) {
                            const int slo = smP[n].lo, shi = smP[n].hi;
                            if (slo >= shi) continue;
                            const __fp16* row = xBase + (size_t(n) * C + c) * W;
                            double rs = 0.0, rq = 0.0;
                            for (int p = 0; p < dIn; ++p) {
                                const __fp16* prow = row + size_t(p) * Q;
                                int qlo = (slo > p) ? (slo - p + dIn - 1) / dIn : 0;
                                int qhi = (shi > p) ? (shi - p + dIn - 1) / dIn : 0;
                                if (qhi > Q) qhi = Q;
                                if (qlo >= qhi) continue;
                                float k = (float)prow[qlo];
                                float32x4_t vk = vdupq_n_f32(k);
                                float32x4_t vs0 = vdupq_n_f32(0.0f), vq0 = vdupq_n_f32(0.0f);
                                int q = qlo;
                                for (; q + 4 <= qhi; q += 4) {
                                    float32x4_t v = vsubq_f32(vcvt_f32_f16(vld1_f16(prow + q)), vk);
                                    vs0 = vaddq_f32(vs0, v); vq0 = vfmaq_f32(vq0, v, v);
                                }
                                double ps = (double)vaddvq_f32(vs0), pq = (double)vaddvq_f32(vq0);
                                for (; q < qhi; ++q) {
                                    double v = (double)(float)prow[q] - (double)k;
                                    ps += v; pq += v * v;
                                }
                                double cn = double(qhi - qlo);
                                rs += ps + (double)k * cn;
                                rq += pq + 2.0 * (double)k * ps + (double)k * (double)k * cn;
                            }
                            sum += rs;
                            sum2 += rq;
                        }
                    }

                    double mean = sum / double(count);
                    double var = std::max(sum2 / double(count) - mean * mean, 0.0);
                    float gx = gb[(size_t(u) * C + c) * 2], gy = gb[(size_t(u) * C + c) * 2 + 1];
                    float scale = gx / std::sqrt(float(var) + eps);
                    float bias = gy - float(mean) * scale;
                    float32x4_t vscale = vdupq_n_f32(scale);
                    float32x4_t vbias = vdupq_n_f32(bias);

                    if (dIn == 1 && dOut == 1) {
                        for (int n = r0; n < r1; ++n) {
                            const __fp16* xrow = xBase + (size_t(n) * C + c) * W;
                            __fp16* orow = outBase + (size_t(n) * C + c) * W;
                            const int zlo = zmP[n].lo, zhi = zmP[n].hi;
                            if (zlo > 0) std::memset(orow, 0, size_t(zlo) * 2);
                            int j = zlo;
                            for (; j + 8 <= zhi; j += 8) {
                                float16x8_t hv = vld1q_f16(xrow + j);
                                float32x4_t z0 = vfmaq_f32(vbias, vcvt_f32_f16(vget_low_f16(hv)), vscale);
                                float32x4_t z1 = vfmaq_f32(vbias, vcvt_f32_f16(vget_high_f16(hv)), vscale);
                                vst1q_f16(orow + j, vcombine_f16(vcvt_f16_f32(neon_snake_f32(z0)), vcvt_f16_f32(neon_snake_f32(z1))));
                            }
                            for (; j < zhi; ++j) orow[j] = (__fp16)scalar_snake_f32((float)xrow[j] * scale + bias);
                            if (zhi < W) std::memset(orow + zhi, 0, size_t(W - zhi) * 2);
                        }
                    } else if (dOut == 3) {
                        const int Q = W / 3;
                        for (int n = r0; n < r1; ++n) {
                            const __fp16* xrow = xBase + (size_t(n) * C + c) * W;
                            __fp16* orow = outBase + (size_t(n) * C + c) * W;
                            const int zlo = zmP[n].lo, zhi = zmP[n].hi;
                            if (zlo >= zhi) { std::memset(orow, 0, size_t(W) * 2); continue; }
                            int qBaseLo = (zlo + 2) / 3;
                            int qBaseHi = zhi / 3;
                            for (int p = 0; p < 3; ++p) {
                                __fp16* op = orow + size_t(p) * Q;
                                int qlo = (zlo > p) ? (zlo - p + 2) / 3 : 0;
                                int qhi = (zhi > p) ? (zhi - p + 2) / 3 : 0;
                                if (qhi > Q) qhi = Q;
                                if (qlo > 0) std::memset(op, 0, size_t(qlo) * 2);
                                for (int q = qlo; q < std::min(qBaseLo, qhi); ++q) op[q] = (__fp16)scalar_snake_f32((float)xrow[q * 3 + p] * scale + bias);
                                for (int q = std::max(qBaseHi, qlo); q < qhi; ++q) op[q] = (__fp16)scalar_snake_f32((float)xrow[q * 3 + p] * scale + bias);
                                if (qhi < Q) std::memset(op + qhi, 0, size_t(Q - qhi) * 2);
                            }
                            __fp16* op0 = orow;
                            __fp16* op1 = orow + Q;
                            __fp16* op2 = orow + 2 * Q;
                            int q = qBaseLo;
                            for (; q + 8 <= qBaseHi; q += 8) {
                                float16x8x3_t d3 = vld3q_f16(xrow + q * 3);
                                auto do8 = [&](float16x8_t hv) -> float16x8_t {
                                    float32x4_t z0 = vfmaq_f32(vbias, vcvt_f32_f16(vget_low_f16(hv)), vscale);
                                    float32x4_t z1 = vfmaq_f32(vbias, vcvt_f32_f16(vget_high_f16(hv)), vscale);
                                    return vcombine_f16(vcvt_f16_f32(neon_snake_f32(z0)), vcvt_f16_f32(neon_snake_f32(z1)));
                                };
                                vst1q_f16(op0 + q, do8(d3.val[0]));
                                vst1q_f16(op1 + q, do8(d3.val[1]));
                                vst1q_f16(op2 + q, do8(d3.val[2]));
                            }
                            for (; q < qBaseHi; ++q) {
                                op0[q] = (__fp16)scalar_snake_f32((float)xrow[q * 3 + 0] * scale + bias);
                                op1[q] = (__fp16)scalar_snake_f32((float)xrow[q * 3 + 1] * scale + bias);
                                op2[q] = (__fp16)scalar_snake_f32((float)xrow[q * 3 + 2] * scale + bias);
                            }
                        }
                    } else if (dOut > 1) {
                        const int Q = W / dOut;
                        for (int n = r0; n < r1; ++n) {
                            const __fp16* xrow = xBase + (size_t(n) * C + c) * W;
                            __fp16* orow = outBase + (size_t(n) * C + c) * W;
                            const int zlo = zmP[n].lo, zhi = zmP[n].hi;
                            if (zlo >= zhi) { std::memset(orow, 0, size_t(W) * 2); continue; }
                            for (int p = 0; p < dOut; ++p) {
                                __fp16* op = orow + size_t(p) * Q;
                                int qlo = (zlo > p) ? (zlo - p + dOut - 1) / dOut : 0;
                                int qhi = (zhi > p) ? (zhi - p + dOut - 1) / dOut : 0;
                                if (qhi > Q) qhi = Q;
                                if (qlo > 0) std::memset(op, 0, size_t(qlo) * 2);
                                int q = qlo;
                                for (; q + 4 <= qhi; q += 4) {
                                    int w0 = q * dOut + p;
                                    float tmp[4] = {(float)xrow[w0], (float)xrow[w0 + dOut], (float)xrow[w0 + 2 * dOut], (float)xrow[w0 + 3 * dOut]};
                                    float32x4_t z = vfmaq_f32(vbias, vld1q_f32(tmp), vscale);
                                    vst1_f16(op + q, vcvt_f16_f32(neon_snake_f32(z)));
                                }
                                for (; q < qhi; ++q) op[q] = (__fp16)scalar_snake_f32((float)xrow[q * dOut + p] * scale + bias);
                                if (qhi < Q) std::memset(op + qhi, 0, size_t(Q - qhi) * 2);
                            }
                        }
                    } else if (dIn == 3) {
                        const int Q = W / 3;
                        for (int n = r0; n < r1; ++n) {
                            const __fp16* xrow = xBase + (size_t(n) * C + c) * W;
                            __fp16* orow = outBase + (size_t(n) * C + c) * W;
                            const int zlo = zmP[n].lo, zhi = zmP[n].hi;
                            if (zlo >= zhi) { std::memset(orow, 0, size_t(W) * 2); continue; }
                            if (zlo > 0) std::memset(orow, 0, size_t(zlo) * 2);
                            if (zhi < W) std::memset(orow + zhi, 0, size_t(W - zhi) * 2);
                            int qBaseLo = (zlo + 2) / 3;
                            int qBaseHi = zhi / 3;
                            const __fp16* xp0 = xrow;
                            const __fp16* xp1 = xrow + Q;
                            const __fp16* xp2 = xrow + 2 * Q;
                            for (int p = 0; p < 3; ++p) {
                                const __fp16* xp = xrow + size_t(p) * Q;
                                int qlo = (zlo > p) ? (zlo - p + 2) / 3 : 0;
                                int qhi = (zhi > p) ? (zhi - p + 2) / 3 : 0;
                                if (qhi > Q) qhi = Q;
                                for (int q = qlo; q < std::min(qBaseLo, qhi); ++q) orow[q * 3 + p] = (__fp16)scalar_snake_f32((float)xp[q] * scale + bias);
                                for (int q = std::max(qBaseHi, qlo); q < qhi; ++q) orow[q * 3 + p] = (__fp16)scalar_snake_f32((float)xp[q] * scale + bias);
                            }
                            int q = qBaseLo;
                            for (; q + 8 <= qBaseHi; q += 8) {
                                auto do8 = [&](const __fp16* xp) -> float16x8_t {
                                    float16x8_t hv = vld1q_f16(xp + q);
                                    float32x4_t z0 = vfmaq_f32(vbias, vcvt_f32_f16(vget_low_f16(hv)), vscale);
                                    float32x4_t z1 = vfmaq_f32(vbias, vcvt_f32_f16(vget_high_f16(hv)), vscale);
                                    return vcombine_f16(vcvt_f16_f32(neon_snake_f32(z0)), vcvt_f16_f32(neon_snake_f32(z1)));
                                };
                                float16x8x3_t s3 = {{do8(xp0), do8(xp1), do8(xp2)}};
                                vst3q_f16(orow + q * 3, s3);
                            }
                            for (; q < qBaseHi; ++q) {
                                orow[q * 3 + 0] = (__fp16)scalar_snake_f32((float)xp0[q] * scale + bias);
                                orow[q * 3 + 1] = (__fp16)scalar_snake_f32((float)xp1[q] * scale + bias);
                                orow[q * 3 + 2] = (__fp16)scalar_snake_f32((float)xp2[q] * scale + bias);
                            }
                        }
                    } else {
                        const int Q = W / dIn;
                        for (int n = r0; n < r1; ++n) {
                            const __fp16* xrow = xBase + (size_t(n) * C + c) * W;
                            __fp16* orow = outBase + (size_t(n) * C + c) * W;
                            const int zlo = zmP[n].lo, zhi = zmP[n].hi;
                            if (zlo >= zhi) { std::memset(orow, 0, size_t(W) * 2); continue; }
                            if (zlo > 0) std::memset(orow, 0, size_t(zlo) * 2);
                            if (zhi < W) std::memset(orow + zhi, 0, size_t(W - zhi) * 2);
                            for (int p = 0; p < dIn; ++p) {
                                const __fp16* xp = xrow + size_t(p) * Q;
                                int qlo = (zlo > p) ? (zlo - p + dIn - 1) / dIn : 0;
                                int qhi = (zhi > p) ? (zhi - p + dIn - 1) / dIn : 0;
                                if (qhi > Q) qhi = Q;
                                int q = qlo;
                                for (; q + 4 <= qhi; q += 4) {
                                    float32x4_t z = vfmaq_f32(vbias, vcvt_f32_f16(vld1_f16(xp + q)), vscale);
                                    __fp16 tmp[4];
                                    vst1_f16(tmp, vcvt_f16_f32(neon_snake_f32(z)));
                                    int w0 = q * dIn + p;
                                    orow[w0] = tmp[0]; orow[w0 + dIn] = tmp[1]; orow[w0 + 2 * dIn] = tmp[2]; orow[w0 + 3 * dIn] = tmp[3];
                                }
                                for (; q < qhi; ++q) orow[q * dIn + p] = (__fp16)scalar_snake_f32((float)xp[q] * scale + bias);
                            }
                        }
                    }
                }
                for (int n = maxUsedRow; n < N; ++n) {
                    std::memset(outBase + (size_t(n) * C + c) * W, 0, size_t(W) * 2);
                }
            }
        });
        return true;
    }

    bool cpuJoin(SharedTensor* aT, SharedTensor* bT, const std::vector<MaskSpan>& zmSpans,
                 SharedTensor* outT, int mode, float scale) {
        const int N = outT->rows, C = outT->channels, W = outT->width;
        const __fp16* aBase = (const __fp16*)aT->buffer.contents;
        const __fp16* bBase = bT ? (const __fp16*)bT->buffer.contents : aBase;
        __fp16* oBase = (__fp16*)outT->buffer.contents;
        const MaskSpan* zmP = zmSpans.data();
        const int totalPlanes = N * C;
        const int nTasks = std::min(4, totalPlanes);
        const int perP = (totalPlanes + nTasks - 1) / nTasks;
        dispatch_queue_t qGlob = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(nTasks, qGlob, ^(size_t tIdx) {
            int p0 = int(tIdx) * perP;
            int p1 = std::min(totalPlanes, p0 + perP);
            for (int pl = p0; pl < p1; ++pl) {
                int n = pl / C;
                const __fp16* a = aBase + size_t(pl) * W;
                __fp16* o = oBase + size_t(pl) * W;
                if (mode == 1) {
                    int j = 0;
                    for (; j + 8 <= W; j += 8) {
                        float16x8_t ov = vld1q_f16(o + j), av = vld1q_f16(a + j);
                        float32x4_t s0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(ov)), vcvt_f32_f16(vget_low_f16(av)));
                        float32x4_t s1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(ov)), vcvt_f32_f16(vget_high_f16(av)));
                        vst1q_f16(o + j, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                    }
                    for (; j < W; ++j) o[j] = (__fp16)((float)o[j] + (float)a[j]);
                } else {
                    const __fp16* b = bBase + size_t(pl) * W;
                    const int zlo = zmP[n].lo, zhi = zmP[n].hi;
                    for (int j = 0; j < W; ++j) {
                        float m = (j >= zlo && j < zhi) ? 1.0f : 0.0f;
                        if (mode == 2) o[j] = (__fp16)(((float)o[j] + (float)a[j]) * m * scale);
                        else if (mode == 5) o[j] = (__fp16)((float)o[j] + (float)a[j] + (float)b[j]);
                        else o[j] = (__fp16)(((float)o[j] + (float)a[j] + (float)b[j]) * m * scale);
                    }
                }
            }
        });
        return true;
    }

    bool cpuJoin3(SharedTensor* y0T, SharedTensor* r0T, SharedTensor* y1T, SharedTensor* r1T,
                  SharedTensor* y2T, SharedTensor* r2T, const std::vector<MaskSpan>& zmSpans, SharedTensor* outT) {
        const int N = outT->rows, C = outT->channels, W = outT->width;
        const __fp16* y0B = (const __fp16*)y0T->buffer.contents;
        const __fp16* r0B = r0T ? (const __fp16*)r0T->buffer.contents : nullptr;
        const __fp16* y1B = (const __fp16*)y1T->buffer.contents;
        const __fp16* r1B = r1T ? (const __fp16*)r1T->buffer.contents : nullptr;
        const __fp16* y2B = (const __fp16*)y2T->buffer.contents;
        const __fp16* r2B = r2T ? (const __fp16*)r2T->buffer.contents : nullptr;
        __fp16* oB = (__fp16*)outT->buffer.contents;
        const MaskSpan* zmP = zmSpans.data();
        const int totalPlanes = N * C;
        const int nTasks = std::min(8, totalPlanes);
        const int perP = (totalPlanes + nTasks - 1) / nTasks;
        dispatch_queue_t qGlob = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(nTasks, qGlob, ^(size_t tIdx) {
            int p0 = int(tIdx) * perP;
            int p1 = std::min(totalPlanes, p0 + perP);
            float32x4_t vsc = vdupq_n_f32(1.0f / 3.0f);
            for (int pl = p0; pl < p1; ++pl) {
                int n = pl / C;
                size_t off = size_t(pl) * W;
                const __fp16 *y0 = y0B + off, *y1 = y1B + off, *y2 = y2B + off;
                const __fp16 *r0 = r0B ? r0B + off : nullptr;
                const __fp16 *r1 = r1B ? r1B + off : nullptr;
                const __fp16 *r2 = r2B ? r2B + off : nullptr;
                __fp16* o = oB + off;
                const int zlo = zmP[n].lo, zhi = zmP[n].hi;
                if (zlo > 0) std::memset(o, 0, size_t(zlo) * 2);
                int j = zlo;
                for (; j + 8 <= zhi; j += 8) {
                    float16x8_t a0 = vld1q_f16(y0 + j), a1 = vld1q_f16(y1 + j), a2 = vld1q_f16(y2 + j);
                    float32x4_t s0 = vaddq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_low_f16(a1))), vcvt_f32_f16(vget_low_f16(a2)));
                    float32x4_t s1 = vaddq_f32(vaddq_f32(vcvt_f32_f16(vget_high_f16(a0)), vcvt_f32_f16(vget_high_f16(a1))), vcvt_f32_f16(vget_high_f16(a2)));
                    if (r0) { float16x8_t rv = vld1q_f16(r0 + j); s0 = vaddq_f32(s0, vcvt_f32_f16(vget_low_f16(rv))); s1 = vaddq_f32(s1, vcvt_f32_f16(vget_high_f16(rv))); }
                    if (r1) { float16x8_t rv = vld1q_f16(r1 + j); s0 = vaddq_f32(s0, vcvt_f32_f16(vget_low_f16(rv))); s1 = vaddq_f32(s1, vcvt_f32_f16(vget_high_f16(rv))); }
                    if (r2) { float16x8_t rv = vld1q_f16(r2 + j); s0 = vaddq_f32(s0, vcvt_f32_f16(vget_low_f16(rv))); s1 = vaddq_f32(s1, vcvt_f32_f16(vget_high_f16(rv))); }
                    vst1q_f16(o + j, vcombine_f16(vcvt_f16_f32(vmulq_f32(s0, vsc)), vcvt_f16_f32(vmulq_f32(s1, vsc))));
                }
                for (; j < zhi; ++j) {
                    float s = (float)y0[j] + (float)y1[j] + (float)y2[j];
                    if (r0) s += (float)r0[j];
                    if (r1) s += (float)r1[j];
                    if (r2) s += (float)r2[j];
                    o[j] = (__fp16)(s * (1.0f / 3.0f));
                }
                if (zhi < W) std::memset(o + zhi, 0, size_t(W - zhi) * 2);
            }
        });
        return true;
    }

    bool cpuUnshuffle(SharedTensor* polyT, int sTaps, bool reflect, SharedTensor* xsT, SharedTensor* xsRemT,
                      const std::vector<MaskSpan>& zmSpans, SharedTensor* outT, int offset) {
        const int N = outT->rows, C = outT->channels, W = outT->width, Q = polyT->width;
        const __fp16* polyBase = (const __fp16*)polyT->buffer.contents;
        const __fp16* xsBase = (const __fp16*)xsT->buffer.contents;
        const __fp16* xsRemBase = xsRemT ? (const __fp16*)xsRemT->buffer.contents : nullptr;
        __fp16* oBase = (__fp16*)outT->buffer.contents;
        const MaskSpan* zmP = zmSpans.data();
        const int totalPlanes = N * C;
        const int nTasks = std::min(8, totalPlanes);
        const int perP = (totalPlanes + nTasks - 1) / nTasks;
        dispatch_queue_t qGlob = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(nTasks, qGlob, ^(size_t tIdx) {
            int p0 = int(tIdx) * perP;
            int p1 = std::min(totalPlanes, p0 + perP);
            for (int pl = p0; pl < p1; ++pl) {
                int n = pl / C;
                const __fp16* poly = polyBase + size_t(pl) * sTaps * Q;
                const __fp16* xs = xsBase + size_t(pl) * W;
                const __fp16* xr = xsRemBase ? (xsRemBase + size_t(pl) * W) : nullptr;
                __fp16* o = oBase + size_t(pl) * W;
                const int zlo = zmP[n].lo, zhi = zmP[n].hi;
                if (zlo > 0) std::memset(o, 0, size_t(zlo) * 2);
                if (zhi < W) std::memset(o + zhi, 0, size_t(W - zhi) * 2);
                if (zlo >= zhi) continue;
                int w = zlo;
                if (reflect && w + offset == 0) {
                    float xv = (float)xs[w] + (xr ? (float)xr[w] : 0.0f);
                    o[w] = (__fp16)((float)poly[Q] + xv);
                    ++w;
                }
                if (w < zhi) {
                    int j0 = reflect ? (w + offset - 1) : (w + offset);
                    int q = j0 / sTaps, rem = j0 % sTaps;
                    for (; w < zhi; ++w) {
                        float v = (q < Q) ? (float)poly[size_t(rem) * Q + q] : 0.0f;
                        float xv = (float)xs[w] + (xr ? (float)xr[w] : 0.0f);
                        o[w] = (__fp16)(v + xv);
                        if (++rem == sTaps) { rem = 0; ++q; }
                    }
                }
            }
        });
        return true;
    }

    bool metalAdaSnake(id<MTLCommandQueue> q, SharedTensor* x, SharedTensor* out, SharedTensor* smT, SharedTensor* zmT,
                       size_t gbOffset, const PackMetaHost& metaIn, float eps, id<MTLBuffer> partial, id<MTLBuffer> ss,
                       int dIn, int dOut, SharedTensor* residual, std::string& errOut) {
        auto& sm = getSharedMetal();
        uint32_t dims[4] = {(uint32_t)x->rows, (uint32_t)x->channels, (uint32_t)x->width, (uint32_t)dIn};
        PackMetaHost meta = metaIn;
        meta.eps = eps;
        id<MTLCommandBuffer> cb = [(q ? q : sm.queue) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:(residual ? sm.statsAddPipe : sm.statsPipe)];
        if (residual) [e setBuffer:residual->buffer offset:0 atIndex:4];
        [e setBuffer:x->buffer offset:0 atIndex:0];
        [e setBuffer:smT->buffer offset:0 atIndex:1];
        [e setBuffer:partial offset:0 atIndex:2];
        [e setBytes:dims length:16 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(x->channels, x->rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:sm.finalizePipe];
        [e setBuffer:partial offset:0 atIndex:0];
        [e setBuffer:gbAll offset:gbOffset atIndex:1];
        [e setBuffer:ss offset:0 atIndex:2];
        [e setBytes:dims length:16 atIndex:3];
        [e setBytes:&meta length:sizeof(PackMetaHost) atIndex:4];
        [e dispatchThreads:MTLSizeMake(x->channels, meta.n_utts, 1) threadsPerThreadgroup:MTLSizeMake(std::min(x->channels, 256), 1, 1)];
        if (dIn == 1 && dOut == 1) {
            [e setComputePipelineState:sm.applyPipe];
        } else {
            [e setComputePipelineState:sm.applyPhasePipe];
            uint32_t pd[2] = {(uint32_t)dIn, (uint32_t)dOut};
            [e setBytes:pd length:8 atIndex:5];
        }
        [e setBuffer:x->buffer offset:0 atIndex:0];
        [e setBuffer:zmT->buffer offset:0 atIndex:1];
        [e setBuffer:ss offset:0 atIndex:2];
        [e setBuffer:out->buffer offset:0 atIndex:3];
        [e setBytes:dims length:16 atIndex:4];
        if (dIn == 1 && dOut == 1) {
            [e dispatchThreads:MTLSizeMake(x->width / 4, x->channels, x->rows) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        } else {
            int q4 = x->width / std::max(dIn, dOut) / 4;
            [e dispatchThreadgroups:MTLSizeMake((q4 + 63) / 64, x->channels, x->rows) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            errOut = cb.error ? cb.error.localizedDescription.UTF8String : "Metal adaSnake failed";
            return false;
        }
        return true;
    }

    bool metalJoin(id<MTLCommandQueue> q, SharedTensor* a, SharedTensor* b, SharedTensor* zm, SharedTensor* out, int mode, float scale, std::string& errOut) {
        auto& sm = getSharedMetal();
        uint32_t dims[4] = {(uint32_t)out->rows, (uint32_t)out->channels, (uint32_t)out->width, 0};
        float md[2] = {(float)mode, scale};
        id<MTLCommandBuffer> cb = [(q ? q : sm.queue) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:sm.joinPipe];
        [e setBuffer:a->buffer offset:0 atIndex:0];
        [e setBuffer:(b ? b->buffer : a->buffer) offset:0 atIndex:1];
        [e setBuffer:zm->buffer offset:0 atIndex:2];
        [e setBuffer:out->buffer offset:0 atIndex:3];
        [e setBytes:dims length:16 atIndex:4];
        [e setBytes:md length:8 atIndex:5];
        [e dispatchThreads:MTLSizeMake(out->width / 4, out->channels, out->rows) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            errOut = cb.error ? cb.error.localizedDescription.UTF8String : "Metal join failed";
            return false;
        }
        return true;
    }

    bool metalJoin3(SharedTensor* y0, SharedTensor* r0, SharedTensor* y1, SharedTensor* r1,
                    SharedTensor* y2, SharedTensor* r2, SharedTensor* zm, SharedTensor* out, std::string& errOut) {
        auto& sm = getSharedMetal();
        uint32_t dims[4] = {(uint32_t)out->rows, (uint32_t)out->channels, (uint32_t)out->width, 0};
        uint32_t flags = (r0 ? 1u : 0u) | (r1 ? 2u : 0u) | (r2 ? 4u : 0u);
        id<MTLCommandBuffer> cb = [sm.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:sm.join3Pipe];
        [e setBuffer:y0->buffer offset:0 atIndex:0];
        [e setBuffer:(r0 ? r0->buffer : y0->buffer) offset:0 atIndex:1];
        [e setBuffer:y1->buffer offset:0 atIndex:2];
        [e setBuffer:(r1 ? r1->buffer : y1->buffer) offset:0 atIndex:3];
        [e setBuffer:y2->buffer offset:0 atIndex:4];
        [e setBuffer:(r2 ? r2->buffer : y2->buffer) offset:0 atIndex:5];
        [e setBuffer:zm->buffer offset:0 atIndex:6];
        [e setBuffer:out->buffer offset:0 atIndex:7];
        [e setBytes:dims length:16 atIndex:8];
        [e setBytes:&flags length:4 atIndex:9];
        [e dispatchThreads:MTLSizeMake(out->width / 4, out->channels, out->rows) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            errOut = cb.error ? cb.error.localizedDescription.UTF8String : "Metal join3 failed";
            return false;
        }
        return true;
    }

    bool metalUnshuffle(SharedTensor* poly, int sTaps, SharedTensor* xs, SharedTensor* xsRem, SharedTensor* zm, SharedTensor* out, int offset, std::string& errOut) {
        auto& sm = getSharedMetal();
        uint32_t dims[4] = {(uint32_t)out->rows, (uint32_t)out->channels, (uint32_t)out->width, 0};
        uint32_t p[4] = {(uint32_t)sTaps, (uint32_t)(xsRem ? 1 : 0), (uint32_t)poly->width, (uint32_t)offset};
        id<MTLCommandBuffer> cb = [sm.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:(sTaps == 10 ? sm.unshuffle10Pipe : sm.unshuffle6Pipe)];
        [e setBuffer:poly->buffer offset:0 atIndex:0];
        [e setBuffer:xs->buffer offset:0 atIndex:1];
        [e setBuffer:zm->buffer offset:0 atIndex:2];
        [e setBuffer:out->buffer offset:0 atIndex:3];
        [e setBytes:dims length:16 atIndex:4];
        [e setBytes:p length:16 atIndex:5];
        [e setBuffer:(xsRem ? xsRem->buffer : xs->buffer) offset:0 atIndex:6];
        [e dispatchThreads:MTLSizeMake(out->width, out->channels, out->rows) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            errOut = cb.error ? cb.error.localizedDescription.UTF8String : "Metal unshuffle failed";
            return false;
        }
        return true;
    }
};

extern "C" {

AneBucket* ane_bucket_load(const char* dir_c, const char* cache_dir_c, int rows, char** err_out) {
    @autoreleasepool {
        auto& sm = getSharedMetal();
        if (!sm.initError.empty()) {
            if (err_out) *err_out = dupErr(sm.initError);
            return nullptr;
        }
        NSString* dir = @(dir_c);
        NSString* cacheDir = cache_dir_c ? @(cache_dir_c) : dir;
        NSString* planPath = [dir stringByAppendingPathComponent:@"plan.json"];
        NSData* pdata = [NSData dataWithContentsOfFile:planPath];
        if (!pdata) { if (err_out) *err_out = dupErr("failed to read plan.json"); return nullptr; }
        NSError* err = nil;
        NSDictionary* plan = [NSJSONSerialization JSONObjectWithData:pdata options:0 error:&err];
        if (!plan) { if (err_out) *err_out = dupErr("invalid plan.json"); return nullptr; }

        auto* b = new AneBucket();
        b->rows = rows;
        b->core = [plan[@"core"] intValue];
        b->halo = [plan[@"halo"] intValue];
        b->w0 = [plan[@"w0"] intValue];
        b->w1 = [plan[@"w1"] intValue];
        b->w2 = [plan[@"w2"] intValue];
        b->extra2 = [plan[@"extra2"] intValue];
        b->q6 = [plan[@"q6"] intValue];
        b->harPad = [plan[@"har_pad"] intValue];
        b->crop2 = plan[@"crop2"] ? [plan[@"crop2"] intValue] : 0;
        b->residGpu = plan[@"resid_gpu"] ? [plan[@"resid_gpu"] boolValue] : false;

        NSDictionary* ph = plan[@"phase"];
        if (ph) {
            for (NSString* k in ph) {
                b->phase[k.UTF8String] = [ph[k] intValue];
            }
        }
        NSArray* adains = plan[@"adain"];
        size_t totalGbBytes = 0;
        for (size_t i = 0; i < adains.count; ++i) {
            NSDictionary* e = adains[i];
            AdaINEntry ae;
            ae.name = [e[@"name"] UTF8String];
            ae.channels = [e[@"channels"] intValue];
            ae.eps = [e[@"eps"] floatValue];
            ae.weight = [e[@"weight"] intValue];
            ae.bias = [e[@"bias"] intValue];
            ae.alpha = [e[@"alpha"] intValue];
            ae.gbOffset = totalGbBytes;
            size_t sz = size_t(rows) * size_t(2 * ae.channels) * 4;
            totalGbBytes += (sz + 255) & ~size_t(255); // 256-byte alignment for Metal buffer offsets
            b->adaIndex[ae.name] = i;
            b->adain.push_back(ae);
        }
        b->gbAll = [sm.device newBufferWithLength:std::max(totalGbBytes, size_t(256)) options:MTLResourceStorageModeShared];
        if (!b->gbAll) { delete b; if (err_out) *err_out = dupErr("gbAll alloc failed"); return nullptr; }

        NSData* tdata = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"adain.bin"]];
        if (!tdata || tdata.length % 4 != 0) {
            delete b;
            if (err_out) *err_out = dupErr("failed to read adain.bin");
            return nullptr;
        }
        b->table.resize(tdata.length / 4);
        std::memcpy(b->table.data(), tdata.bytes, tdata.length);

        // Locate or compile hybrid_generator_r{rows}.mlmodelc
        NSString* mlcName = [NSString stringWithFormat:@"hybrid_generator_r%d.mlmodelc", rows];
        NSString* mlcInDir = [dir stringByAppendingPathComponent:mlcName];
        NSString* mlcInCache = [cacheDir stringByAppendingPathComponent:mlcName];
        NSFileManager* fm = [NSFileManager defaultManager];
        NSString* modelPath = nil;
        if ([fm fileExistsAtPath:mlcInDir]) {
            modelPath = mlcInDir;
        } else if ([fm fileExistsAtPath:mlcInCache]) {
            modelPath = mlcInCache;
        } else {
            NSString* pkg = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"hybrid_generator_r%d.mlpackage", rows]];
            if (![fm fileExistsAtPath:pkg]) {
                delete b;
                if (err_out) *err_out = dupErr("missing hybrid_generator package for rows " + std::to_string(rows));
                return nullptr;
            }
            [fm createDirectoryAtPath:cacheDir withIntermediateDirectories:YES attributes:nil error:nil];
            NSURL* tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkg] error:&err];
            if (!tmp) {
                std::string msg = std::string("compileModelAtURL failed: ") + (err ? err.localizedDescription.UTF8String : "");
                delete b;
                if (err_out) *err_out = dupErr(msg);
                return nullptr;
            }
            if (![fm moveItemAtURL:tmp toURL:[NSURL fileURLWithPath:mlcInCache] error:nil]) {
                [fm removeItemAtURL:tmp error:nil];
            }
            modelPath = mlcInCache;
        }

        // Load all 53 functions: Direct _ANEInMemoryModel when KOKORO_ANE_DIRECT=1 (with clean Core ML fallback).
        NSArray* funcs = plan[@"functions"];
        const bool wantDirect = []() {
            const char* e = std::getenv("KOKORO_ANE_DIRECT");
            return e && std::strcmp(e, "1") == 0;
        }();
        bool loadedDirect = false;
        if (wantDirect && b->residGpu && getFoldedDirectAne().ready) {
            const auto& dc = getFoldedDirectAne();
            NSString* absModelPath = [[NSURL fileURLWithPath:modelPath] URLByStandardizingPath].path;
            NSString* milPath = [absModelPath stringByAppendingPathComponent:@"model.mil"];
            NSString* weightPath = [absModelPath stringByAppendingPathComponent:@"weights/weight.bin"];
            NSString* milFull = [NSString stringWithContentsOfFile:milPath encoding:NSUTF8StringEncoding error:&err];
            NSData* realW = [NSData dataWithContentsOfFile:weightPath options:NSDataReadingMappedIfSafe error:&err];
            if (milFull && realW) {
                loadedDirect = true;
                NSDictionary* wDict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": realW}};
                for (NSString* fn in funcs) {
                    NSString* needle = [NSString stringWithFormat:@"func %@<", fn];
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
                    b->directModels[fn.UTF8String] = inMem;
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
        if (wantDirect && !loadedDirect) {
            std::fprintf(stderr, "[ane-load] r=%d DirectANE unavailable/fallback (residGpu=%d err=%s)\n",
                         rows, (int)b->residGpu, err ? err.localizedDescription.UTF8String : "none");
        } else if (std::getenv("KOKORO_ANE_PROFILE") && std::strcmp(std::getenv("KOKORO_ANE_PROFILE"), "1") == 0) {
            std::fprintf(stderr, "[ane-load] r=%d direct=%d\n", rows, (int)loadedDirect);
        }
        if (!loadedDirect) {
            NSURL* modelURL = [NSURL fileURLWithPath:modelPath];
            for (NSString* fn in funcs) {
                MLModelConfiguration* cfg = [MLModelConfiguration new];
                cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                cfg.functionName = fn;
                MLModel* m = [MLModel modelWithContentsOfURL:modelURL configuration:cfg error:&err];
                if (!m) {
                    std::string msg = std::string("load ") + fn.UTF8String + ": " + (err ? err.localizedDescription.UTF8String : "");
                    delete b;
                    if (err_out) *err_out = dupErr(msg);
                    return nullptr;
                }
                b->models[fn.UTF8String] = m;
            }
        }

        // Pre-allocate all SharedTensors, Chains, and pre-bound Core ML StepBindings once at load.
        std::string bErr;
        const int w0 = b->w0, w1 = b->w1, w2s = b->w2s();
        b->xIn = b->pooled("x_pre", 512, w0, bErr);
        b->harIn = b->pooled("har", 22, w2s, bErr);
        b->har6In = b->pooled("har6", 22 * 6, b->q6, bErr);
        b->m1s = b->pooled("sm1", 1, w1, bErr);
        b->m1z = b->pooled("zm1", 1, w1, bErr);
        b->m2s = b->pooled("sm2", 1, w2s, bErr);
        b->m2z = b->pooled("zm2", 1, w2s, bErr);
        b->n1Ch = b->getChain("n1", 128, w2s, bErr);
        b->x1 = b->pooled("x1", 256, w1, bErr);
        b->poly0 = b->pooled("poly0", 256 * 10, w0, bErr);
        for (int j = 0; j < 3; ++j) b->s1Ch[j] = b->getChain("s1b" + std::to_string(j), 256, w1, bErr);
        b->x2 = b->pooled("x2", 128, w2s, bErr);
        b->poly1 = b->pooled("poly1", 128 * 6, w1, bErr);
        b->s2Ch[0] = b->n1Ch;
        for (int j = 1; j < 3; ++j) b->s2Ch[j] = b->getChain("s2b" + std::to_string(j), 128, w2s, bErr);
        b->logits = b->pooled("logits", 22, w2s, bErr);
        if (!bErr.empty()) { delete b; if (err_out) *err_out = dupErr(bErr); return nullptr; }

        auto bind1 = [&](StepBinding& sb, const char* fn, const char* inName, SharedTensor* inT, SharedTensor* outT) -> bool {
            if (b->useDirect) {
                auto it = b->directModels.find(fn);
                if (it == b->directModels.end()) { bErr = std::string("missing direct ") + fn; return false; }
                return sb.initDirect1(fn, it->second, inT, outT, bErr);
            }
            auto it = b->models.find(fn);
            if (it == b->models.end()) { bErr = std::string("missing ") + fn; return false; }
            return sb.init1(fn, it->second, inName, inT, outT, bErr);
        };
        bool ok = true;
        ok = ok && bind1(b->stepUps0, "ups0", "x", b->xIn, b->poly0);
        ok = ok && bind1(b->stepNc0, "nc0", "har6", b->har6In, b->s1Ch[0]->ping[1]);
        ok = ok && bind1(b->stepNc1, "nc1", "har", b->harIn, b->n1Ch->ping[1]);
        // Fused `join3` always writes Stage 1 output into `s1Ch[0]->ping[0]` and Stage 2 output into `s2Ch[0]->ping[0]`.
        ok = ok && bind1(b->stepUps1, "ups1", "x", b->s1Ch[0]->ping[0], b->poly1);
        ok = ok && bind1(b->stepPost, "post", "x", b->s2Ch[0]->ping[0], b->logits);
        ok = ok && b->bindResBlock(b->planNr0, "nr0", b->s1Ch[0]->ping[1], b->s1Ch[0], bErr);
        ok = ok && b->bindResBlock(b->planNr1, "nr1", b->n1Ch->ping[1], b->n1Ch, bErr);
        for (int j = 0; j < 3; ++j) ok = ok && b->bindResBlock(b->planRb[j], "rb" + std::to_string(j), b->x1, b->s1Ch[j], bErr);
        for (int j = 0; j < 3; ++j) ok = ok && b->bindResBlock(b->planRb[3 + j], "rb" + std::to_string(3 + j), b->x2, b->s2Ch[j], bErr);
        if (!ok) { delete b; if (err_out) *err_out = dupErr(bErr); return nullptr; }

        return b;
    }
}

void ane_bucket_free(AneBucket* b) {
    @autoreleasepool {
        delete b;
    }
}

static bool aneProfEnabled() {
    static bool en = []() { const char* e = std::getenv("KOKORO_ANE_PROF"); return e && e[0] == '1'; }();
    return en;
}
struct AneProf {
    std::atomic<uint64_t> calls{0}, ns_fold{0}, ns_run{0}, ns_istft{0};
    ~AneProf() {
        uint64_t c = calls.load();
        if (c > 0 && aneProfEnabled()) {
            std::fprintf(stderr, "[ane-prof] calls=%llu fold=%.3fs run=%.3fs istft=%.3fs (total=%.3fs)\n",
                (unsigned long long)c, ns_fold.load() * 1e-9, ns_run.load() * 1e-9, ns_istft.load() * 1e-9,
                (ns_fold.load() + ns_run.load() + ns_istft.load()) * 1e-9);
        }
    }
};
static AneProf gAneProf;

int ane_bucket_synthesize_packed(AneBucket* b, const AnePackedItem* items, int n_items, char** err_out) {
    if (!b || !items || n_items <= 0 || n_items > 16) {
        if (err_out) *err_out = dupErr("invalid packed args");
        return -1;
    }
    const int r = b->rows, core = b->core;
    if (r > 16) {
        if (err_out) *err_out = dupErr("bucket rows > 16 unsupported");
        return -1;
    }
    int rowToUtt[16];
    for (int i = 0; i < 16; ++i) rowToUtt[i] = -1;
    int prevEnd = 0;
    for (int u = 0; u < n_items; ++u) {
        const AnePackedItem& it = items[u];
        if (!it.xpre_nlc || !it.har_nlc || !it.style128 || !it.out_audio) {
            if (err_out) *err_out = dupErr("null pointer in packed item");
            return -1;
        }
        if (it.row_start != prevEnd || it.row_count <= 0 || it.row_start + it.row_count > r) {
            if (err_out) *err_out = dupErr("packed item row ranges must be contiguous from 0 within bucket bounds");
            return -1;
        }
        if (it.valid_xpre <= 0 || it.valid_xpre > it.row_count * core || it.har_frames < 0) {
            if (err_out) *err_out = dupErr("packed item valid_xpre/har_frames out of row slice capacity");
            return -1;
        }
        for (int rn = it.row_start; rn < it.row_start + it.row_count; ++rn) {
            rowToUtt[rn] = u;
        }
        prevEnd = it.row_start + it.row_count;
    }

    std::lock_guard<std::mutex> guard(b->callMutex);
    const bool prof = aneProfEnabled();
    const auto tStart = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    @autoreleasepool {
        std::string errStr;
        const int halo = b->halo;
        const int w0 = b->w0, w1 = b->w1, w2 = b->w2, w2s = b->w2s(), crop = b->crop2;
        const int q6 = b->q6, harPad = b->harPad;
        dispatch_queue_t qGlob = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        // 1 & 2. Direct tiled f32->fp16 folding straight into IOSurface buffers for all packed items.
        __fp16* xInBase = (__fp16*)b->xIn->buffer.contents;
        __fp16* harInBase = (__fp16*)b->harIn->buffer.contents;
        __fp16* har6Base = (__fp16*)b->har6In->buffer.contents;
        const int* rowToUttPtr = rowToUtt;
        dispatch_apply(r, qGlob, ^(size_t rn) {
            __fp16* xDst = xInBase + rn * size_t(512) * w0;
            __fp16* hDst = harInBase + rn * size_t(22) * w2s;
            __fp16* h6Dst = har6Base + rn * size_t(22 * 6) * q6;
            const int u = rowToUttPtr[rn];
            if (u < 0) {
                std::memset(xDst, 0, size_t(512) * w0 * 2);
                std::memset(hDst, 0, size_t(22) * w2s * 2);
                std::memset(h6Dst, 0, size_t(22 * 6) * q6 * 2);
                return;
            }
            const AnePackedItem& it = items[u];
            const int localRn = int(rn) - it.row_start;
            const int valid_xpre = it.valid_xpre;
            const int harValid = valid_xpre * 60 + 1;
            const int harUse = std::min(harValid, it.har_frames);
            const float* xpre_nlc = it.xpre_nlc;
            const float* har_nlc = it.har_nlc;

            // 1a. Fold xPre [valid_xpre, 512] -> xIn [r, 512, w0] directly as fp16 in 8-col tiles.
            int g0x = localRn * core - halo;
            int xlo = std::clamp(-g0x, 0, w0);
            int xhi = std::clamp(valid_xpre - g0x, 0, w0);
            if (xlo >= xhi) {
                std::memset(xDst, 0, size_t(512) * w0 * 2);
            } else {
                for (int c = 0; c < 512; ++c) {
                    __fp16* row = xDst + size_t(c) * w0;
                    if (xlo > 0) std::memset(row, 0, size_t(xlo) * 2);
                    if (xhi < w0) std::memset(row + xhi, 0, size_t(w0 - xhi) * 2);
                }
                int col = xlo;
                for (; col + 8 <= xhi; col += 8) {
                    const float* s0 = xpre_nlc + size_t(g0x + col + 0) * 512;
                    const float* s1 = xpre_nlc + size_t(g0x + col + 1) * 512;
                    const float* s2 = xpre_nlc + size_t(g0x + col + 2) * 512;
                    const float* s3 = xpre_nlc + size_t(g0x + col + 3) * 512;
                    const float* s4 = xpre_nlc + size_t(g0x + col + 4) * 512;
                    const float* s5 = xpre_nlc + size_t(g0x + col + 5) * 512;
                    const float* s6 = xpre_nlc + size_t(g0x + col + 6) * 512;
                    const float* s7 = xpre_nlc + size_t(g0x + col + 7) * 512;
                    for (int c = 0; c < 512; ++c) {
                        float a[4] = {s0[c], s1[c], s2[c], s3[c]};
                        float b4[4] = {s4[c], s5[c], s6[c], s7[c]};
                        vst1q_f16(xDst + size_t(c) * w0 + col, vcombine_f16(vcvt_f16_f32(vld1q_f32(a)), vcvt_f16_f32(vld1q_f32(b4))));
                    }
                }
                for (; col < xhi; ++col) {
                    const float* src = xpre_nlc + size_t(g0x + col) * 512;
                    for (int c = 0; c < 512; ++c) xDst[size_t(c) * w0 + col] = (__fp16)src[c];
                }
            }

            // 2a. Fold har [har_frames, 22] -> harIn [r, 22, w2s] (cropped by `crop`) directly as fp16.
            int g0h = (localRn * core - halo) * 60;
            int hlo = std::clamp(-g0h - crop, 0, w2s);
            int hhi = std::clamp(harUse - g0h - crop, 0, w2s);
            if (hlo >= hhi) {
                std::memset(hDst, 0, size_t(22) * w2s * 2);
            } else {
                for (int c = 0; c < 22; ++c) {
                    __fp16* row = hDst + size_t(c) * w2s;
                    if (hlo > 0) std::memset(row, 0, size_t(hlo) * 2);
                    if (hhi < w2s) std::memset(row + hhi, 0, size_t(w2s - hhi) * 2);
                }
                int col = hlo;
                for (; col + 8 <= hhi; col += 8) {
                    int t0 = g0h + crop + col;
                    const float* s0 = har_nlc + size_t(t0 + 0) * 22;
                    const float* s1 = har_nlc + size_t(t0 + 1) * 22;
                    const float* s2 = har_nlc + size_t(t0 + 2) * 22;
                    const float* s3 = har_nlc + size_t(t0 + 3) * 22;
                    const float* s4 = har_nlc + size_t(t0 + 4) * 22;
                    const float* s5 = har_nlc + size_t(t0 + 5) * 22;
                    const float* s6 = har_nlc + size_t(t0 + 6) * 22;
                    const float* s7 = har_nlc + size_t(t0 + 7) * 22;
                    for (int c = 0; c < 22; ++c) {
                        float a[4] = {s0[c], s1[c], s2[c], s3[c]};
                        float b4[4] = {s4[c], s5[c], s6[c], s7[c]};
                        vst1q_f16(hDst + size_t(c) * w2s + col, vcombine_f16(vcvt_f16_f32(vld1q_f32(a)), vcvt_f16_f32(vld1q_f32(b4))));
                    }
                }
                for (; col < hhi; ++col) {
                    const float* src = har_nlc + size_t(g0h + crop + col) * 22;
                    for (int c = 0; c < 22; ++c) hDst[size_t(c) * w2s + col] = (__fp16)src[c];
                }
            }

            // 2b. Direct space-to-depth 6 -> har6In [r, 22*6, q6] as fp16.
            int rawLo = std::max(0, -g0h);
            int rawHi = std::min(w2, harUse - g0h);
            if (rawLo >= rawHi) {
                std::memset(h6Dst, 0, size_t(22 * 6) * q6 * 2);
            } else {
                for (int e = 0; e < 6; ++e) {
                    int numLo = rawLo + harPad - e;
                    int numHi = rawHi + harPad - e;
                    int qlo = (numLo <= 0) ? 0 : (numLo + 5) / 6;
                    int qhi = (numHi <= 0) ? 0 : (numHi + 5) / 6;
                    if (qlo > q6) qlo = q6;
                    if (qhi > q6) qhi = q6;
                    for (int c = 0; c < 22; ++c) {
                        __fp16* row = h6Dst + size_t(c * 6 + e) * q6;
                        if (qlo > 0) std::memset(row, 0, size_t(qlo) * 2);
                        if (qhi < q6) std::memset(row + qhi, 0, size_t(q6 - qhi) * 2);
                    }
                    int q = qlo;
                    for (; q + 4 <= qhi; q += 4) {
                        int t0 = g0h + 6 * q + e - harPad;
                        const float* s0 = har_nlc + size_t(t0) * 22;
                        const float* s1 = har_nlc + size_t(t0 + 6) * 22;
                        const float* s2 = har_nlc + size_t(t0 + 12) * 22;
                        const float* s3 = har_nlc + size_t(t0 + 18) * 22;
                        for (int c = 0; c < 22; ++c) {
                            float a[4] = {s0[c], s1[c], s2[c], s3[c]};
                            vst1_f16(h6Dst + size_t(c * 6 + e) * q6 + q, vcvt_f16_f32(vld1q_f32(a)));
                        }
                    }
                    for (; q < qhi; ++q) {
                        const float* src = har_nlc + size_t(g0h + 6 * q + e - harPad) * 22;
                        for (int c = 0; c < 22; ++c) h6Dst[size_t(c * 6 + e) * q6 + q] = (__fp16)src[c];
                    }
                }
            }
        });

        // 3. Closed-form fp16 masks sm1, zm1, sm2, zm2 + per-utterance PackMetaHost.
        PackMetaHost meta1, meta2;
        fillMasksFp16Packed((uint16_t*)b->m1s->buffer.contents, (uint16_t*)b->m1z->buffer.contents,
                            r, core, halo, 10, 0, w1, items, n_items, false, meta1, b->sm1Spans, b->zm1Spans);
        fillMasksFp16Packed((uint16_t*)b->m2s->buffer.contents, (uint16_t*)b->m2z->buffer.contents,
                            r, core, halo, 60, crop, w2s, items, n_items, true, meta2, b->sm2Spans, b->zm2Spans);

        // 4. Style projections for all 48 AdaIN layers x n_items into single combined `gbAll` MTLBuffer.
        uint8_t* gbBase = (uint8_t*)b->gbAll.contents;
        for (size_t i = 0; i < b->adain.size(); ++i) {
            const auto& ae = b->adain[i];
            int c = ae.channels;
            float* gb = (float*)(gbBase + ae.gbOffset);
            for (int u = 0; u < n_items; ++u) {
                float h[512];
                vDSP_mmul(b->table.data() + ae.weight, 1, items[u].style128, 1, h, 1, vDSP_Length(2 * c), 1, 128);
                float* gbu = gb + size_t(u) * 2 * c;
                for (int k = 0; k < c; ++k) {
                    float alpha = b->table[ae.alpha + k];
                    gbu[2 * k] = (1.0f + h[k] + b->table[ae.bias + k]) * alpha;
                    gbu[2 * k + 1] = (h[c + k] + b->table[ae.bias + c + k]) * alpha;
                }
            }
        }

        const bool cpuAdain = aneCpuAdainEnabled();
        const auto tRun0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // Zero-allocation ResBlock executor using pre-bound Core ML StepBindings.
        auto runResblock = [&](const ResBlockPlan& pl, SharedTensor* smT, SharedTensor* zmT,
                               const std::vector<MaskSpan>& smSp, const std::vector<MaskSpan>& zmSp,
                               const PackMetaHost& meta, bool deferRes, SharedTensor*& outPtr, SharedTensor*& remPtr,
                               std::string& eOut) -> bool {
            Chain* ch = pl.ch;
            SharedTensor* x = pl.start;
            SharedTensor* pending = nullptr;
            for (int k = 0; k < 3; ++k) {
                SharedTensor* next = ch->ping[k % 2];
                int d = pl.phaseD[k];
                if (cpuAdain) {
                    if (!b->cpuAdaSnake(x, ch->t1, smSp, zmSp, pl.gbOff1[k], meta, pl.eps1[k], 1, d, pending)) return false;
                } else {
                    if (!b->metalAdaSnake(ch->queue, x, ch->t1, smT, zmT, pl.gbOff1[k], meta, pl.eps1[k], ch->partial, ch->ss, 1, d, pending, eOut)) return false;
                }
                pending = nullptr;
                if (!pl.c1[k].run(eOut)) return false;
                if (cpuAdain) {
                    if (!b->cpuAdaSnake(next, ch->t1, smSp, zmSp, pl.gbOff2[k], meta, pl.eps2[k], d, 1, nullptr)) return false;
                } else {
                    if (!b->metalAdaSnake(ch->queue, next, ch->t1, smT, zmT, pl.gbOff2[k], meta, pl.eps2[k], ch->partial, ch->ss, d, 1, nullptr, eOut)) return false;
                }
                if (!pl.c2[k].run(eOut)) return false;
                if (b->residGpu) pending = x;
                x = next;
            }
            if (pending && !deferRes) {
                if (cpuAdain) {
                    b->cpuJoin(pending, nullptr, zmSp, x, 1, 1.0f);
                } else {
                    if (!b->metalJoin(ch->queue, pending, nullptr, zmT, x, 1, 1.0f, eOut)) return false;
                }
                pending = nullptr;
            }
            outPtr = x;
            remPtr = pending;
            return true;
        };

        // 5. Launch Stage-2 noise branch concurrently with Stage 1
        SharedTensor *xs2 = nullptr, *xs2Rem = nullptr;
        std::string n1Err;
        bool n1Ok = true;
        auto* runRbPtr = &runResblock;
        const PackMetaHost* meta1Ptr = &meta1;
        const PackMetaHost* meta2Ptr = &meta2;
        SharedTensor** xs2Ptr = &xs2;
        SharedTensor** xs2RemPtr = &xs2Rem;
        bool* n1OkPtr = &n1Ok;
        std::string* n1ErrPtr = &n1Err;
        dispatch_group_t n1Grp = dispatch_group_create();
        dispatch_group_async(n1Grp, qGlob, ^{
            std::string e;
            if (!b->stepNc1.run(e) ||
                !(*runRbPtr)(b->planNr1, b->m2s, b->m2z, b->sm2Spans, b->zm2Spans, *meta2Ptr, true, *xs2Ptr, *xs2RemPtr, e)) {
                *n1OkPtr = false;
                *n1ErrPtr = e;
            }
        });

        // 6. Stage 1: ups0 in parallel with nc0 -> nr0
        SharedTensor *xs1 = nullptr, *xs1Rem = nullptr;
        std::string eUps0, eNr0;
        bool okUps0 = true, okNr0 = true;
        SharedTensor** xs1Ptr = &xs1;
        SharedTensor** xs1RemPtr = &xs1Rem;
        std::string* eUps0Ptr = &eUps0;
        std::string* eNr0Ptr = &eNr0;
        bool* okUps0Ptr = &okUps0;
        bool* okNr0Ptr = &okNr0;
        dispatch_group_t s1PrepGrp = dispatch_group_create();
        dispatch_group_async(s1PrepGrp, qGlob, ^{
            if (!b->stepUps0.run(*eUps0Ptr)) *okUps0Ptr = false;
        });
        dispatch_group_async(s1PrepGrp, qGlob, ^{
            if (!b->stepNc0.run(*eNr0Ptr) ||
                !(*runRbPtr)(b->planNr0, b->m1s, b->m1z, b->sm1Spans, b->zm1Spans, *meta1Ptr, true, *xs1Ptr, *xs1RemPtr, *eNr0Ptr)) {
                *okNr0Ptr = false;
            }
        });
        dispatch_group_wait(s1PrepGrp, DISPATCH_TIME_FOREVER);
        if (!okUps0 || !okNr0) {
            dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
            if (err_out) *err_out = dupErr(!okUps0 ? eUps0 : eNr0);
            return -1;
        }
        if (cpuAdain) {
            b->cpuUnshuffle(b->poly0, 10, false, xs1, xs1Rem, b->zm1Spans, b->x1, 0);
        } else if (!b->metalUnshuffle(b->poly0, 10, xs1, xs1Rem, b->m1z, b->x1, 0, errStr)) {
            dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
            if (err_out) *err_out = dupErr(errStr);
            return -1;
        }

        // Lock-free 3-branch MRF + single fused 1-pass `join3` into `ys[0]` (`ch[0]->ping[0]`).
        auto runMrf = [&](int stageIdx, SharedTensor* smT, SharedTensor* zmT,
                          const std::vector<MaskSpan>& smSp, const std::vector<MaskSpan>& zmSp,
                          const PackMetaHost& meta, std::string& eOut) -> bool {
            SharedTensor* ys[3] = {nullptr, nullptr, nullptr};
            SharedTensor* rems[3] = {nullptr, nullptr, nullptr};
            std::string errs[3];
            bool oks[3] = {true, true, true};
            SharedTensor** ysPtr = ys;
            SharedTensor** remsPtr = rems;
            std::string* errsPtr = errs;
            bool* oksPtr = oks;
            const auto* smSpPtr = &smSp;
            const auto* zmSpPtr = &zmSp;
            const PackMetaHost* metaPtr = &meta;
            dispatch_group_t g = dispatch_group_create();
            for (int j = 0; j < 3; ++j) {
                const ResBlockPlan* plJ = &b->planRb[stageIdx * 3 + j];
                dispatch_group_async(g, qGlob, ^{
                    if (!(*runRbPtr)(*plJ, smT, zmT, *smSpPtr, *zmSpPtr, *metaPtr, true, ysPtr[j], remsPtr[j], errsPtr[j])) {
                        oksPtr[j] = false;
                    }
                });
            }
            dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
            for (int j = 0; j < 3; ++j) {
                if (!oks[j]) { eOut = errs[j]; return false; }
            }
            // Output ALWAYS lands in `ys[0]` (= `s1Ch[0]->ping[0]` or `s2Ch[0]->ping[0]`), matching pre-bound `ups1`/`post`.
            if (cpuAdain) {
                return b->cpuJoin3(ys[0], rems[0], ys[1], rems[1], ys[2], rems[2], zmSp, ys[0]);
            }
            return b->metalJoin3(ys[0], rems[0], ys[1], rems[1], ys[2], rems[2], zmT, ys[0], eOut);
        };

        if (!runMrf(0, b->m1s, b->m1z, b->sm1Spans, b->zm1Spans, meta1, errStr)) {
            dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
            if (err_out) *err_out = dupErr(errStr);
            return -1;
        }

        // 7. Stage 2: ups1 -> wait for n1Grp -> unshuffle -> MRF -> post
        if (!b->stepUps1.run(errStr)) {
            dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
            if (err_out) *err_out = dupErr(errStr);
            return -1;
        }
        dispatch_group_wait(n1Grp, DISPATCH_TIME_FOREVER);
        if (!n1Ok) { if (err_out) *err_out = dupErr(n1Err); return -1; }
        if (cpuAdain) {
            b->cpuUnshuffle(b->poly1, 6, true, xs2, xs2Rem, b->zm2Spans, b->x2, crop);
        } else if (!b->metalUnshuffle(b->poly1, 6, xs2, xs2Rem, b->m2z, b->x2, crop, errStr)) {
            if (err_out) *err_out = dupErr(errStr);
            return -1;
        }
        if (!runMrf(1, b->m2s, b->m2z, b->sm2Spans, b->zm2Spans, meta2, errStr)) {
            if (err_out) *err_out = dupErr(errStr);
            return -1;
        }
        if (!b->stepPost.run(errStr)) {
            if (err_out) *err_out = dupErr(errStr);
            return -1;
        }

        const auto tIstft0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // 8. 256-frame L1/L2-tiled `cblas_sgemm` iSTFT writing directly to each item's `out_audio`.
        constexpr int bins = 11, nfft = 20, hop = 5, pad = 10, TILE = 256;
        const int span = core * 60;
        const uint16_t* logBase = (const uint16_t*)b->logits->buffer.contents;
        const float* basis = getSharedMetal().istftBasis.data();

        auto runIstftOne = [&](int u, int maxParts) {
            const AnePackedItem& it = items[u];
            const int frames = it.valid_xpre * 60 + 1;
            const int full = (frames - 1) * hop + nfft;
            const int outSamples = it.valid_xpre * 300;
            const int localRows = it.row_count;
            const int rowStart = it.row_start;
            float* out_audio = it.out_audio;
            const int parts = std::max(1, std::min(maxParts, frames / 64));
            const int per = (frames + parts - 1) / parts;

            float headSeams[4][15] = {{0}};
            float tailSeams[4][15] = {{0}};
            float (*headPtr)[15] = headSeams;
            float (*tailPtr)[15] = tailSeams;

            auto doPart = ^(size_t part) {
                const int pIdx = int(part);
                const int f0 = pIdx * per;
                const int f1 = std::min(frames, f0 + per);
                if (f0 >= f1) return;

                const int ownLo = (pIdx == 0) ? 0 : (f0 * hop + 15);
                const int ownHi = (pIdx + 1 == parts) ? full : (f1 * hop);
                const int clrLo = std::max(0, ownLo - pad);
                const int clrHi = std::min(outSamples, ownHi - pad);
                if (clrLo < clrHi) std::memset(out_audio + clrLo, 0, size_t(clrHi - clrLo) * sizeof(float));

                float spec[2 * bins * TILE];
                float mag[bins * TILE];
                float phase[bins * TILE];
                float cosP[bins * TILE];
                float sinP[bins * TILE];
                float coef[2 * bins * TILE];
                float frameSamples[nfft * TILE];

                for (int tf0 = f0; tf0 < f1; tf0 += TILE) {
                    const int tf1 = std::min(f1, tf0 + TILE);
                    const int nt = tf1 - tf0;
                    std::memset(spec, 0, size_t(2 * bins * nt) * sizeof(float));
                    for (int c = 0; c < 2 * bins; ++c) {
                        for (int rn = 0; rn < localRows; ++rn) {
                            int lo = std::max(tf0, rn * span);
                            int hi = std::min(tf1, (rn == localRows - 1) ? frames : std::min((rn + 1) * span, frames));
                            if (hi <= lo) continue;
                            int j0 = lo - (rn * core - halo) * 60 - crop;
                            int cnt = hi - lo;
                            int gRn = rowStart + rn;
                            vImage_Buffer s = {(void*)(logBase + (size_t(gRn) * 22 + c) * w2s + j0), 1, (vImagePixelCount)cnt, size_t(cnt) * 2};
                            vImage_Buffer d = {spec + size_t(c) * nt + (lo - tf0), 1, (vImagePixelCount)cnt, size_t(cnt) * 4};
                            vImageConvert_Planar16FtoPlanarF(&s, &d, kvImageNoFlags);
                        }
                    }
                    int n = bins * nt;
                    vvexpf(mag, spec, &n);
                    vvsinf(phase, spec + n, &n);
                    vvsincosf(sinP, cosP, phase, &n);
                    vDSP_vmul(mag, 1, cosP, 1, coef, 1, vDSP_Length(n));
                    vDSP_vmul(mag, 1, sinP, 1, coef + n, 1, vDSP_Length(n));

                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nfft, nt, 2 * bins, 1.0f, basis, 2 * bins, coef, nt, 0.0f, frameSamples, nt);

                    const int uMin = tf0 * hop;
                    const int uMax = (tf1 - 1) * hop + nfft;
                    if (uMin >= ownLo && uMax <= ownHi && uMin >= pad && uMax <= outSamples + pad) {
                        for (int i = 0; i < nfft; ++i) {
                            float* dst = out_audio + (tf0 * hop + i - pad);
                            vDSP_vadd(dst, hop, frameSamples + size_t(i) * nt, 1, dst, hop, vDSP_Length(nt));
                        }
                    } else {
                        for (int i = 0; i < nfft; ++i) {
                            const float* src = frameSamples + size_t(i) * nt;
                            for (int k = 0; k < nt; ++k) {
                                int uu = (tf0 + k) * hop + i;
                                float val = src[k];
                                if (uu >= ownLo && uu < ownHi) {
                                    int oi = uu - pad;
                                    if (oi >= 0 && oi < outSamples) out_audio[oi] += val;
                                } else if (pIdx > 0 && uu >= f0 * hop && uu < f0 * hop + 15) {
                                    headPtr[pIdx][uu - f0 * hop] += val;
                                } else if (pIdx + 1 < parts && uu >= f1 * hop && uu < f1 * hop + 15) {
                                    tailPtr[pIdx][uu - f1 * hop] += val;
                                }
                            }
                        }
                    }
                }
            };

            if (parts == 1) {
                doPart(0);
            } else {
                dispatch_apply(parts, qGlob, doPart);
                for (int pIdx = 0; pIdx + 1 < parts; ++pIdx) {
                    int seamU0 = std::min(frames, (pIdx + 1) * per) * hop;
                    for (int s = 0; s < 15; ++s) {
                        int oi = seamU0 + s - pad;
                        if (oi >= 0 && oi < outSamples) {
                            out_audio[oi] = tailSeams[pIdx][s] + headSeams[pIdx + 1][s];
                        }
                    }
                }
            }
        };

        if (n_items == 1) {
            runIstftOne(0, 4);
        } else {
            auto* runIstftPtr = &runIstftOne;
            dispatch_apply(n_items, qGlob, ^(size_t u) {
                (*runIstftPtr)(int(u), 1);
            });
        }

        if (prof) {
            const auto tEnd = std::chrono::steady_clock::now();
            gAneProf.calls.fetch_add(1, std::memory_order_relaxed);
            gAneProf.ns_fold.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tRun0 - tStart).count(), std::memory_order_relaxed);
            gAneProf.ns_run.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tIstft0 - tRun0).count(), std::memory_order_relaxed);
            gAneProf.ns_istft.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tEnd - tIstft0).count(), std::memory_order_relaxed);
        }
        return 0;
    }
}

int ane_bucket_synthesize(AneBucket* b, const float* xpre_nlc, int valid_xpre,
                          const float* har_nlc, int har_frames, const float* style128,
                          float* out_audio, char** err_out) {
    if (!b) {
        if (err_out) *err_out = dupErr("null bucket");
        return -1;
    }
    AnePackedItem single;
    single.xpre_nlc = xpre_nlc;
    single.valid_xpre = valid_xpre;
    single.har_nlc = har_nlc;
    single.har_frames = har_frames;
    single.style128 = style128;
    single.out_audio = out_audio;
    single.row_start = 0;
    single.row_count = b->rows;
    return ane_bucket_synthesize_packed(b, &single, 1, err_out);
}

} // extern "C"
