//! Pure-Rust cross-browser & mobile CPU fallback inference engine (`CpuModel` / `CpuSession`).
//!
//! Designed for environments where WebGPU is unavailable or disabled (older iOS/Safari,
//! Firefox without WebGPU, restricted mobile WebViews, headless servers) or when the caller
//! explicitly requests `backend: "cpu"`.
//!
//! Optimizations:
//! - Explicit **WASM SIMD128** (`f32x4`) 4x-unrolled dot products on `wasm32` (`+simd128`).
//! - 256 KiB `f16 -> f32` lookup table (single L2 hit per half-float, zero bit-twiddling).
//! - Direct `Q4F32` (MLC 4-bit) quantized dot products with group-scale hoisting (4x–8x less RAM & bandwidth on mobile!).
//! - Multi-core `std::thread::scope` row-parallel matvec on native targets (zero extra crate deps).
//! - Zero-allocation decode loop using persistent scratch buffers inside `CpuSession`.

use std::collections::HashMap;
use std::sync::OnceLock;

use half::f16;
use serde::Deserialize;

use crate::error::{MelatoninError, Result};
use crate::fast::FastGenerateOptions;
use crate::hooks::LogitsMode;
use crate::model::ModelInfo;
use crate::ops::interp::{SampleParams, SampleResult, murmur3_f32};
use crate::ops::norm::RmsNormMode;
use crate::tensor::WeightDtype;
use crate::weights::{WeightSource, decode_raw_f16_packed, decode_raw_f32};

// =============================================================================
// Fast f16 -> f32 LUT & SIMD128 / auto-vectorized dot products
// =============================================================================

fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = vec![0.0f32; 65536].into_boxed_slice();
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = f16::from_bits(i as u16).to_f32();
        }
        arr.try_into().expect("65536 entries")
    })
}

#[inline(always)]
fn dot_f32(x: &[f32], w: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), w.len());
    let n = x.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, v128_load};
        let mut a0 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a1 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a2 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a3 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut i = 0usize;
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        unsafe {
            while i + 16 <= n {
                a0 = f32x4_add(
                    a0,
                    f32x4_mul(
                        v128_load(xp.add(i) as *const _),
                        v128_load(wp.add(i) as *const _),
                    ),
                );
                a1 = f32x4_add(
                    a1,
                    f32x4_mul(
                        v128_load(xp.add(i + 4) as *const _),
                        v128_load(wp.add(i + 4) as *const _),
                    ),
                );
                a2 = f32x4_add(
                    a2,
                    f32x4_mul(
                        v128_load(xp.add(i + 8) as *const _),
                        v128_load(wp.add(i + 8) as *const _),
                    ),
                );
                a3 = f32x4_add(
                    a3,
                    f32x4_mul(
                        v128_load(xp.add(i + 12) as *const _),
                        v128_load(wp.add(i + 12) as *const _),
                    ),
                );
                i += 16;
            }
            while i + 4 <= n {
                a0 = f32x4_add(
                    a0,
                    f32x4_mul(
                        v128_load(xp.add(i) as *const _),
                        v128_load(wp.add(i) as *const _),
                    ),
                );
                i += 4;
            }
        }
        let s = f32x4_add(f32x4_add(a0, a1), f32x4_add(a2, a3));
        let mut sum = f32x4_extract_lane::<0>(s)
            + f32x4_extract_lane::<1>(s)
            + f32x4_extract_lane::<2>(s)
            + f32x4_extract_lane::<3>(s);
        while i < n {
            sum += x[i] * w[i];
            i += 1;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut i = 0usize;
        while i + 4 <= n {
            a0 += x[i] * w[i];
            a1 += x[i + 1] * w[i + 1];
            a2 += x[i + 2] * w[i + 2];
            a3 += x[i + 3] * w[i + 3];
            i += 4;
        }
        let mut sum = (a0 + a1) + (a2 + a3);
        while i < n {
            sum += x[i] * w[i];
            i += 1;
        }
        sum
    }
}

#[inline(always)]
fn dot_f16_packed(x: &[f32], w_packed: &[u32], lut: &[f32; 65536]) -> f32 {
    let n = x.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, v128_load};
        let mut a0 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a1 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut i = 0usize;
        let mut wi = 0usize;
        let xp = x.as_ptr();
        unsafe {
            while i + 8 <= n {
                let p0 = *w_packed.get_unchecked(wi);
                let p1 = *w_packed.get_unchecked(wi + 1);
                let p2 = *w_packed.get_unchecked(wi + 2);
                let p3 = *w_packed.get_unchecked(wi + 3);
                let wv0 = f32x4(
                    *lut.get_unchecked((p0 & 0xFFFF) as usize),
                    *lut.get_unchecked((p0 >> 16) as usize),
                    *lut.get_unchecked((p1 & 0xFFFF) as usize),
                    *lut.get_unchecked((p1 >> 16) as usize),
                );
                let wv1 = f32x4(
                    *lut.get_unchecked((p2 & 0xFFFF) as usize),
                    *lut.get_unchecked((p2 >> 16) as usize),
                    *lut.get_unchecked((p3 & 0xFFFF) as usize),
                    *lut.get_unchecked((p3 >> 16) as usize),
                );
                a0 = f32x4_add(a0, f32x4_mul(v128_load(xp.add(i) as *const _), wv0));
                a1 = f32x4_add(a1, f32x4_mul(v128_load(xp.add(i + 4) as *const _), wv1));
                i += 8;
                wi += 4;
            }
        }
        let s = f32x4_add(a0, a1);
        let mut sum = f32x4_extract_lane::<0>(s)
            + f32x4_extract_lane::<1>(s)
            + f32x4_extract_lane::<2>(s)
            + f32x4_extract_lane::<3>(s);
        while i + 2 <= n {
            let p = w_packed[wi];
            sum += x[i] * lut[(p & 0xFFFF) as usize] + x[i + 1] * lut[(p >> 16) as usize];
            i += 2;
            wi += 1;
        }
        if i < n {
            sum += x[i] * lut[(w_packed[wi] & 0xFFFF) as usize];
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut i = 0usize;
        let mut wi = 0usize;
        while i + 8 <= n {
            let p0 = w_packed[wi];
            let p1 = w_packed[wi + 1];
            let p2 = w_packed[wi + 2];
            let p3 = w_packed[wi + 3];
            a0 += x[i] * lut[(p0 & 0xFFFF) as usize] + x[i + 1] * lut[(p0 >> 16) as usize];
            a1 += x[i + 2] * lut[(p1 & 0xFFFF) as usize] + x[i + 3] * lut[(p1 >> 16) as usize];
            a2 += x[i + 4] * lut[(p2 & 0xFFFF) as usize] + x[i + 5] * lut[(p2 >> 16) as usize];
            a3 += x[i + 6] * lut[(p3 & 0xFFFF) as usize] + x[i + 7] * lut[(p3 >> 16) as usize];
            i += 8;
            wi += 4;
        }
        let mut sum = (a0 + a1) + (a2 + a3);
        while i + 2 <= n {
            let p = w_packed[wi];
            sum += x[i] * lut[(p & 0xFFFF) as usize] + x[i + 1] * lut[(p >> 16) as usize];
            i += 2;
            wi += 1;
        }
        if i < n {
            sum += x[i] * lut[(w_packed[wi] & 0xFFFF) as usize];
        }
        sum
    }
}

#[inline(always)]
fn dot_f32_4rows(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    let n = x.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, v128_load};
        let mut a0 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a1 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a2 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a3 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut i = 0usize;
        let xp = x.as_ptr();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        unsafe {
            while i + 4 <= n {
                let xv = v128_load(xp.add(i) as *const _);
                a0 = f32x4_add(a0, f32x4_mul(xv, v128_load(p0.add(i) as *const _)));
                a1 = f32x4_add(a1, f32x4_mul(xv, v128_load(p1.add(i) as *const _)));
                a2 = f32x4_add(a2, f32x4_mul(xv, v128_load(p2.add(i) as *const _)));
                a3 = f32x4_add(a3, f32x4_mul(xv, v128_load(p3.add(i) as *const _)));
                i += 4;
            }
        }
        let mut s0 = f32x4_extract_lane::<0>(a0)
            + f32x4_extract_lane::<1>(a0)
            + f32x4_extract_lane::<2>(a0)
            + f32x4_extract_lane::<3>(a0);
        let mut s1 = f32x4_extract_lane::<0>(a1)
            + f32x4_extract_lane::<1>(a1)
            + f32x4_extract_lane::<2>(a1)
            + f32x4_extract_lane::<3>(a1);
        let mut s2 = f32x4_extract_lane::<0>(a2)
            + f32x4_extract_lane::<1>(a2)
            + f32x4_extract_lane::<2>(a2)
            + f32x4_extract_lane::<3>(a2);
        let mut s3 = f32x4_extract_lane::<0>(a3)
            + f32x4_extract_lane::<1>(a3)
            + f32x4_extract_lane::<2>(a3)
            + f32x4_extract_lane::<3>(a3);
        while i < n {
            let xv = x[i];
            s0 += xv * w0[i];
            s1 += xv * w1[i];
            s2 += xv * w2[i];
            s3 += xv * w3[i];
            i += 1;
        }
        [s0, s1, s2, s3]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut a0 = [0.0f32; 4];
        let mut a1 = [0.0f32; 4];
        let mut a2 = [0.0f32; 4];
        let mut a3 = [0.0f32; 4];
        let mut i = 0usize;
        while i + 4 <= n {
            let x0 = x[i];
            let x1 = x[i + 1];
            let x2 = x[i + 2];
            let x3 = x[i + 3];
            a0[0] += x0 * w0[i];
            a0[1] += x1 * w0[i + 1];
            a0[2] += x2 * w0[i + 2];
            a0[3] += x3 * w0[i + 3];
            a1[0] += x0 * w1[i];
            a1[1] += x1 * w1[i + 1];
            a1[2] += x2 * w1[i + 2];
            a1[3] += x3 * w1[i + 3];
            a2[0] += x0 * w2[i];
            a2[1] += x1 * w2[i + 1];
            a2[2] += x2 * w2[i + 2];
            a2[3] += x3 * w2[i + 3];
            a3[0] += x0 * w3[i];
            a3[1] += x1 * w3[i + 1];
            a3[2] += x2 * w3[i + 2];
            a3[3] += x3 * w3[i + 3];
            i += 4;
        }
        let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
        let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
        let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
        let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
        while i < n {
            let xv = x[i];
            s0 += xv * w0[i];
            s1 += xv * w1[i];
            s2 += xv * w2[i];
            s3 += xv * w3[i];
            i += 1;
        }
        [s0, s1, s2, s3]
    }
}

#[inline(always)]
fn dot_f16_packed_4rows(
    x: &[f32],
    w0: &[u32],
    w1: &[u32],
    w2: &[u32],
    w3: &[u32],
    lut: &[f32; 65536],
) -> [f32; 4] {
    let n = x.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, v128_load};
        let mut a0 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a1 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a2 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut a3 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut i = 0usize;
        let mut wi = 0usize;
        let xp = x.as_ptr();
        unsafe {
            while i + 4 <= n {
                let xv = v128_load(xp.add(i) as *const _);
                let q0a = *w0.get_unchecked(wi);
                let q0b = *w0.get_unchecked(wi + 1);
                let q1a = *w1.get_unchecked(wi);
                let q1b = *w1.get_unchecked(wi + 1);
                let q2a = *w2.get_unchecked(wi);
                let q2b = *w2.get_unchecked(wi + 1);
                let q3a = *w3.get_unchecked(wi);
                let q3b = *w3.get_unchecked(wi + 1);
                a0 = f32x4_add(
                    a0,
                    f32x4_mul(
                        xv,
                        f32x4(
                            *lut.get_unchecked((q0a & 0xFFFF) as usize),
                            *lut.get_unchecked((q0a >> 16) as usize),
                            *lut.get_unchecked((q0b & 0xFFFF) as usize),
                            *lut.get_unchecked((q0b >> 16) as usize),
                        ),
                    ),
                );
                a1 = f32x4_add(
                    a1,
                    f32x4_mul(
                        xv,
                        f32x4(
                            *lut.get_unchecked((q1a & 0xFFFF) as usize),
                            *lut.get_unchecked((q1a >> 16) as usize),
                            *lut.get_unchecked((q1b & 0xFFFF) as usize),
                            *lut.get_unchecked((q1b >> 16) as usize),
                        ),
                    ),
                );
                a2 = f32x4_add(
                    a2,
                    f32x4_mul(
                        xv,
                        f32x4(
                            *lut.get_unchecked((q2a & 0xFFFF) as usize),
                            *lut.get_unchecked((q2a >> 16) as usize),
                            *lut.get_unchecked((q2b & 0xFFFF) as usize),
                            *lut.get_unchecked((q2b >> 16) as usize),
                        ),
                    ),
                );
                a3 = f32x4_add(
                    a3,
                    f32x4_mul(
                        xv,
                        f32x4(
                            *lut.get_unchecked((q3a & 0xFFFF) as usize),
                            *lut.get_unchecked((q3a >> 16) as usize),
                            *lut.get_unchecked((q3b & 0xFFFF) as usize),
                            *lut.get_unchecked((q3b >> 16) as usize),
                        ),
                    ),
                );
                i += 4;
                wi += 2;
            }
        }
        let mut s0 = f32x4_extract_lane::<0>(a0)
            + f32x4_extract_lane::<1>(a0)
            + f32x4_extract_lane::<2>(a0)
            + f32x4_extract_lane::<3>(a0);
        let mut s1 = f32x4_extract_lane::<0>(a1)
            + f32x4_extract_lane::<1>(a1)
            + f32x4_extract_lane::<2>(a1)
            + f32x4_extract_lane::<3>(a1);
        let mut s2 = f32x4_extract_lane::<0>(a2)
            + f32x4_extract_lane::<1>(a2)
            + f32x4_extract_lane::<2>(a2)
            + f32x4_extract_lane::<3>(a2);
        let mut s3 = f32x4_extract_lane::<0>(a3)
            + f32x4_extract_lane::<1>(a3)
            + f32x4_extract_lane::<2>(a3)
            + f32x4_extract_lane::<3>(a3);
        while i + 2 <= n {
            let x0 = x[i];
            let x1 = x[i + 1];
            let p0 = w0[wi];
            let p1 = w1[wi];
            let p2 = w2[wi];
            let p3 = w3[wi];
            s0 += x0 * lut[(p0 & 0xFFFF) as usize] + x1 * lut[(p0 >> 16) as usize];
            s1 += x0 * lut[(p1 & 0xFFFF) as usize] + x1 * lut[(p1 >> 16) as usize];
            s2 += x0 * lut[(p2 & 0xFFFF) as usize] + x1 * lut[(p2 >> 16) as usize];
            s3 += x0 * lut[(p3 & 0xFFFF) as usize] + x1 * lut[(p3 >> 16) as usize];
            i += 2;
            wi += 1;
        }
        if i < n {
            let xv = x[i];
            s0 += xv * lut[(w0[wi] & 0xFFFF) as usize];
            s1 += xv * lut[(w1[wi] & 0xFFFF) as usize];
            s2 += xv * lut[(w2[wi] & 0xFFFF) as usize];
            s3 += xv * lut[(w3[wi] & 0xFFFF) as usize];
        }
        [s0, s1, s2, s3]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut a0 = [0.0f32; 4];
        let mut a1 = [0.0f32; 4];
        let mut a2 = [0.0f32; 4];
        let mut a3 = [0.0f32; 4];
        let mut i = 0usize;
        let mut wi = 0usize;
        while i + 4 <= n {
            let x0 = x[i];
            let x1 = x[i + 1];
            let x2 = x[i + 2];
            let x3 = x[i + 3];
            let q0a = w0[wi];
            let q0b = w0[wi + 1];
            let q1a = w1[wi];
            let q1b = w1[wi + 1];
            let q2a = w2[wi];
            let q2b = w2[wi + 1];
            let q3a = w3[wi];
            let q3b = w3[wi + 1];
            a0[0] += x0 * lut[(q0a & 0xFFFF) as usize];
            a0[1] += x1 * lut[(q0a >> 16) as usize];
            a0[2] += x2 * lut[(q0b & 0xFFFF) as usize];
            a0[3] += x3 * lut[(q0b >> 16) as usize];
            a1[0] += x0 * lut[(q1a & 0xFFFF) as usize];
            a1[1] += x1 * lut[(q1a >> 16) as usize];
            a1[2] += x2 * lut[(q1b & 0xFFFF) as usize];
            a1[3] += x3 * lut[(q1b >> 16) as usize];
            a2[0] += x0 * lut[(q2a & 0xFFFF) as usize];
            a2[1] += x1 * lut[(q2a >> 16) as usize];
            a2[2] += x2 * lut[(q2b & 0xFFFF) as usize];
            a2[3] += x3 * lut[(q2b >> 16) as usize];
            a3[0] += x0 * lut[(q3a & 0xFFFF) as usize];
            a3[1] += x1 * lut[(q3a >> 16) as usize];
            a3[2] += x2 * lut[(q3b & 0xFFFF) as usize];
            a3[3] += x3 * lut[(q3b >> 16) as usize];
            i += 4;
            wi += 2;
        }
        let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
        let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
        let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
        let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
        while i + 2 <= n {
            let x0 = x[i];
            let x1 = x[i + 1];
            let p0 = w0[wi];
            let p1 = w1[wi];
            let p2 = w2[wi];
            let p3 = w3[wi];
            s0 += x0 * lut[(p0 & 0xFFFF) as usize] + x1 * lut[(p0 >> 16) as usize];
            s1 += x0 * lut[(p1 & 0xFFFF) as usize] + x1 * lut[(p1 >> 16) as usize];
            s2 += x0 * lut[(p2 & 0xFFFF) as usize] + x1 * lut[(p2 >> 16) as usize];
            s3 += x0 * lut[(p3 & 0xFFFF) as usize] + x1 * lut[(p3 >> 16) as usize];
            i += 2;
            wi += 1;
        }
        if i < n {
            let xv = x[i];
            s0 += xv * lut[(w0[wi] & 0xFFFF) as usize];
            s1 += xv * lut[(w1[wi] & 0xFFFF) as usize];
            s2 += xv * lut[(w2[wi] & 0xFFFF) as usize];
            s3 += xv * lut[(w3[wi] & 0xFFFF) as usize];
        }
        [s0, s1, s2, s3]
    }
}

const Q4_NIB: [f32; 16] = [
    -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
];

#[inline(always)]
fn dot_q4f32(x: &[f32], words: &[u32], scales: &[f32]) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            f32x4, f32x4_add, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_mul, f32x4_splat,
            f32x4_sub, i32x4, v128_load,
        };
        let seven = f32x4_splat(7.0);
        let mut total_v = f32x4(0.0, 0.0, 0.0, 0.0);
        let xp = x.as_ptr();
        unsafe {
            for (g, &scale) in scales.iter().enumerate() {
                let xb = g * 32;
                let wb = g * 4;
                let mut gsum = f32x4(0.0, 0.0, 0.0, 0.0);
                for j in 0..4 {
                    let w = *words.get_unchecked(wb + j);
                    let base = xb + j * 8;
                    let q0 = f32x4_sub(
                        f32x4_convert_i32x4(i32x4(
                            (w & 15) as i32,
                            ((w >> 4) & 15) as i32,
                            ((w >> 8) & 15) as i32,
                            ((w >> 12) & 15) as i32,
                        )),
                        seven,
                    );
                    let q1 = f32x4_sub(
                        f32x4_convert_i32x4(i32x4(
                            ((w >> 16) & 15) as i32,
                            ((w >> 20) & 15) as i32,
                            ((w >> 24) & 15) as i32,
                            ((w >> 28) & 15) as i32,
                        )),
                        seven,
                    );
                    gsum = f32x4_add(gsum, f32x4_mul(v128_load(xp.add(base) as *const _), q0));
                    gsum = f32x4_add(gsum, f32x4_mul(v128_load(xp.add(base + 4) as *const _), q1));
                }
                total_v = f32x4_add(total_v, f32x4_mul(gsum, f32x4_splat(scale)));
            }
        }
        f32x4_extract_lane::<0>(total_v)
            + f32x4_extract_lane::<1>(total_v)
            + f32x4_extract_lane::<2>(total_v)
            + f32x4_extract_lane::<3>(total_v)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut total = 0.0f32;
        for (g, &scale) in scales.iter().enumerate() {
            let xb = g * 32;
            let wb = g * 4;
            let mut gsum = 0.0f32;
            for j in 0..4 {
                let w = words[wb + j];
                let base = xb + j * 8;
                gsum += x[base] * Q4_NIB[(w & 15) as usize]
                    + x[base + 1] * Q4_NIB[((w >> 4) & 15) as usize]
                    + x[base + 2] * Q4_NIB[((w >> 8) & 15) as usize]
                    + x[base + 3] * Q4_NIB[((w >> 12) & 15) as usize]
                    + x[base + 4] * Q4_NIB[((w >> 16) & 15) as usize]
                    + x[base + 5] * Q4_NIB[((w >> 20) & 15) as usize]
                    + x[base + 6] * Q4_NIB[((w >> 24) & 15) as usize]
                    + x[base + 7] * Q4_NIB[((w >> 28) & 15) as usize];
            }
            total += gsum * scale;
        }
        total
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dot_q4f32_4rows(
    x: &[f32],
    w0: &[u32],
    s0: &[f32],
    w1: &[u32],
    s1: &[f32],
    w2: &[u32],
    s2: &[f32],
    w3: &[u32],
    s3: &[f32],
) -> [f32; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            f32x4, f32x4_add, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_mul, f32x4_splat,
            f32x4_sub, i32x4, v128_load,
        };
        let seven = f32x4_splat(7.0);
        let mut t0 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut t1 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut t2 = f32x4(0.0, 0.0, 0.0, 0.0);
        let mut t3 = f32x4(0.0, 0.0, 0.0, 0.0);
        let xp = x.as_ptr();
        let n_groups = s0.len();
        unsafe {
            for g in 0..n_groups {
                let xb = g * 32;
                let wb = g * 4;
                let mut g0 = f32x4(0.0, 0.0, 0.0, 0.0);
                let mut g1 = f32x4(0.0, 0.0, 0.0, 0.0);
                let mut g2 = f32x4(0.0, 0.0, 0.0, 0.0);
                let mut g3 = f32x4(0.0, 0.0, 0.0, 0.0);
                for j in 0..4 {
                    let base = xb + j * 8;
                    let xv0 = v128_load(xp.add(base) as *const _);
                    let xv1 = v128_load(xp.add(base + 4) as *const _);
                    let u0 = *w0.get_unchecked(wb + j);
                    let u1 = *w1.get_unchecked(wb + j);
                    let u2 = *w2.get_unchecked(wb + j);
                    let u3 = *w3.get_unchecked(wb + j);
                    macro_rules! acc_q4 {
                        ($g:ident, $u:ident) => {
                            let q0 = f32x4_sub(
                                f32x4_convert_i32x4(i32x4(
                                    ($u & 15) as i32,
                                    (($u >> 4) & 15) as i32,
                                    (($u >> 8) & 15) as i32,
                                    (($u >> 12) & 15) as i32,
                                )),
                                seven,
                            );
                            let q1 = f32x4_sub(
                                f32x4_convert_i32x4(i32x4(
                                    (($u >> 16) & 15) as i32,
                                    (($u >> 20) & 15) as i32,
                                    (($u >> 24) & 15) as i32,
                                    (($u >> 28) & 15) as i32,
                                )),
                                seven,
                            );
                            $g = f32x4_add($g, f32x4_mul(xv0, q0));
                            $g = f32x4_add($g, f32x4_mul(xv1, q1));
                        };
                    }
                    acc_q4!(g0, u0);
                    acc_q4!(g1, u1);
                    acc_q4!(g2, u2);
                    acc_q4!(g3, u3);
                }
                t0 = f32x4_add(t0, f32x4_mul(g0, f32x4_splat(*s0.get_unchecked(g))));
                t1 = f32x4_add(t1, f32x4_mul(g1, f32x4_splat(*s1.get_unchecked(g))));
                t2 = f32x4_add(t2, f32x4_mul(g2, f32x4_splat(*s2.get_unchecked(g))));
                t3 = f32x4_add(t3, f32x4_mul(g3, f32x4_splat(*s3.get_unchecked(g))));
            }
        }
        [
            f32x4_extract_lane::<0>(t0)
                + f32x4_extract_lane::<1>(t0)
                + f32x4_extract_lane::<2>(t0)
                + f32x4_extract_lane::<3>(t0),
            f32x4_extract_lane::<0>(t1)
                + f32x4_extract_lane::<1>(t1)
                + f32x4_extract_lane::<2>(t1)
                + f32x4_extract_lane::<3>(t1),
            f32x4_extract_lane::<0>(t2)
                + f32x4_extract_lane::<1>(t2)
                + f32x4_extract_lane::<2>(t2)
                + f32x4_extract_lane::<3>(t2),
            f32x4_extract_lane::<0>(t3)
                + f32x4_extract_lane::<1>(t3)
                + f32x4_extract_lane::<2>(t3)
                + f32x4_extract_lane::<3>(t3),
        ]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut t0 = 0.0f32;
        let mut t1 = 0.0f32;
        let mut t2 = 0.0f32;
        let mut t3 = 0.0f32;
        for g in 0..s0.len() {
            let xb = g * 32;
            let wb = g * 4;
            let mut g0 = 0.0f32;
            let mut g1 = 0.0f32;
            let mut g2 = 0.0f32;
            let mut g3 = 0.0f32;
            for j in 0..4 {
                let base = xb + j * 8;
                let x0 = x[base];
                let x1 = x[base + 1];
                let x2 = x[base + 2];
                let x3 = x[base + 3];
                let x4 = x[base + 4];
                let x5 = x[base + 5];
                let x6 = x[base + 6];
                let x7 = x[base + 7];
                macro_rules! dot8 {
                    ($u:expr) => {{
                        let u = $u;
                        x0 * Q4_NIB[(u & 15) as usize]
                            + x1 * Q4_NIB[((u >> 4) & 15) as usize]
                            + x2 * Q4_NIB[((u >> 8) & 15) as usize]
                            + x3 * Q4_NIB[((u >> 12) & 15) as usize]
                            + x4 * Q4_NIB[((u >> 16) & 15) as usize]
                            + x5 * Q4_NIB[((u >> 20) & 15) as usize]
                            + x6 * Q4_NIB[((u >> 24) & 15) as usize]
                            + x7 * Q4_NIB[((u >> 28) & 15) as usize]
                    }};
                }
                g0 += dot8!(w0[wb + j]);
                g1 += dot8!(w1[wb + j]);
                g2 += dot8!(w2[wb + j]);
                g3 += dot8!(w3[wb + j]);
            }
            t0 += g0 * s0[g];
            t1 += g1 * s1[g];
            t2 += g2 * s2[g];
            t3 += g3 * s3[g];
        }
        [t0, t1, t2, t3]
    }
}

/// Compute `out[t] = dot(xs[t], w_row)` for `1 <= b <= 8` tokens while reading `w_row` ONCE!
#[inline(always)]
fn dot_f32_row_batch(xs: &[f32], cols: usize, b: usize, w: &[f32], out_b: &mut [f32; 8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, v128_load};
        let mut acc = [f32x4(0.0, 0.0, 0.0, 0.0); 8];
        let mut i = 0usize;
        let wp = w.as_ptr();
        let xp = xs.as_ptr();
        unsafe {
            while i + 4 <= cols {
                let wv = v128_load(wp.add(i) as *const _);
                for (t, a) in acc.iter_mut().enumerate().take(b) {
                    *a = f32x4_add(
                        *a,
                        f32x4_mul(wv, v128_load(xp.add(t * cols + i) as *const _)),
                    );
                }
                i += 4;
            }
        }
        for t in 0..b {
            let a = acc[t];
            let mut s = f32x4_extract_lane::<0>(a)
                + f32x4_extract_lane::<1>(a)
                + f32x4_extract_lane::<2>(a)
                + f32x4_extract_lane::<3>(a);
            let mut j = i;
            let base = t * cols;
            while j < cols {
                s += xs[base + j] * w[j];
                j += 1;
            }
            out_b[t] = s;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut acc = [[0.0f32; 4]; 8];
        let mut i = 0usize;
        while i + 4 <= cols {
            let w0 = w[i];
            let w1 = w[i + 1];
            let w2 = w[i + 2];
            let w3 = w[i + 3];
            for (t, a) in acc.iter_mut().enumerate().take(b) {
                let base = t * cols + i;
                a[0] += xs[base] * w0;
                a[1] += xs[base + 1] * w1;
                a[2] += xs[base + 2] * w2;
                a[3] += xs[base + 3] * w3;
            }
            i += 4;
        }
        for t in 0..b {
            let mut s = (acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3]);
            let mut j = i;
            let base = t * cols;
            while j < cols {
                s += xs[base + j] * w[j];
                j += 1;
            }
            out_b[t] = s;
        }
    }
}

/// Compute `out[t] = dot(xs[t], w_f16_row)` for `1 <= b <= 8` tokens, unpacking each f16 ONCE!
#[inline(always)]
fn dot_f16_row_batch(
    xs: &[f32],
    cols: usize,
    b: usize,
    w_packed: &[u32],
    lut: &[f32; 65536],
    out_b: &mut [f32; 8],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, v128_load};
        let mut acc = [f32x4(0.0, 0.0, 0.0, 0.0); 8];
        let mut i = 0usize;
        let mut wi = 0usize;
        let xp = xs.as_ptr();
        unsafe {
            while i + 4 <= cols {
                let p0 = *w_packed.get_unchecked(wi);
                let p1 = *w_packed.get_unchecked(wi + 1);
                let wv = f32x4(
                    *lut.get_unchecked((p0 & 0xFFFF) as usize),
                    *lut.get_unchecked((p0 >> 16) as usize),
                    *lut.get_unchecked((p1 & 0xFFFF) as usize),
                    *lut.get_unchecked((p1 >> 16) as usize),
                );
                for (t, a) in acc.iter_mut().enumerate().take(b) {
                    *a = f32x4_add(
                        *a,
                        f32x4_mul(wv, v128_load(xp.add(t * cols + i) as *const _)),
                    );
                }
                i += 4;
                wi += 2;
            }
        }
        for t in 0..b {
            let a = acc[t];
            out_b[t] = f32x4_extract_lane::<0>(a)
                + f32x4_extract_lane::<1>(a)
                + f32x4_extract_lane::<2>(a)
                + f32x4_extract_lane::<3>(a);
        }
        while i + 2 <= cols {
            let p = w_packed[wi];
            let w0 = lut[(p & 0xFFFF) as usize];
            let w1 = lut[(p >> 16) as usize];
            for (t, dst) in out_b.iter_mut().enumerate().take(b) {
                let base = t * cols + i;
                *dst += xs[base] * w0 + xs[base + 1] * w1;
            }
            i += 2;
            wi += 1;
        }
        if i < cols {
            let w0 = lut[(w_packed[wi] & 0xFFFF) as usize];
            for (t, dst) in out_b.iter_mut().enumerate().take(b) {
                *dst += xs[t * cols + i] * w0;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut acc = [[0.0f32; 4]; 8];
        let mut i = 0usize;
        let mut wi = 0usize;
        while i + 4 <= cols {
            let p0 = w_packed[wi];
            let p1 = w_packed[wi + 1];
            let w0 = lut[(p0 & 0xFFFF) as usize];
            let w1 = lut[(p0 >> 16) as usize];
            let w2 = lut[(p1 & 0xFFFF) as usize];
            let w3 = lut[(p1 >> 16) as usize];
            for (t, a) in acc.iter_mut().enumerate().take(b) {
                let base = t * cols + i;
                a[0] += xs[base] * w0;
                a[1] += xs[base + 1] * w1;
                a[2] += xs[base + 2] * w2;
                a[3] += xs[base + 3] * w3;
            }
            i += 4;
            wi += 2;
        }
        for t in 0..b {
            out_b[t] = (acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3]);
        }
        while i + 2 <= cols {
            let p = w_packed[wi];
            let w0 = lut[(p & 0xFFFF) as usize];
            let w1 = lut[(p >> 16) as usize];
            for (t, dst) in out_b.iter_mut().enumerate().take(b) {
                let base = t * cols + i;
                *dst += xs[base] * w0 + xs[base + 1] * w1;
            }
            i += 2;
            wi += 1;
        }
        if i < cols {
            let w0 = lut[(w_packed[wi] & 0xFFFF) as usize];
            for (t, dst) in out_b.iter_mut().enumerate().take(b) {
                *dst += xs[t * cols + i] * w0;
            }
        }
    }
}

/// Compute `out[t] = dot(xs[t], w_q4_row)` for `1 <= b <= 8` tokens, dequantizing each group ONCE!
#[inline(always)]
fn dot_q4f32_row_batch(
    xs: &[f32],
    cols: usize,
    b: usize,
    words: &[u32],
    scales: &[f32],
    out_b: &mut [f32; 8],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            f32x4, f32x4_add, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_mul, f32x4_splat,
            f32x4_sub, i32x4, v128_load,
        };
        let seven = f32x4_splat(7.0);
        let mut tot = [f32x4(0.0, 0.0, 0.0, 0.0); 8];
        let xp = xs.as_ptr();
        unsafe {
            for (g, &scale) in scales.iter().enumerate() {
                let xb = g * 32;
                let wb = g * 4;
                let mut gsum = [f32x4(0.0, 0.0, 0.0, 0.0); 8];
                for j in 0..4 {
                    let w = *words.get_unchecked(wb + j);
                    let base = xb + j * 8;
                    let q0 = f32x4_sub(
                        f32x4_convert_i32x4(i32x4(
                            (w & 15) as i32,
                            ((w >> 4) & 15) as i32,
                            ((w >> 8) & 15) as i32,
                            ((w >> 12) & 15) as i32,
                        )),
                        seven,
                    );
                    let q1 = f32x4_sub(
                        f32x4_convert_i32x4(i32x4(
                            ((w >> 16) & 15) as i32,
                            ((w >> 20) & 15) as i32,
                            ((w >> 24) & 15) as i32,
                            ((w >> 28) & 15) as i32,
                        )),
                        seven,
                    );
                    for (t, gs) in gsum.iter_mut().enumerate().take(b) {
                        let p = xp.add(t * cols + base);
                        *gs = f32x4_add(*gs, f32x4_mul(v128_load(p as *const _), q0));
                        *gs = f32x4_add(*gs, f32x4_mul(v128_load(p.add(4) as *const _), q1));
                    }
                }
                let sv = f32x4_splat(scale);
                for t in 0..b {
                    tot[t] = f32x4_add(tot[t], f32x4_mul(gsum[t], sv));
                }
            }
        }
        for t in 0..b {
            let v = tot[t];
            out_b[t] = f32x4_extract_lane::<0>(v)
                + f32x4_extract_lane::<1>(v)
                + f32x4_extract_lane::<2>(v)
                + f32x4_extract_lane::<3>(v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut tot = [0.0f32; 8];
        for (g, &scale) in scales.iter().enumerate() {
            let xb = g * 32;
            let wb = g * 4;
            let mut gsum = [0.0f32; 8];
            for j in 0..4 {
                let w = words[wb + j];
                let base = xb + j * 8;
                let q0 = Q4_NIB[(w & 15) as usize];
                let q1 = Q4_NIB[((w >> 4) & 15) as usize];
                let q2 = Q4_NIB[((w >> 8) & 15) as usize];
                let q3 = Q4_NIB[((w >> 12) & 15) as usize];
                let q4 = Q4_NIB[((w >> 16) & 15) as usize];
                let q5 = Q4_NIB[((w >> 20) & 15) as usize];
                let q6 = Q4_NIB[((w >> 24) & 15) as usize];
                let q7 = Q4_NIB[((w >> 28) & 15) as usize];
                for (t, gs) in gsum.iter_mut().enumerate().take(b) {
                    let p = t * cols + base;
                    *gs += xs[p] * q0
                        + xs[p + 1] * q1
                        + xs[p + 2] * q2
                        + xs[p + 3] * q3
                        + xs[p + 4] * q4
                        + xs[p + 5] * q5
                        + xs[p + 6] * q6
                        + xs[p + 7] * q7;
                }
            }
            for t in 0..b {
                tot[t] += gsum[t] * scale;
            }
        }
        out_b[..b].copy_from_slice(&tot[..b]);
    }
}

// =============================================================================
// CPU matrix storage (F32, packed F16, or MLC Q4F32)
// =============================================================================

#[derive(Clone)]
enum CpuMatrixData {
    F32(Vec<f32>),
    F16Packed(Vec<u32>),
    Q4F32 { words: Vec<u32>, scales: Vec<f32> },
}

#[derive(Clone)]
pub(crate) struct CpuMatrix {
    rows: usize,
    cols: usize,
    data: CpuMatrixData,
}

impl CpuMatrix {
    fn byte_size(&self) -> u64 {
        match &self.data {
            CpuMatrixData::F32(v) => (v.len() * 4) as u64,
            CpuMatrixData::F16Packed(v) => (v.len() * 4) as u64,
            CpuMatrixData::Q4F32 { words, scales } => ((words.len() + scales.len()) * 4) as u64,
        }
    }

    fn embed_row(&self, row: usize, out: &mut [f32]) {
        debug_assert!(row < self.rows && out.len() == self.cols);
        match &self.data {
            CpuMatrixData::F32(v) => {
                out.copy_from_slice(&v[row * self.cols..(row + 1) * self.cols]);
            }
            CpuMatrixData::F16Packed(v) => {
                let lut = f16_lut();
                let k_p = self.cols.div_ceil(2);
                let slice = &v[row * k_p..(row + 1) * k_p];
                for j in 0..k_p {
                    let w = slice[j];
                    out[j * 2] = lut[(w & 0xFFFF) as usize];
                    if j * 2 + 1 < self.cols {
                        out[j * 2 + 1] = lut[(w >> 16) as usize];
                    }
                }
            }
            CpuMatrixData::Q4F32 { words, scales } => {
                let k_w = self.cols / 8;
                let k_g = self.cols / 32;
                let w_row = &words[row * k_w..(row + 1) * k_w];
                let s_row = &scales[row * k_g..(row + 1) * k_g];
                for g in 0..k_g {
                    let sc = s_row[g];
                    for j in 0..4 {
                        let word = w_row[g * 4 + j];
                        let base = g * 32 + j * 8;
                        for b in 0..8 {
                            let nib = ((word >> (b * 4)) & 15) as usize;
                            out[base + b] = Q4_NIB[nib] * sc;
                        }
                    }
                }
            }
        }
    }

    /// Compute `out[r] = dot(x, W[r, :]) (+ bias[r])` for `x[cols]` -> `out[rows]`.
    /// Uses 4-row-at-a-time SIMD128 / auto-vectorized kernels to load `x` once per 4 output rows!
    fn matvec(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        #[cfg(not(target_arch = "wasm32"))]
        let rows = self.rows;
        let cols = self.cols;
        let lut = f16_lut();

        let compute_chunk = |row_start: usize, out_slice: &mut [f32]| match &self.data {
            CpuMatrixData::F32(v) => {
                let len = out_slice.len();
                let mut i = 0usize;
                while i + 4 <= len {
                    let r = row_start + i;
                    let mut vals = dot_f32_4rows(
                        x,
                        &v[r * cols..(r + 1) * cols],
                        &v[(r + 1) * cols..(r + 2) * cols],
                        &v[(r + 2) * cols..(r + 3) * cols],
                        &v[(r + 3) * cols..(r + 4) * cols],
                    );
                    if let Some(b) = bias {
                        vals[0] += b[r];
                        vals[1] += b[r + 1];
                        vals[2] += b[r + 2];
                        vals[3] += b[r + 3];
                    }
                    out_slice[i..i + 4].copy_from_slice(&vals);
                    i += 4;
                }
                while i < len {
                    let r = row_start + i;
                    let mut val = dot_f32(x, &v[r * cols..(r + 1) * cols]);
                    if let Some(b) = bias {
                        val += b[r];
                    }
                    out_slice[i] = val;
                    i += 1;
                }
            }
            CpuMatrixData::F16Packed(v) => {
                let k_p = cols.div_ceil(2);
                let len = out_slice.len();
                let mut i = 0usize;
                while i + 4 <= len {
                    let r = row_start + i;
                    let mut vals = dot_f16_packed_4rows(
                        x,
                        &v[r * k_p..(r + 1) * k_p],
                        &v[(r + 1) * k_p..(r + 2) * k_p],
                        &v[(r + 2) * k_p..(r + 3) * k_p],
                        &v[(r + 3) * k_p..(r + 4) * k_p],
                        lut,
                    );
                    if let Some(b) = bias {
                        vals[0] += b[r];
                        vals[1] += b[r + 1];
                        vals[2] += b[r + 2];
                        vals[3] += b[r + 3];
                    }
                    out_slice[i..i + 4].copy_from_slice(&vals);
                    i += 4;
                }
                while i < len {
                    let r = row_start + i;
                    let mut val = dot_f16_packed(x, &v[r * k_p..(r + 1) * k_p], lut);
                    if let Some(b) = bias {
                        val += b[r];
                    }
                    out_slice[i] = val;
                    i += 1;
                }
            }
            CpuMatrixData::Q4F32 { words, scales } => {
                let k_w = cols / 8;
                let k_g = cols / 32;
                let len = out_slice.len();
                let mut i = 0usize;
                while i + 4 <= len {
                    let r = row_start + i;
                    let mut vals = dot_q4f32_4rows(
                        x,
                        &words[r * k_w..(r + 1) * k_w],
                        &scales[r * k_g..(r + 1) * k_g],
                        &words[(r + 1) * k_w..(r + 2) * k_w],
                        &scales[(r + 1) * k_g..(r + 2) * k_g],
                        &words[(r + 2) * k_w..(r + 3) * k_w],
                        &scales[(r + 2) * k_g..(r + 3) * k_g],
                        &words[(r + 3) * k_w..(r + 4) * k_w],
                        &scales[(r + 3) * k_g..(r + 4) * k_g],
                    );
                    if let Some(b) = bias {
                        vals[0] += b[r];
                        vals[1] += b[r + 1];
                        vals[2] += b[r + 2];
                        vals[3] += b[r + 3];
                    }
                    out_slice[i..i + 4].copy_from_slice(&vals);
                    i += 4;
                }
                while i < len {
                    let r = row_start + i;
                    let mut val = dot_q4f32(
                        x,
                        &words[r * k_w..(r + 1) * k_w],
                        &scales[r * k_g..(r + 1) * k_g],
                    );
                    if let Some(b) = bias {
                        val += b[r];
                    }
                    out_slice[i] = val;
                    i += 1;
                }
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            let n_threads = std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1);
            if n_threads > 1 && rows >= 256 && rows * cols >= 65536 {
                let chunk = rows.div_ceil(n_threads);
                std::thread::scope(|s| {
                    let mut rem = out;
                    let mut r0 = 0usize;
                    while !rem.is_empty() {
                        let take = chunk.min(rem.len());
                        let (head, tail) = rem.split_at_mut(take);
                        let start = r0;
                        s.spawn(move || compute_chunk(start, head));
                        r0 += take;
                        rem = tail;
                    }
                });
                return;
            }
        }
        compute_chunk(0, out);
    }

    /// Batched projection `outs[t, r] = dot(xs[t], W[r, :]) (+ bias[r])` for `1 <= b <= 8` tokens.
    /// Reads and dequantizes each weight row ONCE across all `b` tokens (~4x–6x faster prefill!).
    fn matvec_batch(&self, xs: &[f32], b: usize, bias: Option<&[f32]>, outs: &mut [f32]) {
        debug_assert!((1..=8).contains(&b));
        debug_assert_eq!(xs.len(), b * self.cols);
        debug_assert_eq!(outs.len(), b * self.rows);
        if b == 1 {
            self.matvec(xs, bias, outs);
            return;
        }
        let rows = self.rows;
        let cols = self.cols;
        let lut = f16_lut();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let n_threads = std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1);
            if n_threads > 1 && rows >= 64 && rows * cols >= 16384 {
                // Compute row-major `[row_chunk, b]` outputs so native threads write disjoint slices safely.
                let compute_rows_tb = |row_start: usize, n_rows: usize, dst_rb: &mut [f32]| {
                    let mut vals = [0.0f32; 8];
                    match &self.data {
                        CpuMatrixData::F32(v) => {
                            for i in 0..n_rows {
                                let r = row_start + i;
                                dot_f32_row_batch(
                                    xs,
                                    cols,
                                    b,
                                    &v[r * cols..(r + 1) * cols],
                                    &mut vals,
                                );
                                if let Some(bs) = bias {
                                    let bv = bs[r];
                                    for v_t in &mut vals[..b] {
                                        *v_t += bv;
                                    }
                                }
                                dst_rb[i * b..(i + 1) * b].copy_from_slice(&vals[..b]);
                            }
                        }
                        CpuMatrixData::F16Packed(v) => {
                            let k_p = cols.div_ceil(2);
                            for i in 0..n_rows {
                                let r = row_start + i;
                                dot_f16_row_batch(
                                    xs,
                                    cols,
                                    b,
                                    &v[r * k_p..(r + 1) * k_p],
                                    lut,
                                    &mut vals,
                                );
                                if let Some(bs) = bias {
                                    let bv = bs[r];
                                    for v_t in &mut vals[..b] {
                                        *v_t += bv;
                                    }
                                }
                                dst_rb[i * b..(i + 1) * b].copy_from_slice(&vals[..b]);
                            }
                        }
                        CpuMatrixData::Q4F32 { words, scales } => {
                            let k_w = cols / 8;
                            let k_g = cols / 32;
                            for i in 0..n_rows {
                                let r = row_start + i;
                                dot_q4f32_row_batch(
                                    xs,
                                    cols,
                                    b,
                                    &words[r * k_w..(r + 1) * k_w],
                                    &scales[r * k_g..(r + 1) * k_g],
                                    &mut vals,
                                );
                                if let Some(bs) = bias {
                                    let bv = bs[r];
                                    for v_t in &mut vals[..b] {
                                        *v_t += bv;
                                    }
                                }
                                dst_rb[i * b..(i + 1) * b].copy_from_slice(&vals[..b]);
                            }
                        }
                    }
                };
                let mut tmp = vec![0.0f32; rows * b];
                let chunk = rows.div_ceil(n_threads);
                std::thread::scope(|s| {
                    let mut rem = tmp.as_mut_slice();
                    let mut r0 = 0usize;
                    while !rem.is_empty() {
                        let take_rows = chunk.min(rows - r0);
                        let (head, tail) = rem.split_at_mut(take_rows * b);
                        let start = r0;
                        s.spawn(move || compute_rows_tb(start, take_rows, head));
                        r0 += take_rows;
                        rem = tail;
                    }
                });
                for t in 0..b {
                    let dst = &mut outs[t * rows..(t + 1) * rows];
                    for r in 0..rows {
                        dst[r] = tmp[r * b + t];
                    }
                }
                return;
            }
        }

        // Single-threaded direct scatter into `outs[t * rows + r]` (zero temp allocation on WASM!)
        let mut vals = [0.0f32; 8];
        match &self.data {
            CpuMatrixData::F32(v) => {
                for r in 0..rows {
                    dot_f32_row_batch(xs, cols, b, &v[r * cols..(r + 1) * cols], &mut vals);
                    let bv = bias.map(|bs| bs[r]).unwrap_or(0.0);
                    for (t, &val) in vals[..b].iter().enumerate() {
                        outs[t * rows + r] = val + bv;
                    }
                }
            }
            CpuMatrixData::F16Packed(v) => {
                let k_p = cols.div_ceil(2);
                for r in 0..rows {
                    dot_f16_row_batch(xs, cols, b, &v[r * k_p..(r + 1) * k_p], lut, &mut vals);
                    let bv = bias.map(|bs| bs[r]).unwrap_or(0.0);
                    for (t, &val) in vals[..b].iter().enumerate() {
                        outs[t * rows + r] = val + bv;
                    }
                }
            }
            CpuMatrixData::Q4F32 { words, scales } => {
                let k_w = cols / 8;
                let k_g = cols / 32;
                for r in 0..rows {
                    dot_q4f32_row_batch(
                        xs,
                        cols,
                        b,
                        &words[r * k_w..(r + 1) * k_w],
                        &scales[r * k_g..(r + 1) * k_g],
                        &mut vals,
                    );
                    let bv = bias.map(|bs| bs[r]).unwrap_or(0.0);
                    for (t, &val) in vals[..b].iter().enumerate() {
                        outs[t * rows + r] = val + bv;
                    }
                }
            }
        }
    }
}

// =============================================================================
// CPU Preloaded WeightSource for browser streaming without WebGPU
// =============================================================================

enum CpuStoredTensor {
    F32(Vec<usize>, Vec<f32>),
    F16Packed(Vec<usize>, Vec<u32>),
    Q4F32(Vec<usize>, Vec<u32>, Vec<f32>),
}

/// Pure-RAM `WeightSource` fed incrementally by browser streaming loaders (HTTP range / OPFS / MLC)
/// without needing a `GpuContext` or WebGPU.
pub struct CpuPreloadedWeightSource {
    config_json: String,
    preferred_dtype: WeightDtype,
    tensors: HashMap<String, CpuStoredTensor>,
}

impl CpuPreloadedWeightSource {
    pub fn new(config_json: String, preferred_dtype: WeightDtype) -> Self {
        Self {
            config_json,
            preferred_dtype,
            tensors: HashMap::new(),
        }
    }

    pub fn add_f32(&mut self, name: String, shape: Vec<usize>, data: Vec<f32>) {
        self.tensors.insert(name, CpuStoredTensor::F32(shape, data));
    }

    pub fn add_f16_packed(&mut self, name: String, shape: Vec<usize>, packed: Vec<u32>) {
        self.tensors
            .insert(name, CpuStoredTensor::F16Packed(shape, packed));
    }

    pub fn add_q4_f32(
        &mut self,
        name: String,
        shape: Vec<usize>,
        words: Vec<u32>,
        scales: Vec<f32>,
    ) {
        self.tensors
            .insert(name, CpuStoredTensor::Q4F32(shape, words, scales));
    }

    /// Ingest raw safetensors bytes (mirrors `WasmWeightBuilder::add_tensor_bytes` for CPU mode).
    pub fn add_raw_safetensor(
        &mut self,
        name: String,
        dtype: &str,
        shape: Vec<usize>,
        raw: &[u8],
    ) -> Result<()> {
        if !matches!(dtype, "F32" | "F16" | "BF16")
            || name.ends_with(".attention.masked_bias")
            || name.ends_with(".attn.masked_bias")
            || (shape.len() >= 2
                && (name.ends_with(".attention.bias") || name.ends_with(".attn.bias")))
        {
            return Ok(());
        }
        let keep_f32 = shape.len() != 2
            || name.ends_with("wpe.weight")
            || name.ends_with(".conv1d.weight")
            || name.ends_with(".q_conv1d.weight")
            || name.ends_with(".k_conv1d.weight")
            || name.ends_with(".v_conv1d.weight")
            || self.preferred_dtype == WeightDtype::F32;
        if keep_f32 {
            let data = decode_raw_f32(&name, dtype, raw)?;
            self.add_f32(name, shape, data);
        } else {
            let packed = decode_raw_f16_packed(&name, dtype, shape[0], shape[1], raw)?;
            self.add_f16_packed(name, shape, packed);
        }
        Ok(())
    }
}

impl WeightSource for CpuPreloadedWeightSource {
    fn config_json(&self) -> Result<String> {
        Ok(self.config_json.clone())
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    fn preferred_weight_dtype(&self) -> WeightDtype {
        self.preferred_dtype
    }

    fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        match self.tensors.get(name) {
            Some(CpuStoredTensor::F32(s, d)) => Ok((s.clone(), d.clone())),
            Some(CpuStoredTensor::F16Packed(s, p)) => {
                let lut = f16_lut();
                let (rows, cols) = (s[0], s[1]);
                let k_p = cols.div_ceil(2);
                let mut out = Vec::with_capacity(rows * cols);
                for r in 0..rows {
                    for j in 0..k_p {
                        let w = p[r * k_p + j];
                        out.push(lut[(w & 0xFFFF) as usize]);
                        if j * 2 + 1 < cols {
                            out.push(lut[(w >> 16) as usize]);
                        }
                    }
                }
                Ok((s.clone(), out))
            }
            Some(CpuStoredTensor::Q4F32(s, w, sc)) => {
                let out = crate::tensor::dequantize_q4_f32_cpu(s[0], s[1], w, sc)?;
                Ok((s.clone(), out))
            }
            None => Err(MelatoninError::WeightLoad(format!(
                "missing tensor '{name}'"
            ))),
        }
    }

    fn load_f16_packed(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>)> {
        match self.tensors.get(name) {
            Some(CpuStoredTensor::F16Packed(s, p)) => Ok((s.clone(), p.clone())),
            Some(CpuStoredTensor::F32(s, d)) => {
                let packed = crate::tensor::pack_f32_rows_to_f16(s[0], s[1], d);
                Ok((s.clone(), packed))
            }
            _ => Err(MelatoninError::WeightLoad(format!(
                "missing or incompatible f16 tensor '{name}'"
            ))),
        }
    }

    fn load_q4_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>, Vec<f32>)> {
        match self.tensors.get(name) {
            Some(CpuStoredTensor::Q4F32(s, w, sc)) => Ok((s.clone(), w.clone(), sc.clone())),
            _ => Err(MelatoninError::WeightLoad(format!(
                "missing q4f32 tensor '{name}'"
            ))),
        }
    }
}

// =============================================================================
// CPU architecture structures & caches
// =============================================================================

enum CpuNorm {
    Rms {
        weight: Option<Vec<f32>>,
        eps: f32,
        mode: RmsNormMode,
    },
    LayerNorm {
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        eps: f32,
    },
}

impl CpuNorm {
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let dim = x.len();
        match self {
            CpuNorm::Rms { weight, eps, mode } => {
                let mut sum_sq = 0.0f32;
                for &v in x {
                    sum_sq += v * v;
                }
                let inv_rms = 1.0 / (sum_sq / (dim as f32) + *eps).sqrt();
                match (mode, weight) {
                    (RmsNormMode::Standard, Some(w)) => {
                        for i in 0..dim {
                            out[i] = x[i] * inv_rms * w[i];
                        }
                    }
                    (RmsNormMode::ZeroCentered, Some(w)) => {
                        for i in 0..dim {
                            out[i] = x[i] * inv_rms * (1.0 + w[i]);
                        }
                    }
                    _ => {
                        for i in 0..dim {
                            out[i] = x[i] * inv_rms;
                        }
                    }
                }
            }
            CpuNorm::LayerNorm { weight, bias, eps } => {
                let mean: f32 = x.iter().sum::<f32>() / (dim as f32);
                let mut var = 0.0f32;
                for &v in x {
                    let d = v - mean;
                    var += d * d;
                }
                let inv_std = 1.0 / (var / (dim as f32) + *eps).sqrt();
                if let Some(b) = bias {
                    for i in 0..dim {
                        out[i] = (x[i] - mean) * inv_std * weight[i] + b[i];
                    }
                } else {
                    for i in 0..dim {
                        out[i] = (x[i] - mean) * inv_std * weight[i];
                    }
                }
            }
        }
    }
}

struct CpuRope {
    inv_freq: Vec<f32>,
    rotary_dim: usize,
    attn_scaling: f32,
}

impl CpuRope {
    fn apply_head(&self, head: &mut [f32], pos: usize) {
        let half = self.rotary_dim / 2;
        let p = pos as f32;
        for j in 0..half {
            let angle = p * self.inv_freq[j];
            let c = angle.cos() * self.attn_scaling;
            let s = angle.sin() * self.attn_scaling;
            let x0 = head[j];
            let x1 = head[j + half];
            head[j] = x0 * c - x1 * s;
            head[j + half] = x1 * c + x0 * s;
        }
    }
}

enum CpuQkv {
    Separate {
        q_proj: CpuMatrix,
        q_bias: Option<Vec<f32>>,
        k_proj: CpuMatrix,
        k_bias: Option<Vec<f32>>,
        v_proj: CpuMatrix,
        v_bias: Option<Vec<f32>>,
        q_has_gate: bool,
    },
    Fused {
        qkv_proj: CpuMatrix,
        qkv_bias: Option<Vec<f32>>,
        interleaved: bool,
    },
}

struct CpuAttn {
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: Option<usize>,
    qkv: CpuQkv,
    q_norm: Option<CpuNorm>,
    k_norm: Option<CpuNorm>,
    rope: Option<CpuRope>,
    o_proj: CpuMatrix,
    o_bias: Option<Vec<f32>>,
}

struct CpuDeltaNet {
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    conv_kernel_size: usize,
    beta_scale: f32,
    in_proj_qkv: CpuMatrix,
    conv_weight: Vec<f32>, // [conv_dim, K]
    in_proj_z: CpuMatrix,
    in_proj_a: CpuMatrix,
    in_proj_b: CpuMatrix,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm_weight: Vec<f32>,
    o_norm_eps: f32,
    out_proj: CpuMatrix,
}

enum CpuMixer {
    SoftmaxAttn(Box<CpuAttn>),
    GatedDeltaNet(Box<CpuDeltaNet>),
}

#[derive(Clone, Copy)]
enum CpuAct {
    Silu,
    GeluTanh,
    GeluErf,
}

#[inline(always)]
fn apply_act(v: f32, act: CpuAct) -> f32 {
    match act {
        CpuAct::Silu => v / (1.0 + (-v).exp()),
        CpuAct::GeluTanh => {
            let inner = (0.797_884_6_f32 * (v + 0.044_715 * v * v * v)).clamp(-20.0, 20.0);
            0.5 * v * (1.0 + inner.tanh())
        }
        CpuAct::GeluErf => {
            let x = v * 0.707_106_77_f32;
            let s = if x >= 0.0 { 1.0f32 } else { -1.0f32 };
            let a = x.abs();
            let t = 1.0 / (1.0 + 0.327_591_1 * a);
            let y = 1.0
                - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
                    + 0.254_829_6)
                    * t
                    * (-a * a).exp();
            0.5 * v * (1.0 + s * y)
        }
    }
}

enum CpuMlp {
    DenseGated {
        gate_proj: CpuMatrix,
        up_proj: CpuMatrix,
        down_proj: CpuMatrix,
        act: CpuAct,
    },
    DenseUngated {
        fc_proj: CpuMatrix,
        fc_bias: Option<Vec<f32>>,
        out_proj: CpuMatrix,
        out_bias: Option<Vec<f32>>,
        act: CpuAct,
    },
}

struct CpuBlock {
    n1: Option<CpuNorm>,
    post1: Option<CpuNorm>,
    n2: Option<CpuNorm>,
    post2: Option<CpuNorm>,
    parallel_residual: bool,
    mixer: CpuMixer,
    mlp: CpuMlp,
}

enum CpuLayerCache {
    Kv {
        k: Vec<f32>, // [n_kv_heads, max_seq, head_dim]
        v: Vec<f32>,
        n_kv_heads: usize,
        max_seq: usize,
        head_dim: usize,
    },
    Recurrent {
        state: Vec<f32>,     // [n_v_heads, d_k, d_v]
        conv_tail: Vec<f32>, // [conv_dim, kernel_size - 1]
    },
}

struct CpuScratch {
    resid: Vec<f32>,
    norm: Vec<f32>,
    q_raw: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    attn_z: Vec<f32>,
    attn_out: Vec<f32>,
    post_tmp: Vec<f32>,
    mlp_a: Vec<f32>,
    mlp_b: Vec<f32>,
    mlp_out: Vec<f32>,
    scores: Vec<f32>,
    dn_qkv: Vec<f32>,
    dn_q: Vec<f32>,
    dn_k: Vec<f32>,
    dn_v: Vec<f32>,
    dn_a: Vec<f32>,
    dn_b: Vec<f32>,
    dn_o: Vec<f32>,
    head_tmp: Vec<f32>,
    dn_kv_mem: Vec<f32>,
    dn_delta: Vec<f32>,
    logits: Vec<f32>,
}

/// Persistent KV/recurrent cache + reusable zero-allocation scratch buffers for `CpuModel`.
pub struct CpuSession {
    layers: Vec<CpuLayerCache>,
    pub max_seq: usize,
    pub pos: usize,
    pub step: usize,
    scratch: CpuScratch,
}

impl CpuSession {
    pub fn reset(&mut self) {
        self.pos = 0;
        self.step = 0;
        for layer in &mut self.layers {
            if let CpuLayerCache::Recurrent { state, conv_tail } = layer {
                state.fill(0.0);
                conv_tail.fill(0.0);
            }
        }
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.pos {
            return Err(MelatoninError::ShapeMismatch(format!(
                "cannot truncate cpu session to {new_len} (pos={})",
                self.pos
            )));
        }
        if new_len == self.pos {
            return Ok(());
        }
        if new_len == 0 {
            self.reset();
            return Ok(());
        }
        if self
            .layers
            .iter()
            .any(|l| matches!(l, CpuLayerCache::Recurrent { .. }))
        {
            return Err(MelatoninError::Unsupported(
                "cannot truncate CPU session with recurrent DeltaNet layers; call reset()".into(),
            ));
        }
        let delta = self.pos - new_len;
        self.pos = new_len;
        self.step = self.step.saturating_sub(delta);
        Ok(())
    }

    pub fn cache_bytes(&self) -> u64 {
        let mut total = 0u64;
        for l in &self.layers {
            match l {
                CpuLayerCache::Kv { k, v, .. } => total += ((k.len() + v.len()) * 4) as u64,
                CpuLayerCache::Recurrent { state, conv_tail } => {
                    total += ((state.len() + conv_tail.len()) * 4) as u64;
                }
            }
        }
        total
    }
}

/// Pure-Rust CPU fast-path model (WASM SIMD128 + native multi-threaded).
pub struct CpuModel {
    info: ModelInfo,
    weight_dtype: WeightDtype,
    embed_tokens: CpuMatrix,
    embed_scale: Option<f32>,
    pos_embed: Option<Vec<f32>>,
    blocks: Vec<CpuBlock>,
    norm_final: CpuNorm,
    lm_head: CpuMatrix,
    final_logit_softcapping: Option<f32>,
}

// =============================================================================
// Weight loading helpers
// =============================================================================

fn load_cpu_matrix(source: &dyn WeightSource, name: &str) -> Result<CpuMatrix> {
    match source.preferred_weight_dtype() {
        WeightDtype::F32 => {
            let (shape, data) = source.load_f32(name)?;
            if shape.len() != 2 {
                return Err(MelatoninError::WeightLoad(format!(
                    "expected 2D matrix for {name}, got {shape:?}"
                )));
            }
            Ok(CpuMatrix {
                rows: shape[0],
                cols: shape[1],
                data: CpuMatrixData::F32(data),
            })
        }
        WeightDtype::F16 => {
            let (shape, packed) = source.load_f16_packed(name)?;
            if shape.len() != 2 {
                return Err(MelatoninError::WeightLoad(format!(
                    "expected 2D matrix for {name}, got {shape:?}"
                )));
            }
            Ok(CpuMatrix {
                rows: shape[0],
                cols: shape[1],
                data: CpuMatrixData::F16Packed(packed),
            })
        }
        WeightDtype::Q4F32 => {
            let (shape, words, scales) = source.load_q4_f32(name)?;
            if shape.len() != 2 {
                return Err(MelatoninError::WeightLoad(format!(
                    "expected 2D matrix for {name}, got {shape:?}"
                )));
            }
            Ok(CpuMatrix {
                rows: shape[0],
                cols: shape[1],
                data: CpuMatrixData::Q4F32 { words, scales },
            })
        }
    }
}

fn load_cpu_matrix_transposed(source: &dyn WeightSource, name: &str) -> Result<CpuMatrix> {
    let (shape, data) = source.load_f32(name)?;
    if shape.len() != 2 {
        return Err(MelatoninError::WeightLoad(format!(
            "expected 2D matrix for {name}, got {shape:?}"
        )));
    }
    let (in_d, out_d) = (shape[0], shape[1]);
    let mut trans = vec![0.0f32; out_d * in_d];
    for i in 0..in_d {
        for o in 0..out_d {
            trans[o * in_d + i] = data[i * out_d + o];
        }
    }
    match source.preferred_weight_dtype() {
        WeightDtype::F16 => Ok(CpuMatrix {
            rows: out_d,
            cols: in_d,
            data: CpuMatrixData::F16Packed(crate::tensor::pack_f32_rows_to_f16(
                out_d, in_d, &trans,
            )),
        }),
        _ => Ok(CpuMatrix {
            rows: out_d,
            cols: in_d,
            data: CpuMatrixData::F32(trans),
        }),
    }
}

fn load_cpu_vec(source: &dyn WeightSource, name: &str) -> Result<Vec<f32>> {
    Ok(source.load_f32(name)?.1)
}

fn load_cpu_opt_vec(source: &dyn WeightSource, name: &str) -> Result<Option<Vec<f32>>> {
    if source.contains(name) {
        Ok(Some(load_cpu_vec(source, name)?))
    } else {
        Ok(None)
    }
}

fn detect_prefix(source: &dyn WeightSource, suffix: &str) -> Result<String> {
    for p in [
        "model.language_model.",
        "model.",
        "transformer.",
        "gpt_neox.",
        "",
    ] {
        if source.contains(&format!("{p}{suffix}")) {
            return Ok(p.to_owned());
        }
    }
    Err(MelatoninError::WeightLoad(format!(
        "could not locate weight ending in '{suffix}'"
    )))
}

fn build_inv_freq(rotary_dim: usize, theta: f64, linear_scale: f64) -> Vec<f32> {
    let half = rotary_dim / 2;
    (0..half)
        .map(|i| {
            let exp = (2 * i) as f64 / (rotary_dim as f64);
            (1.0 / (theta.powf(exp) * linear_scale)) as f32
        })
        .collect()
}

// =============================================================================
// Model loaders
// =============================================================================

impl CpuModel {
    pub fn load(source: &dyn WeightSource) -> Result<Self> {
        let cfg_str = source.config_json()?;
        let val: serde_json::Value = serde_json::from_str(&cfg_str)?;
        let model_type = val
            .get("model_type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| MelatoninError::Config("config.json missing 'model_type'".into()))?;
        match model_type {
            "qwen3" => Self::load_qwen3(source, &val),
            "qwen3_5" | "qwen3_5_text" => Self::load_qwen3_5(source, &val),
            "gpt2" => Self::load_gpt2(source, &val),
            "gpt_neox" => Self::load_gpt_neox(source, &val),
            "gemma3" | "gemma3_text" => Self::load_gemma3(source, &val),
            other => Err(MelatoninError::Unsupported(format!(
                "CPU fallback backend does not yet support model_type '{other}'"
            ))),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_dir_with_dtype(
        dir: impl AsRef<std::path::Path>,
        dtype: WeightDtype,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        if dir.join("tensor-cache.json").exists() && dir.join("mlc-chat-config.json").exists() {
            let source = crate::mlc::MlcDir::open(dir)?.with_weight_dtype(dtype);
            return Self::load(&source);
        }
        let source = crate::weights::SafetensorsDir::open(dir)?.with_weight_dtype(dtype);
        Self::load(&source)
    }

    fn load_qwen3(source: &dyn WeightSource, val: &serde_json::Value) -> Result<Self> {
        let cfg: crate::model::qwen3::Qwen3Config = serde_json::from_value(val.clone())?;
        let head_dim = cfg.head_dim();
        let inv_freq = build_inv_freq(head_dim, cfg.resolved_rope_theta(), 1.0);
        let scale = (head_dim as f32).powf(-0.5);

        let embed_tokens = load_cpu_matrix(source, "model.embed_tokens.weight")?;
        let lm_head = if cfg.tie_word_embeddings || !source.contains("lm_head.weight") {
            embed_tokens.clone()
        } else {
            load_cpu_matrix(source, "lm_head.weight")?
        };
        let norm_final = CpuNorm::Rms {
            weight: Some(load_cpu_vec(source, "model.norm.weight")?),
            eps: cfg.rms_norm_eps,
            mode: RmsNormMode::Standard,
        };

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let mixer = CpuMixer::SoftmaxAttn(Box::new(CpuAttn {
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim,
                scale,
                sliding_window: cfg.layer_sliding_window(l),
                qkv: CpuQkv::Separate {
                    q_proj: load_cpu_matrix(source, &format!("{p}.self_attn.q_proj.weight"))?,
                    q_bias: if cfg.attention_bias {
                        load_cpu_opt_vec(source, &format!("{p}.self_attn.q_proj.bias"))?
                    } else {
                        None
                    },
                    k_proj: load_cpu_matrix(source, &format!("{p}.self_attn.k_proj.weight"))?,
                    k_bias: if cfg.attention_bias {
                        load_cpu_opt_vec(source, &format!("{p}.self_attn.k_proj.bias"))?
                    } else {
                        None
                    },
                    v_proj: load_cpu_matrix(source, &format!("{p}.self_attn.v_proj.weight"))?,
                    v_bias: if cfg.attention_bias {
                        load_cpu_opt_vec(source, &format!("{p}.self_attn.v_proj.bias"))?
                    } else {
                        None
                    },
                    q_has_gate: false,
                },
                q_norm: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{p}.self_attn.q_norm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                k_norm: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{p}.self_attn.k_norm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                rope: Some(CpuRope {
                    inv_freq: inv_freq.clone(),
                    rotary_dim: head_dim,
                    attn_scaling: 1.0,
                }),
                o_proj: load_cpu_matrix(source, &format!("{p}.self_attn.o_proj.weight"))?,
                o_bias: if cfg.attention_bias {
                    load_cpu_opt_vec(source, &format!("{p}.self_attn.o_proj.bias"))?
                } else {
                    None
                },
            }));
            let mlp = CpuMlp::DenseGated {
                gate_proj: load_cpu_matrix(source, &format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: load_cpu_matrix(source, &format!("{p}.mlp.up_proj.weight"))?,
                down_proj: load_cpu_matrix(source, &format!("{p}.mlp.down_proj.weight"))?,
                act: CpuAct::Silu,
            };
            blocks.push(CpuBlock {
                n1: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{p}.input_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                post1: None,
                n2: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{p}.post_attention_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                post2: None,
                parallel_residual: false,
                mixer,
                mlp,
            });
        }

        Ok(Self {
            info: ModelInfo {
                model_type: "qwen3".to_owned(),
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                intermediate_size: cfg.intermediate_size,
                num_attention_heads: cfg.num_attention_heads,
                num_key_value_heads: cfg.num_key_value_heads,
                head_dim,
                vocab_size: cfg.vocab_size,
                max_position_embeddings: cfg.max_position_embeddings,
            },
            weight_dtype: source.preferred_weight_dtype(),
            embed_tokens,
            embed_scale: None,
            pos_embed: None,
            blocks,
            norm_final,
            lm_head,
            final_logit_softcapping: None,
        })
    }

    fn load_qwen3_5(source: &dyn WeightSource, val: &serde_json::Value) -> Result<Self> {
        let text_val = val.get("text_config").unwrap_or(val);
        #[derive(Deserialize)]
        struct Cfg {
            vocab_size: usize,
            hidden_size: usize,
            #[serde(default)]
            intermediate_size: usize,
            num_hidden_layers: usize,
            num_attention_heads: usize,
            num_key_value_heads: usize,
            #[serde(default)]
            head_dim: Option<usize>,
            #[serde(default = "def_eps")]
            rms_norm_eps: f32,
            #[serde(default = "def_maxp")]
            max_position_embeddings: usize,
            #[serde(default)]
            attention_bias: bool,
            #[serde(default)]
            tie_word_embeddings: bool,
            #[serde(default)]
            rope_theta: Option<f64>,
            #[serde(default)]
            rope_parameters: Option<serde_json::Value>,
            #[serde(default)]
            partial_rotary_factor: Option<f64>,
            #[serde(default)]
            layer_types: Vec<String>,
            #[serde(default = "def_interval")]
            full_attention_interval: usize,
            #[serde(default = "def_convk")]
            linear_conv_kernel_dim: usize,
            #[serde(default = "def_nk")]
            linear_num_key_heads: usize,
            #[serde(default = "def_nv")]
            linear_num_value_heads: usize,
            #[serde(default = "def_dk")]
            linear_key_head_dim: usize,
            #[serde(default = "def_dv")]
            linear_value_head_dim: usize,
            #[serde(default)]
            mlc_norms_pre_offset: bool,
        }
        fn def_eps() -> f32 {
            1e-6
        }
        fn def_maxp() -> usize {
            32768
        }
        fn def_interval() -> usize {
            4
        }
        fn def_convk() -> usize {
            4
        }
        fn def_nk() -> usize {
            16
        }
        fn def_nv() -> usize {
            16
        }
        fn def_dk() -> usize {
            128
        }
        fn def_dv() -> usize {
            128
        }

        let cfg: Cfg = serde_json::from_value(text_val.clone())?;
        let head_dim = cfg
            .head_dim
            .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);
        let theta = cfg
            .rope_parameters
            .as_ref()
            .and_then(|p| p.get("rope_theta").and_then(|v| v.as_f64()))
            .or(cfg.rope_theta)
            .unwrap_or(10_000_000.0);
        let prf = cfg
            .rope_parameters
            .as_ref()
            .and_then(|p| p.get("partial_rotary_factor").and_then(|v| v.as_f64()))
            .or(cfg.partial_rotary_factor)
            .unwrap_or(0.25);
        let rotary_dim = (((head_dim as f64) * prf) as usize).max(2) & !1;
        let inv_freq = build_inv_freq(rotary_dim, theta, 1.0);
        let scale = (head_dim as f32).powf(-0.5);
        let rms_mode = if cfg.mlc_norms_pre_offset {
            RmsNormMode::Standard
        } else {
            RmsNormMode::ZeroCentered
        };

        let prefix = detect_prefix(source, "embed_tokens.weight")?;
        let embed_tokens = load_cpu_matrix(source, &format!("{prefix}embed_tokens.weight"))?;
        let lm_head = if cfg.tie_word_embeddings || !source.contains("lm_head.weight") {
            embed_tokens.clone()
        } else {
            load_cpu_matrix(source, "lm_head.weight")?
        };
        let norm_final = CpuNorm::Rms {
            weight: Some(load_cpu_vec(source, &format!("{prefix}norm.weight"))?),
            eps: cfg.rms_norm_eps,
            mode: rms_mode,
        };

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}layers.{l}");
            let layer_type = cfg
                .layer_types
                .get(l)
                .map(String::as_str)
                .unwrap_or_else(|| {
                    if (l + 1).is_multiple_of(cfg.full_attention_interval) {
                        "full_attention"
                    } else {
                        "linear_attention"
                    }
                });
            let mixer = if layer_type == "linear_attention" {
                let mp = format!("{lp}.linear_attn");
                CpuMixer::GatedDeltaNet(Box::new(CpuDeltaNet {
                    n_k_heads: cfg.linear_num_key_heads,
                    n_v_heads: cfg.linear_num_value_heads,
                    d_k: cfg.linear_key_head_dim,
                    d_v: cfg.linear_value_head_dim,
                    conv_kernel_size: cfg.linear_conv_kernel_dim,
                    beta_scale: 1.0,
                    in_proj_qkv: load_cpu_matrix(source, &format!("{mp}.in_proj_qkv.weight"))?,
                    conv_weight: load_cpu_vec(source, &format!("{mp}.conv1d.weight"))?,
                    in_proj_z: load_cpu_matrix(source, &format!("{mp}.in_proj_z.weight"))?,
                    in_proj_a: load_cpu_matrix(source, &format!("{mp}.in_proj_a.weight"))?,
                    in_proj_b: load_cpu_matrix(source, &format!("{mp}.in_proj_b.weight"))?,
                    a_log: load_cpu_vec(source, &format!("{mp}.A_log"))?,
                    dt_bias: load_cpu_vec(source, &format!("{mp}.dt_bias"))?,
                    o_norm_weight: load_cpu_vec(source, &format!("{mp}.norm.weight"))?,
                    o_norm_eps: cfg.rms_norm_eps,
                    out_proj: load_cpu_matrix(source, &format!("{mp}.out_proj.weight"))?,
                }))
            } else {
                let mp = format!("{lp}.self_attn");
                CpuMixer::SoftmaxAttn(Box::new(CpuAttn {
                    n_heads: cfg.num_attention_heads,
                    n_kv_heads: cfg.num_key_value_heads,
                    head_dim,
                    scale,
                    sliding_window: None,
                    qkv: CpuQkv::Separate {
                        q_proj: load_cpu_matrix(source, &format!("{mp}.q_proj.weight"))?,
                        q_bias: if cfg.attention_bias {
                            load_cpu_opt_vec(source, &format!("{mp}.q_proj.bias"))?
                        } else {
                            None
                        },
                        k_proj: load_cpu_matrix(source, &format!("{mp}.k_proj.weight"))?,
                        k_bias: if cfg.attention_bias {
                            load_cpu_opt_vec(source, &format!("{mp}.k_proj.bias"))?
                        } else {
                            None
                        },
                        v_proj: load_cpu_matrix(source, &format!("{mp}.v_proj.weight"))?,
                        v_bias: if cfg.attention_bias {
                            load_cpu_opt_vec(source, &format!("{mp}.v_proj.bias"))?
                        } else {
                            None
                        },
                        q_has_gate: true,
                    },
                    q_norm: Some(CpuNorm::Rms {
                        weight: Some(load_cpu_vec(source, &format!("{mp}.q_norm.weight"))?),
                        eps: cfg.rms_norm_eps,
                        mode: rms_mode,
                    }),
                    k_norm: Some(CpuNorm::Rms {
                        weight: Some(load_cpu_vec(source, &format!("{mp}.k_norm.weight"))?),
                        eps: cfg.rms_norm_eps,
                        mode: rms_mode,
                    }),
                    rope: Some(CpuRope {
                        inv_freq: inv_freq.clone(),
                        rotary_dim,
                        attn_scaling: 1.0,
                    }),
                    o_proj: load_cpu_matrix(source, &format!("{mp}.o_proj.weight"))?,
                    o_bias: if cfg.attention_bias {
                        load_cpu_opt_vec(source, &format!("{mp}.o_proj.bias"))?
                    } else {
                        None
                    },
                }))
            };
            let mlp = CpuMlp::DenseGated {
                gate_proj: load_cpu_matrix(source, &format!("{lp}.mlp.gate_proj.weight"))?,
                up_proj: load_cpu_matrix(source, &format!("{lp}.mlp.up_proj.weight"))?,
                down_proj: load_cpu_matrix(source, &format!("{lp}.mlp.down_proj.weight"))?,
                act: CpuAct::Silu,
            };
            blocks.push(CpuBlock {
                n1: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{lp}.input_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: rms_mode,
                }),
                post1: None,
                n2: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{lp}.post_attention_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: rms_mode,
                }),
                post2: None,
                parallel_residual: false,
                mixer,
                mlp,
            });
        }

        Ok(Self {
            info: ModelInfo {
                model_type: "qwen3_5_text".to_owned(),
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                intermediate_size: cfg.intermediate_size,
                num_attention_heads: cfg.num_attention_heads,
                num_key_value_heads: cfg.num_key_value_heads,
                head_dim,
                vocab_size: cfg.vocab_size,
                max_position_embeddings: cfg.max_position_embeddings,
            },
            weight_dtype: source.preferred_weight_dtype(),
            embed_tokens,
            embed_scale: None,
            pos_embed: None,
            blocks,
            norm_final,
            lm_head,
            final_logit_softcapping: None,
        })
    }

    fn load_gpt2(source: &dyn WeightSource, val: &serde_json::Value) -> Result<Self> {
        #[derive(Deserialize)]
        struct Cfg {
            vocab_size: usize,
            n_embd: usize,
            n_layer: usize,
            n_head: usize,
            #[serde(default)]
            n_inner: Option<usize>,
            #[serde(default = "def_ctx")]
            n_positions: usize,
            #[serde(default = "def_eps")]
            layer_norm_epsilon: f32,
            #[serde(default = "def_act")]
            activation_function: String,
            #[serde(default = "def_tie")]
            tie_word_embeddings: bool,
        }
        fn def_ctx() -> usize {
            1024
        }
        fn def_eps() -> f32 {
            1e-5
        }
        fn def_act() -> String {
            "gelu_new".to_owned()
        }
        fn def_tie() -> bool {
            true
        }

        let cfg: Cfg = serde_json::from_value(val.clone())?;
        let head_dim = cfg.n_embd / cfg.n_head;
        let inter_dim = cfg.n_inner.unwrap_or(4 * cfg.n_embd);
        let scale = (head_dim as f32).powf(-0.5);
        let act = match cfg.activation_function.as_str() {
            "gelu" => CpuAct::GeluErf,
            _ => CpuAct::GeluTanh,
        };
        let prefix = detect_prefix(source, "wte.weight")?;
        let embed_tokens = load_cpu_matrix(source, &format!("{prefix}wte.weight"))?;
        let pos_embed = load_cpu_vec(source, &format!("{prefix}wpe.weight"))?;
        let lm_head = if cfg.tie_word_embeddings || !source.contains("lm_head.weight") {
            embed_tokens.clone()
        } else {
            load_cpu_matrix(source, "lm_head.weight")?
        };
        let norm_final = CpuNorm::LayerNorm {
            weight: load_cpu_vec(source, &format!("{prefix}ln_f.weight"))?,
            bias: load_cpu_opt_vec(source, &format!("{prefix}ln_f.bias"))?,
            eps: cfg.layer_norm_epsilon,
        };

        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let lp = format!("{prefix}h.{l}");
            let mixer = CpuMixer::SoftmaxAttn(Box::new(CpuAttn {
                n_heads: cfg.n_head,
                n_kv_heads: cfg.n_head,
                head_dim,
                scale,
                sliding_window: None,
                qkv: CpuQkv::Fused {
                    qkv_proj: load_cpu_matrix_transposed(
                        source,
                        &format!("{lp}.attn.c_attn.weight"),
                    )?,
                    qkv_bias: load_cpu_opt_vec(source, &format!("{lp}.attn.c_attn.bias"))?,
                    interleaved: false,
                },
                q_norm: None,
                k_norm: None,
                rope: None,
                o_proj: load_cpu_matrix_transposed(source, &format!("{lp}.attn.c_proj.weight"))?,
                o_bias: load_cpu_opt_vec(source, &format!("{lp}.attn.c_proj.bias"))?,
            }));
            let mlp = CpuMlp::DenseUngated {
                fc_proj: load_cpu_matrix_transposed(source, &format!("{lp}.mlp.c_fc.weight"))?,
                fc_bias: load_cpu_opt_vec(source, &format!("{lp}.mlp.c_fc.bias"))?,
                out_proj: load_cpu_matrix_transposed(source, &format!("{lp}.mlp.c_proj.weight"))?,
                out_bias: load_cpu_opt_vec(source, &format!("{lp}.mlp.c_proj.bias"))?,
                act,
            };
            blocks.push(CpuBlock {
                n1: Some(CpuNorm::LayerNorm {
                    weight: load_cpu_vec(source, &format!("{lp}.ln_1.weight"))?,
                    bias: load_cpu_opt_vec(source, &format!("{lp}.ln_1.bias"))?,
                    eps: cfg.layer_norm_epsilon,
                }),
                post1: None,
                n2: Some(CpuNorm::LayerNorm {
                    weight: load_cpu_vec(source, &format!("{lp}.ln_2.weight"))?,
                    bias: load_cpu_opt_vec(source, &format!("{lp}.ln_2.bias"))?,
                    eps: cfg.layer_norm_epsilon,
                }),
                post2: None,
                parallel_residual: false,
                mixer,
                mlp,
            });
        }

        Ok(Self {
            info: ModelInfo {
                model_type: "gpt2".to_owned(),
                num_layers: cfg.n_layer,
                hidden_size: cfg.n_embd,
                intermediate_size: inter_dim,
                num_attention_heads: cfg.n_head,
                num_key_value_heads: cfg.n_head,
                head_dim,
                vocab_size: cfg.vocab_size,
                max_position_embeddings: cfg.n_positions,
            },
            weight_dtype: source.preferred_weight_dtype(),
            embed_tokens,
            embed_scale: None,
            pos_embed: Some(pos_embed),
            blocks,
            norm_final,
            lm_head,
            final_logit_softcapping: None,
        })
    }

    fn load_gpt_neox(source: &dyn WeightSource, val: &serde_json::Value) -> Result<Self> {
        #[derive(Deserialize)]
        struct Cfg {
            vocab_size: usize,
            hidden_size: usize,
            intermediate_size: usize,
            num_hidden_layers: usize,
            num_attention_heads: usize,
            #[serde(default = "def_maxp")]
            max_position_embeddings: usize,
            #[serde(default = "def_eps")]
            layer_norm_eps: f32,
            #[serde(default = "def_rot")]
            rotary_pct: f64,
            #[serde(default = "def_base")]
            rotary_emb_base: f64,
            #[serde(default = "def_par")]
            use_parallel_residual: bool,
            #[serde(default)]
            tie_word_embeddings: bool,
        }
        fn def_maxp() -> usize {
            2048
        }
        fn def_eps() -> f32 {
            1e-5
        }
        fn def_rot() -> f64 {
            0.25
        }
        fn def_base() -> f64 {
            10000.0
        }
        fn def_par() -> bool {
            true
        }

        let cfg: Cfg = serde_json::from_value(val.clone())?;
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        let rotary_dim = (((head_dim as f64) * cfg.rotary_pct) as usize).max(2) & !1;
        let inv_freq = build_inv_freq(rotary_dim, cfg.rotary_emb_base, 1.0);
        let scale = (head_dim as f32).powf(-0.5);

        let prefix = detect_prefix(source, "embed_in.weight")?;
        let embed_tokens = load_cpu_matrix(source, &format!("{prefix}embed_in.weight"))?;
        let lm_head = if cfg.tie_word_embeddings || !source.contains("embed_out.weight") {
            embed_tokens.clone()
        } else {
            load_cpu_matrix(source, "embed_out.weight")?
        };
        let norm_final = CpuNorm::LayerNorm {
            weight: load_cpu_vec(source, &format!("{prefix}final_layer_norm.weight"))?,
            bias: load_cpu_opt_vec(source, &format!("{prefix}final_layer_norm.bias"))?,
            eps: cfg.layer_norm_eps,
        };

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}layers.{l}");
            let mp = format!("{lp}.attention");
            let mixer = CpuMixer::SoftmaxAttn(Box::new(CpuAttn {
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_attention_heads,
                head_dim,
                scale,
                sliding_window: None,
                qkv: CpuQkv::Fused {
                    qkv_proj: load_cpu_matrix(source, &format!("{mp}.query_key_value.weight"))?,
                    qkv_bias: load_cpu_opt_vec(source, &format!("{mp}.query_key_value.bias"))?,
                    interleaved: true,
                },
                q_norm: None,
                k_norm: None,
                rope: Some(CpuRope {
                    inv_freq: inv_freq.clone(),
                    rotary_dim,
                    attn_scaling: 1.0,
                }),
                o_proj: load_cpu_matrix(source, &format!("{mp}.dense.weight"))?,
                o_bias: load_cpu_opt_vec(source, &format!("{mp}.dense.bias"))?,
            }));
            let mlp = CpuMlp::DenseUngated {
                fc_proj: load_cpu_matrix(source, &format!("{lp}.mlp.dense_h_to_4h.weight"))?,
                fc_bias: load_cpu_opt_vec(source, &format!("{lp}.mlp.dense_h_to_4h.bias"))?,
                out_proj: load_cpu_matrix(source, &format!("{lp}.mlp.dense_4h_to_h.weight"))?,
                out_bias: load_cpu_opt_vec(source, &format!("{lp}.mlp.dense_4h_to_h.bias"))?,
                act: CpuAct::GeluErf,
            };
            blocks.push(CpuBlock {
                n1: Some(CpuNorm::LayerNorm {
                    weight: load_cpu_vec(source, &format!("{lp}.input_layernorm.weight"))?,
                    bias: load_cpu_opt_vec(source, &format!("{lp}.input_layernorm.bias"))?,
                    eps: cfg.layer_norm_eps,
                }),
                post1: None,
                n2: Some(CpuNorm::LayerNorm {
                    weight: load_cpu_vec(source, &format!("{lp}.post_attention_layernorm.weight"))?,
                    bias: load_cpu_opt_vec(source, &format!("{lp}.post_attention_layernorm.bias"))?,
                    eps: cfg.layer_norm_eps,
                }),
                post2: None,
                parallel_residual: cfg.use_parallel_residual,
                mixer,
                mlp,
            });
        }

        Ok(Self {
            info: ModelInfo {
                model_type: "gpt_neox".to_owned(),
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                intermediate_size: cfg.intermediate_size,
                num_attention_heads: cfg.num_attention_heads,
                num_key_value_heads: cfg.num_attention_heads,
                head_dim,
                vocab_size: cfg.vocab_size,
                max_position_embeddings: cfg.max_position_embeddings,
            },
            weight_dtype: source.preferred_weight_dtype(),
            embed_tokens,
            embed_scale: None,
            pos_embed: None,
            blocks,
            norm_final,
            lm_head,
            final_logit_softcapping: None,
        })
    }

    fn load_gemma3(source: &dyn WeightSource, val: &serde_json::Value) -> Result<Self> {
        let text_val = val.get("text_config").unwrap_or(val);
        #[derive(Deserialize)]
        struct Cfg {
            vocab_size: usize,
            hidden_size: usize,
            intermediate_size: usize,
            num_hidden_layers: usize,
            num_attention_heads: usize,
            num_key_value_heads: usize,
            #[serde(default)]
            head_dim: Option<usize>,
            #[serde(default = "def_eps")]
            rms_norm_eps: f32,
            #[serde(default = "def_maxp")]
            max_position_embeddings: usize,
            #[serde(default)]
            attention_bias: bool,
            #[serde(default = "def_tie")]
            tie_word_embeddings: bool,
            #[serde(default)]
            query_pre_attn_scalar: Option<f32>,
            #[serde(default)]
            sliding_window: Option<usize>,
            #[serde(default)]
            sliding_window_pattern: Option<usize>,
            #[serde(default)]
            layer_types: Vec<String>,
            #[serde(default)]
            rope_theta: Option<f64>,
            #[serde(default)]
            rope_local_base_freq: Option<f64>,
            #[serde(default)]
            rope_scaling: Option<serde_json::Value>,
            #[serde(default)]
            final_logit_softcapping: Option<f32>,
            #[serde(default)]
            mlc_norms_pre_offset: bool,
        }
        fn def_eps() -> f32 {
            1e-6
        }
        fn def_maxp() -> usize {
            32768
        }
        fn def_tie() -> bool {
            true
        }

        let cfg: Cfg = serde_json::from_value(text_val.clone())?;
        let head_dim = cfg
            .head_dim
            .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);
        let linear_factor = cfg
            .rope_scaling
            .as_ref()
            .and_then(|rs| {
                let rt = rs
                    .get("rope_type")
                    .or_else(|| rs.get("type"))
                    .and_then(|v| v.as_str());
                if rt == Some("linear") {
                    rs.get("factor").and_then(|v| v.as_f64())
                } else {
                    None
                }
            })
            .unwrap_or(1.0);
        let inv_full = build_inv_freq(
            head_dim,
            cfg.rope_theta.unwrap_or(1_000_000.0),
            linear_factor,
        );
        let inv_sliding =
            build_inv_freq(head_dim, cfg.rope_local_base_freq.unwrap_or(10_000.0), 1.0);
        let scale = cfg
            .query_pre_attn_scalar
            .unwrap_or(head_dim as f32)
            .powf(-0.5);
        let rms_mode = if cfg.mlc_norms_pre_offset {
            RmsNormMode::Standard
        } else {
            RmsNormMode::ZeroCentered
        };

        let prefix = detect_prefix(source, "embed_tokens.weight")?;
        let embed_tokens = load_cpu_matrix(source, &format!("{prefix}embed_tokens.weight"))?;
        let lm_head = if cfg.tie_word_embeddings || !source.contains("lm_head.weight") {
            embed_tokens.clone()
        } else {
            load_cpu_matrix(source, "lm_head.weight")?
        };
        let norm_final = CpuNorm::Rms {
            weight: Some(load_cpu_vec(source, &format!("{prefix}norm.weight"))?),
            eps: cfg.rms_norm_eps,
            mode: rms_mode,
        };

        let pattern = cfg.sliding_window_pattern.unwrap_or(6);
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}layers.{l}");
            let mp = format!("{lp}.self_attn");
            let is_sliding = cfg
                .layer_types
                .get(l)
                .map(|t| t == "sliding_attention")
                .unwrap_or(!(l + 1).is_multiple_of(pattern));
            let inv = if is_sliding { &inv_sliding } else { &inv_full };
            let mixer = CpuMixer::SoftmaxAttn(Box::new(CpuAttn {
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim,
                scale,
                sliding_window: if is_sliding { cfg.sliding_window } else { None },
                qkv: CpuQkv::Separate {
                    q_proj: load_cpu_matrix(source, &format!("{mp}.q_proj.weight"))?,
                    q_bias: if cfg.attention_bias {
                        load_cpu_opt_vec(source, &format!("{mp}.q_proj.bias"))?
                    } else {
                        None
                    },
                    k_proj: load_cpu_matrix(source, &format!("{mp}.k_proj.weight"))?,
                    k_bias: if cfg.attention_bias {
                        load_cpu_opt_vec(source, &format!("{mp}.k_proj.bias"))?
                    } else {
                        None
                    },
                    v_proj: load_cpu_matrix(source, &format!("{mp}.v_proj.weight"))?,
                    v_bias: if cfg.attention_bias {
                        load_cpu_opt_vec(source, &format!("{mp}.v_proj.bias"))?
                    } else {
                        None
                    },
                    q_has_gate: false,
                },
                q_norm: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(source, &format!("{mp}.q_norm.weight"))?),
                    eps: cfg.rms_norm_eps,
                    mode: rms_mode,
                }),
                k_norm: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(source, &format!("{mp}.k_norm.weight"))?),
                    eps: cfg.rms_norm_eps,
                    mode: rms_mode,
                }),
                rope: Some(CpuRope {
                    inv_freq: inv.clone(),
                    rotary_dim: head_dim,
                    attn_scaling: 1.0,
                }),
                o_proj: load_cpu_matrix(source, &format!("{mp}.o_proj.weight"))?,
                o_bias: if cfg.attention_bias {
                    load_cpu_opt_vec(source, &format!("{mp}.o_proj.bias"))?
                } else {
                    None
                },
            }));
            let mlp = CpuMlp::DenseGated {
                gate_proj: load_cpu_matrix(source, &format!("{lp}.mlp.gate_proj.weight"))?,
                up_proj: load_cpu_matrix(source, &format!("{lp}.mlp.up_proj.weight"))?,
                down_proj: load_cpu_matrix(source, &format!("{lp}.mlp.down_proj.weight"))?,
                act: CpuAct::GeluTanh,
            };
            blocks.push(CpuBlock {
                n1: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{lp}.input_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: rms_mode,
                }),
                post1: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{lp}.post_attention_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: rms_mode,
                }),
                n2: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{lp}.pre_feedforward_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: rms_mode,
                }),
                post2: Some(CpuNorm::Rms {
                    weight: Some(load_cpu_vec(
                        source,
                        &format!("{lp}.post_feedforward_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: rms_mode,
                }),
                parallel_residual: false,
                mixer,
                mlp,
            });
        }

        Ok(Self {
            info: ModelInfo {
                model_type: "gemma3_text".to_owned(),
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                intermediate_size: cfg.intermediate_size,
                num_attention_heads: cfg.num_attention_heads,
                num_key_value_heads: cfg.num_key_value_heads,
                head_dim,
                vocab_size: cfg.vocab_size,
                max_position_embeddings: cfg.max_position_embeddings,
            },
            weight_dtype: source.preferred_weight_dtype(),
            embed_tokens,
            embed_scale: Some((cfg.hidden_size as f32).sqrt()),
            pos_embed: None,
            blocks,
            norm_final,
            lm_head,
            final_logit_softcapping: cfg.final_logit_softcapping,
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn weight_dtype(&self) -> WeightDtype {
        self.weight_dtype
    }

    pub fn weight_bytes(&self) -> u64 {
        let mut total = self.embed_tokens.byte_size() + self.lm_head.byte_size();
        for b in &self.blocks {
            match &b.mixer {
                CpuMixer::SoftmaxAttn(a) => {
                    match &a.qkv {
                        CpuQkv::Separate {
                            q_proj,
                            k_proj,
                            v_proj,
                            ..
                        } => {
                            total += q_proj.byte_size() + k_proj.byte_size() + v_proj.byte_size();
                        }
                        CpuQkv::Fused { qkv_proj, .. } => total += qkv_proj.byte_size(),
                    }
                    total += a.o_proj.byte_size();
                }
                CpuMixer::GatedDeltaNet(dn) => {
                    total += dn.in_proj_qkv.byte_size()
                        + dn.in_proj_z.byte_size()
                        + dn.in_proj_a.byte_size()
                        + dn.in_proj_b.byte_size()
                        + dn.out_proj.byte_size();
                }
            }
            match &b.mlp {
                CpuMlp::DenseGated {
                    gate_proj,
                    up_proj,
                    down_proj,
                    ..
                } => {
                    total += gate_proj.byte_size() + up_proj.byte_size() + down_proj.byte_size();
                }
                CpuMlp::DenseUngated {
                    fc_proj, out_proj, ..
                } => {
                    total += fc_proj.byte_size() + out_proj.byte_size();
                }
            }
        }
        total
    }

    pub fn new_session(&self, max_seq: usize) -> CpuSession {
        let d = self.info.hidden_size;
        let mut max_q_raw = self.info.num_attention_heads * self.info.head_dim;
        let mut max_q = max_q_raw;
        let mut max_kv = self.info.num_key_value_heads * self.info.head_dim;
        let mut max_gate = 1usize;
        let mut max_z = max_q;
        let mut max_inter = self.info.intermediate_size.max(1);
        let mut max_dn_qkv = 1usize;
        let mut max_dn_qk = 1usize;
        let mut max_dn_v = 1usize;
        let mut max_dn_hv = 1usize;
        let mut max_head_dim = self.info.head_dim.max(1);
        let mut max_dn_dv = 1usize;

        let layers = self
            .blocks
            .iter()
            .map(|b| {
                match &b.mlp {
                    CpuMlp::DenseGated { gate_proj, .. } => {
                        max_inter = max_inter.max(gate_proj.rows);
                    }
                    CpuMlp::DenseUngated { fc_proj, .. } => {
                        max_inter = max_inter.max(fc_proj.rows);
                    }
                }
                match &b.mixer {
                    CpuMixer::SoftmaxAttn(a) => {
                        let qw = a.n_heads * a.head_dim;
                        let kvw = a.n_kv_heads * a.head_dim;
                        max_q = max_q.max(qw);
                        max_kv = max_kv.max(kvw);
                        max_z = max_z.max(qw);
                        max_head_dim = max_head_dim.max(a.head_dim);
                        match &a.qkv {
                            CpuQkv::Separate { q_has_gate, .. } => {
                                max_q_raw = max_q_raw.max(if *q_has_gate { 2 * qw } else { qw });
                                if *q_has_gate {
                                    max_gate = max_gate.max(qw);
                                }
                            }
                            CpuQkv::Fused { .. } => max_q_raw = max_q_raw.max(3 * qw),
                        }
                        CpuLayerCache::Kv {
                            k: vec![0.0; a.n_kv_heads * max_seq * a.head_dim],
                            v: vec![0.0; a.n_kv_heads * max_seq * a.head_dim],
                            n_kv_heads: a.n_kv_heads,
                            max_seq,
                            head_dim: a.head_dim,
                        }
                    }
                    CpuMixer::GatedDeltaNet(dn) => {
                        let kd = dn.n_k_heads * dn.d_k;
                        let vd = dn.n_v_heads * dn.d_v;
                        let conv_dim = 2 * kd + vd;
                        max_dn_qkv = max_dn_qkv.max(conv_dim);
                        max_dn_qk = max_dn_qk.max(kd);
                        max_dn_v = max_dn_v.max(vd);
                        max_dn_hv = max_dn_hv.max(dn.n_v_heads);
                        max_dn_dv = max_dn_dv.max(dn.d_v);
                        max_gate = max_gate.max(vd);
                        max_z = max_z.max(vd);
                        CpuLayerCache::Recurrent {
                            state: vec![0.0; dn.n_v_heads * dn.d_k * dn.d_v],
                            conv_tail: vec![0.0; conv_dim * dn.conv_kernel_size.saturating_sub(1)],
                        }
                    }
                }
            })
            .collect();

        CpuSession {
            layers,
            max_seq,
            pos: 0,
            step: 0,
            scratch: CpuScratch {
                resid: vec![0.0; d],
                norm: vec![0.0; d],
                q_raw: vec![0.0; max_q_raw],
                q: vec![0.0; max_q],
                k: vec![0.0; max_kv],
                v: vec![0.0; max_kv],
                gate: vec![0.0; max_gate],
                attn_z: vec![0.0; max_z],
                attn_out: vec![0.0; d],
                post_tmp: vec![0.0; d],
                mlp_a: vec![0.0; max_inter],
                mlp_b: vec![0.0; max_inter],
                mlp_out: vec![0.0; d],
                scores: vec![0.0; max_seq],
                dn_qkv: vec![0.0; max_dn_qkv],
                dn_q: vec![0.0; max_dn_qk],
                dn_k: vec![0.0; max_dn_qk],
                dn_v: vec![0.0; max_dn_v],
                dn_a: vec![0.0; max_dn_hv],
                dn_b: vec![0.0; max_dn_hv],
                dn_o: vec![0.0; max_dn_v],
                head_tmp: vec![0.0; max_head_dim],
                dn_kv_mem: vec![0.0; max_dn_dv],
                dn_delta: vec![0.0; max_dn_dv],
                logits: vec![0.0; self.info.vocab_size],
            },
        }
    }

    /// Execute one token step at `session.pos` using zero heap allocations, optionally computing
    /// `session.scratch.logits`.
    fn step_one(
        &self,
        token_id: u32,
        session: &mut CpuSession,
        compute_logits: bool,
    ) -> Result<()> {
        let pos = session.pos;
        if pos >= session.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "CPU session pos {pos} reached max_seq {}",
                session.max_seq
            )));
        }
        let tid = token_id as usize;
        if tid >= self.info.vocab_size {
            return Err(MelatoninError::ShapeMismatch(format!(
                "token id {tid} out of range for vocab {}",
                self.info.vocab_size
            )));
        }
        let d = self.info.hidden_size;
        let sc = &mut session.scratch;

        // 1. Embed (+ optional scale + optional learned pos_embed)
        self.embed_tokens.embed_row(tid, &mut sc.resid[..d]);
        if let Some(es) = self.embed_scale {
            for v in &mut sc.resid[..d] {
                *v *= es;
            }
        }
        if let Some(wpe) = &self.pos_embed {
            let base = pos * d;
            for i in 0..d {
                sc.resid[i] += wpe[base + i];
            }
        }

        // 2. Transformer / DeltaNet blocks
        for (l, blk) in self.blocks.iter().enumerate() {
            let mixer_in: &[f32] = if let Some(n1) = &blk.n1 {
                n1.apply(&sc.resid[..d], &mut sc.norm[..d]);
                &sc.norm[..d]
            } else {
                &sc.resid[..d]
            };

            match (&blk.mixer, &mut session.layers[l]) {
                (
                    CpuMixer::SoftmaxAttn(a),
                    CpuLayerCache::Kv {
                        k: k_cache,
                        v: v_cache,
                        n_kv_heads,
                        max_seq,
                        head_dim,
                    },
                ) => {
                    let qw = a.n_heads * a.head_dim;
                    let kvw = a.n_kv_heads * a.head_dim;
                    let mut has_gate = false;
                    match &a.qkv {
                        CpuQkv::Separate {
                            q_proj,
                            q_bias,
                            k_proj,
                            k_bias,
                            v_proj,
                            v_bias,
                            q_has_gate,
                        } => {
                            if *q_has_gate {
                                has_gate = true;
                                q_proj.matvec(mixer_in, q_bias.as_deref(), &mut sc.q_raw[..2 * qw]);
                                for h in 0..a.n_heads {
                                    let src = h * 2 * a.head_dim;
                                    let dst = h * a.head_dim;
                                    sc.q[dst..dst + a.head_dim]
                                        .copy_from_slice(&sc.q_raw[src..src + a.head_dim]);
                                    sc.gate[dst..dst + a.head_dim].copy_from_slice(
                                        &sc.q_raw[src + a.head_dim..src + 2 * a.head_dim],
                                    );
                                }
                            } else {
                                q_proj.matvec(mixer_in, q_bias.as_deref(), &mut sc.q[..qw]);
                            }
                            k_proj.matvec(mixer_in, k_bias.as_deref(), &mut sc.k[..kvw]);
                            v_proj.matvec(mixer_in, v_bias.as_deref(), &mut sc.v[..kvw]);
                        }
                        CpuQkv::Fused {
                            qkv_proj,
                            qkv_bias,
                            interleaved,
                        } => {
                            qkv_proj.matvec(mixer_in, qkv_bias.as_deref(), &mut sc.q_raw[..3 * qw]);
                            if *interleaved {
                                for h in 0..a.n_heads {
                                    let src = h * 3 * a.head_dim;
                                    let dst = h * a.head_dim;
                                    sc.q[dst..dst + a.head_dim]
                                        .copy_from_slice(&sc.q_raw[src..src + a.head_dim]);
                                    sc.k[dst..dst + a.head_dim].copy_from_slice(
                                        &sc.q_raw[src + a.head_dim..src + 2 * a.head_dim],
                                    );
                                    sc.v[dst..dst + a.head_dim].copy_from_slice(
                                        &sc.q_raw[src + 2 * a.head_dim..src + 3 * a.head_dim],
                                    );
                                }
                            } else {
                                sc.q[..qw].copy_from_slice(&sc.q_raw[..qw]);
                                sc.k[..qw].copy_from_slice(&sc.q_raw[qw..2 * qw]);
                                sc.v[..qw].copy_from_slice(&sc.q_raw[2 * qw..3 * qw]);
                            }
                        }
                    }

                    // Q-norm + RoPE(Q)
                    for h in 0..a.n_heads {
                        let hs = &mut sc.q[h * a.head_dim..(h + 1) * a.head_dim];
                        if let Some(qn) = &a.q_norm {
                            qn.apply(hs, &mut sc.head_tmp[..a.head_dim]);
                            hs.copy_from_slice(&sc.head_tmp[..a.head_dim]);
                        }
                        if let Some(rope) = &a.rope {
                            rope.apply_head(hs, pos);
                        }
                    }

                    // K-norm + RoPE(K) + KV cache scatter
                    for kh in 0..*n_kv_heads {
                        let ks = &mut sc.k[kh * *head_dim..(kh + 1) * *head_dim];
                        if let Some(kn) = &a.k_norm {
                            kn.apply(ks, &mut sc.head_tmp[..*head_dim]);
                            ks.copy_from_slice(&sc.head_tmp[..*head_dim]);
                        }
                        if let Some(rope) = &a.rope {
                            rope.apply_head(ks, pos);
                        }
                        let dst = (kh * *max_seq + pos) * *head_dim;
                        k_cache[dst..dst + *head_dim].copy_from_slice(ks);
                        v_cache[dst..dst + *head_dim]
                            .copy_from_slice(&sc.v[kh * *head_dim..(kh + 1) * *head_dim]);
                    }

                    // GQA attention with optional sliding window and fused sigmoid gate
                    let n_rep = a.n_heads / a.n_kv_heads;
                    let kv_lo = match a.sliding_window {
                        Some(w) if pos >= w => pos - w + 1,
                        _ => 0,
                    };
                    let kv_hi = pos + 1;
                    for h in 0..a.n_heads {
                        let kh = h / n_rep;
                        let qh = &sc.q[h * a.head_dim..(h + 1) * a.head_dim];
                        let kv_base = kh * *max_seq * *head_dim;
                        let mut m_val = f32::NEG_INFINITY;
                        for t in kv_lo..kv_hi {
                            let k_row =
                                &k_cache[kv_base + t * *head_dim..kv_base + (t + 1) * *head_dim];
                            let s = dot_f32(qh, k_row) * a.scale;
                            sc.scores[t] = s;
                            if s > m_val {
                                m_val = s;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s_slot in &mut sc.scores[kv_lo..kv_hi] {
                            let p = (*s_slot - m_val).exp();
                            *s_slot = p;
                            sum_e += p;
                        }
                        let inv_s = 1.0 / sum_e;
                        let zh = &mut sc.attn_z[h * a.head_dim..(h + 1) * a.head_dim];
                        zh.fill(0.0);
                        for t in kv_lo..kv_hi {
                            let w = sc.scores[t] * inv_s;
                            let v_row =
                                &v_cache[kv_base + t * *head_dim..kv_base + (t + 1) * *head_dim];
                            for j in 0..*head_dim {
                                zh[j] += w * v_row[j];
                            }
                        }
                        if has_gate {
                            let gh = &sc.gate[h * a.head_dim..(h + 1) * a.head_dim];
                            for j in 0..a.head_dim {
                                zh[j] *= 1.0 / (1.0 + (-gh[j]).exp());
                            }
                        }
                    }

                    a.o_proj
                        .matvec(&sc.attn_z[..qw], a.o_bias.as_deref(), &mut sc.attn_out[..d]);
                }
                (CpuMixer::GatedDeltaNet(dn), CpuLayerCache::Recurrent { state, conv_tail }) => {
                    let kd = dn.n_k_heads * dn.d_k;
                    let vd = dn.n_v_heads * dn.d_v;
                    let conv_dim = 2 * kd + vd;
                    let ks = dn.conv_kernel_size;
                    let tail_len = ks - 1;

                    dn.in_proj_qkv
                        .matvec(mixer_in, None, &mut sc.dn_qkv[..conv_dim]);
                    dn.in_proj_z.matvec(mixer_in, None, &mut sc.gate[..vd]);
                    dn.in_proj_a
                        .matvec(mixer_in, None, &mut sc.dn_a[..dn.n_v_heads]);
                    dn.in_proj_b
                        .matvec(mixer_in, None, &mut sc.dn_b[..dn.n_v_heads]);

                    // Causal depthwise conv1d + in-place tail shift + SiLU + split3
                    for c in 0..conv_dim {
                        let tb = c * tail_len;
                        let wb = c * ks;
                        let x_val = sc.dn_qkv[c];
                        let mut acc = 0.0f32;
                        for j in 0..tail_len {
                            acc += conv_tail[tb + j] * dn.conv_weight[wb + j];
                        }
                        acc += x_val * dn.conv_weight[wb + tail_len];
                        for j in 0..tail_len.saturating_sub(1) {
                            conv_tail[tb + j] = conv_tail[tb + j + 1];
                        }
                        if tail_len > 0 {
                            conv_tail[tb + tail_len - 1] = x_val;
                        }
                        let act = acc / (1.0 + (-acc).exp());
                        if c < kd {
                            sc.dn_q[c] = act;
                        } else if c < 2 * kd {
                            sc.dn_k[c - kd] = act;
                        } else {
                            sc.dn_v[c - 2 * kd] = act;
                        }
                    }

                    // L2 norm Q (scaled by d_k^-0.5) & K
                    let q_scale = (dn.d_k as f32).powf(-0.5);
                    for hk in 0..dn.n_k_heads {
                        let qb = hk * dn.d_k;
                        let q_sq: f32 = sc.dn_q[qb..qb + dn.d_k].iter().map(|v| v * v).sum();
                        let q_f = q_scale / (q_sq + 1e-6).sqrt();
                        for v in &mut sc.dn_q[qb..qb + dn.d_k] {
                            *v *= q_f;
                        }
                        let k_sq: f32 = sc.dn_k[qb..qb + dn.d_k].iter().map(|v| v * v).sum();
                        let k_f = 1.0 / (k_sq + 1e-6).sqrt();
                        for v in &mut sc.dn_k[qb..qb + dn.d_k] {
                            *v *= k_f;
                        }
                    }

                    // Recurrent Gated Delta Rule + Gated RMSNorm
                    let rep = dn.n_v_heads / dn.n_k_heads;
                    for hv in 0..dn.n_v_heads {
                        let hk = hv / rep;
                        let q_h = &sc.dn_q[hk * dn.d_k..(hk + 1) * dn.d_k];
                        let k_h = &sc.dn_k[hk * dn.d_k..(hk + 1) * dn.d_k];
                        let v_h = &sc.dn_v[hv * dn.d_v..(hv + 1) * dn.d_v];
                        let beta = dn.beta_scale / (1.0 + (-sc.dn_b[hv]).exp());
                        let x_sp = sc.dn_a[hv] + dn.dt_bias[hv];
                        let sp = if x_sp > 20.0 {
                            x_sp
                        } else {
                            (1.0 + x_sp.exp()).ln()
                        };
                        let dec = (-dn.a_log[hv].exp() * sp).exp();

                        let s_base = hv * dn.d_k * dn.d_v;
                        let o_h = &mut sc.dn_o[hv * dn.d_v..(hv + 1) * dn.d_v];
                        o_h.fill(0.0);

                        // Decay state & compute kv_mem[j] = sum_c k[c] * S[c, j]
                        let kv_mem = &mut sc.dn_kv_mem[..dn.d_v];
                        kv_mem.fill(0.0);
                        for c in 0..dn.d_k {
                            let kc = k_h[c];
                            let row = &mut state[s_base + c * dn.d_v..s_base + (c + 1) * dn.d_v];
                            for j in 0..dn.d_v {
                                let sd = row[j] * dec;
                                row[j] = sd;
                                kv_mem[j] += kc * sd;
                            }
                        }
                        let delta = &mut sc.dn_delta[..dn.d_v];
                        for j in 0..dn.d_v {
                            delta[j] = (v_h[j] - kv_mem[j]) * beta;
                        }
                        for c in 0..dn.d_k {
                            let kc = k_h[c];
                            let qc = q_h[c];
                            let row = &mut state[s_base + c * dn.d_v..s_base + (c + 1) * dn.d_v];
                            for j in 0..dn.d_v {
                                let sn = row[j] + kc * delta[j];
                                row[j] = sn;
                                o_h[j] += qc * sn;
                            }
                        }

                        // Gated RMSNorm
                        let sum_sq: f32 = o_h.iter().map(|v| v * v).sum();
                        let inv_rms = 1.0 / (sum_sq / (dn.d_v as f32) + dn.o_norm_eps).sqrt();
                        let g_h = &sc.gate[hv * dn.d_v..(hv + 1) * dn.d_v];
                        let z_h = &mut sc.attn_z[hv * dn.d_v..(hv + 1) * dn.d_v];
                        for j in 0..dn.d_v {
                            let g = g_h[j];
                            let silu_g = g / (1.0 + (-g).exp());
                            z_h[j] = (o_h[j] * inv_rms * dn.o_norm_weight[j]) * silu_g;
                        }
                    }

                    dn.out_proj
                        .matvec(&sc.attn_z[..vd], None, &mut sc.attn_out[..d]);
                }
                _ => {
                    return Err(MelatoninError::Config(
                        "CPU session cache layout mismatch".into(),
                    ));
                }
            }

            // Optional post1 sandwich norm
            let attn_delta: &[f32] = if let Some(post1) = &blk.post1 {
                post1.apply(&sc.attn_out[..d], &mut sc.post_tmp[..d]);
                &sc.post_tmp[..d]
            } else {
                &sc.attn_out[..d]
            };

            if blk.parallel_residual {
                let mlp_in: &[f32] = if let Some(n2) = &blk.n2 {
                    n2.apply(&sc.resid[..d], &mut sc.norm[..d]);
                    &sc.norm[..d]
                } else {
                    &sc.resid[..d]
                };
                match &blk.mlp {
                    CpuMlp::DenseGated {
                        gate_proj,
                        up_proj,
                        down_proj,
                        act,
                    } => {
                        let inter = gate_proj.rows;
                        gate_proj.matvec(mlp_in, None, &mut sc.mlp_a[..inter]);
                        up_proj.matvec(mlp_in, None, &mut sc.mlp_b[..inter]);
                        for i in 0..inter {
                            sc.mlp_a[i] = apply_act(sc.mlp_a[i], *act) * sc.mlp_b[i];
                        }
                        down_proj.matvec(&sc.mlp_a[..inter], None, &mut sc.mlp_out[..d]);
                    }
                    CpuMlp::DenseUngated {
                        fc_proj,
                        fc_bias,
                        out_proj,
                        out_bias,
                        act,
                    } => {
                        let inter = fc_proj.rows;
                        fc_proj.matvec(mlp_in, fc_bias.as_deref(), &mut sc.mlp_a[..inter]);
                        for v in &mut sc.mlp_a[..inter] {
                            *v = apply_act(*v, *act);
                        }
                        out_proj.matvec(
                            &sc.mlp_a[..inter],
                            out_bias.as_deref(),
                            &mut sc.mlp_out[..d],
                        );
                    }
                }
                let mlp_delta: &[f32] = if let Some(post2) = &blk.post2 {
                    post2.apply(&sc.mlp_out[..d], &mut sc.norm[..d]);
                    &sc.norm[..d]
                } else {
                    &sc.mlp_out[..d]
                };
                for i in 0..d {
                    sc.resid[i] += attn_delta[i] + mlp_delta[i];
                }
            } else {
                for i in 0..d {
                    sc.resid[i] += attn_delta[i];
                }
                let mlp_in: &[f32] = if let Some(n2) = &blk.n2 {
                    n2.apply(&sc.resid[..d], &mut sc.norm[..d]);
                    &sc.norm[..d]
                } else {
                    &sc.resid[..d]
                };
                match &blk.mlp {
                    CpuMlp::DenseGated {
                        gate_proj,
                        up_proj,
                        down_proj,
                        act,
                    } => {
                        let inter = gate_proj.rows;
                        gate_proj.matvec(mlp_in, None, &mut sc.mlp_a[..inter]);
                        up_proj.matvec(mlp_in, None, &mut sc.mlp_b[..inter]);
                        for i in 0..inter {
                            sc.mlp_a[i] = apply_act(sc.mlp_a[i], *act) * sc.mlp_b[i];
                        }
                        down_proj.matvec(&sc.mlp_a[..inter], None, &mut sc.mlp_out[..d]);
                    }
                    CpuMlp::DenseUngated {
                        fc_proj,
                        fc_bias,
                        out_proj,
                        out_bias,
                        act,
                    } => {
                        let inter = fc_proj.rows;
                        fc_proj.matvec(mlp_in, fc_bias.as_deref(), &mut sc.mlp_a[..inter]);
                        for v in &mut sc.mlp_a[..inter] {
                            *v = apply_act(*v, *act);
                        }
                        out_proj.matvec(
                            &sc.mlp_a[..inter],
                            out_bias.as_deref(),
                            &mut sc.mlp_out[..d],
                        );
                    }
                }
                let mlp_delta: &[f32] = if let Some(post2) = &blk.post2 {
                    post2.apply(&sc.mlp_out[..d], &mut sc.post_tmp[..d]);
                    &sc.post_tmp[..d]
                } else {
                    &sc.mlp_out[..d]
                };
                for i in 0..d {
                    sc.resid[i] += mlp_delta[i];
                }
            }
        }

        if compute_logits {
            self.norm_final.apply(&sc.resid[..d], &mut sc.norm[..d]);
            self.lm_head
                .matvec(&sc.norm[..d], None, &mut sc.logits[..self.info.vocab_size]);
            if let Some(cap) = self.final_logit_softcapping {
                for v in &mut sc.logits[..self.info.vocab_size] {
                    *v = (*v / cap).clamp(-20.0, 20.0).tanh() * cap;
                }
            }
        }

        session.pos = pos + 1;
        Ok(())
    }

    /// Execute a batch of `2 <= b <= 8` consecutive tokens at `session.pos..session.pos + b`,
    /// reading each weight matrix ONCE per batch (~4x–6x faster CPU prefill!) and writing the
    /// final hidden states `[b, hidden_size]` into `final_resid_out`.
    fn step_batch(
        &self,
        tokens: &[u32],
        session: &mut CpuSession,
        final_resid_out: &mut [f32],
    ) -> Result<()> {
        let b = tokens.len();
        debug_assert!((1..=8).contains(&b));
        let pos0 = session.pos;
        if pos0 + b > session.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "CPU session pos {pos0} + {b} exceeds max_seq {}",
                session.max_seq
            )));
        }
        for &tok in tokens {
            if (tok as usize) >= self.info.vocab_size {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "token id {tok} out of range for vocab {}",
                    self.info.vocab_size
                )));
            }
        }
        let d = self.info.hidden_size;
        let sc = &mut session.scratch;

        // Allocate compact batch scratch buffers sized to `b <= 8` (tiny compared to weights!)
        let mut resid_b = vec![0.0f32; b * d];
        let mut norm_b = vec![0.0f32; b * d];
        let mut attn_out_b = vec![0.0f32; b * d];
        let mut post_tmp_b = vec![0.0f32; b * d];
        let mut mlp_out_b = vec![0.0f32; b * d];
        let mut q_raw_b = vec![0.0f32; b * sc.q_raw.len()];
        let mut q_b = vec![0.0f32; b * sc.q.len()];
        let mut k_b = vec![0.0f32; b * sc.k.len()];
        let mut v_b = vec![0.0f32; b * sc.v.len()];
        let mut gate_b = vec![0.0f32; b * sc.gate.len()];
        let mut attn_z_b = vec![0.0f32; b * sc.attn_z.len()];
        let mut mlp_a_b = vec![0.0f32; b * sc.mlp_a.len()];
        let mut mlp_b_b = vec![0.0f32; b * sc.mlp_b.len()];
        let mut dn_qkv_b = vec![0.0f32; b * sc.dn_qkv.len()];
        let mut dn_a_b = vec![0.0f32; b * sc.dn_a.len()];
        let mut dn_b_b = vec![0.0f32; b * sc.dn_b.len()];

        // 1. Embed all `b` tokens (+ optional scale + pos_embed)
        for (t, &tok) in tokens.iter().enumerate() {
            let r_slice = &mut resid_b[t * d..(t + 1) * d];
            self.embed_tokens.embed_row(tok as usize, r_slice);
            if let Some(es) = self.embed_scale {
                for v in r_slice.iter_mut() {
                    *v *= es;
                }
            }
            if let Some(wpe) = &self.pos_embed {
                let base = (pos0 + t) * d;
                for i in 0..d {
                    r_slice[i] += wpe[base + i];
                }
            }
        }

        // 2. Transformer / DeltaNet blocks
        for (l, blk) in self.blocks.iter().enumerate() {
            let mixer_in: &[f32] = if let Some(n1) = &blk.n1 {
                for t in 0..b {
                    n1.apply(
                        &resid_b[t * d..(t + 1) * d],
                        &mut norm_b[t * d..(t + 1) * d],
                    );
                }
                &norm_b[..b * d]
            } else {
                &resid_b[..b * d]
            };

            match (&blk.mixer, &mut session.layers[l]) {
                (
                    CpuMixer::SoftmaxAttn(a),
                    CpuLayerCache::Kv {
                        k: k_cache,
                        v: v_cache,
                        n_kv_heads,
                        max_seq,
                        head_dim,
                    },
                ) => {
                    let qw = a.n_heads * a.head_dim;
                    let kvw = a.n_kv_heads * a.head_dim;
                    let mut has_gate = false;
                    match &a.qkv {
                        CpuQkv::Separate {
                            q_proj,
                            q_bias,
                            k_proj,
                            k_bias,
                            v_proj,
                            v_bias,
                            q_has_gate,
                        } => {
                            if *q_has_gate {
                                has_gate = true;
                                q_proj.matvec_batch(
                                    mixer_in,
                                    b,
                                    q_bias.as_deref(),
                                    &mut q_raw_b[..b * 2 * qw],
                                );
                                for t in 0..b {
                                    for h in 0..a.n_heads {
                                        let src = t * 2 * qw + h * 2 * a.head_dim;
                                        let dst = t * qw + h * a.head_dim;
                                        q_b[dst..dst + a.head_dim]
                                            .copy_from_slice(&q_raw_b[src..src + a.head_dim]);
                                        gate_b[dst..dst + a.head_dim].copy_from_slice(
                                            &q_raw_b[src + a.head_dim..src + 2 * a.head_dim],
                                        );
                                    }
                                }
                            } else {
                                q_proj.matvec_batch(
                                    mixer_in,
                                    b,
                                    q_bias.as_deref(),
                                    &mut q_b[..b * qw],
                                );
                            }
                            k_proj.matvec_batch(
                                mixer_in,
                                b,
                                k_bias.as_deref(),
                                &mut k_b[..b * kvw],
                            );
                            v_proj.matvec_batch(
                                mixer_in,
                                b,
                                v_bias.as_deref(),
                                &mut v_b[..b * kvw],
                            );
                        }
                        CpuQkv::Fused {
                            qkv_proj,
                            qkv_bias,
                            interleaved,
                        } => {
                            qkv_proj.matvec_batch(
                                mixer_in,
                                b,
                                qkv_bias.as_deref(),
                                &mut q_raw_b[..b * 3 * qw],
                            );
                            for t in 0..b {
                                let raw_t = &q_raw_b[t * 3 * qw..(t + 1) * 3 * qw];
                                let q_t = &mut q_b[t * qw..(t + 1) * qw];
                                let k_t = &mut k_b[t * qw..(t + 1) * qw];
                                let v_t = &mut v_b[t * qw..(t + 1) * qw];
                                if *interleaved {
                                    for h in 0..a.n_heads {
                                        let src = h * 3 * a.head_dim;
                                        let dst = h * a.head_dim;
                                        q_t[dst..dst + a.head_dim]
                                            .copy_from_slice(&raw_t[src..src + a.head_dim]);
                                        k_t[dst..dst + a.head_dim].copy_from_slice(
                                            &raw_t[src + a.head_dim..src + 2 * a.head_dim],
                                        );
                                        v_t[dst..dst + a.head_dim].copy_from_slice(
                                            &raw_t[src + 2 * a.head_dim..src + 3 * a.head_dim],
                                        );
                                    }
                                } else {
                                    q_t.copy_from_slice(&raw_t[..qw]);
                                    k_t.copy_from_slice(&raw_t[qw..2 * qw]);
                                    v_t.copy_from_slice(&raw_t[2 * qw..3 * qw]);
                                }
                            }
                        }
                    }

                    // Per-token QK-norm + RoPE + KV cache scatter + causal GQA attention
                    let n_rep = a.n_heads / a.n_kv_heads;
                    for t in 0..b {
                        let pos = pos0 + t;
                        let q_t = &mut q_b[t * qw..(t + 1) * qw];
                        let k_t = &mut k_b[t * kvw..(t + 1) * kvw];
                        let v_t = &v_b[t * kvw..(t + 1) * kvw];
                        for h in 0..a.n_heads {
                            let hs = &mut q_t[h * a.head_dim..(h + 1) * a.head_dim];
                            if let Some(qn) = &a.q_norm {
                                qn.apply(hs, &mut sc.head_tmp[..a.head_dim]);
                                hs.copy_from_slice(&sc.head_tmp[..a.head_dim]);
                            }
                            if let Some(rope) = &a.rope {
                                rope.apply_head(hs, pos);
                            }
                        }
                        for kh in 0..*n_kv_heads {
                            let ks = &mut k_t[kh * *head_dim..(kh + 1) * *head_dim];
                            if let Some(kn) = &a.k_norm {
                                kn.apply(ks, &mut sc.head_tmp[..*head_dim]);
                                ks.copy_from_slice(&sc.head_tmp[..*head_dim]);
                            }
                            if let Some(rope) = &a.rope {
                                rope.apply_head(ks, pos);
                            }
                            let dst = (kh * *max_seq + pos) * *head_dim;
                            k_cache[dst..dst + *head_dim].copy_from_slice(ks);
                            v_cache[dst..dst + *head_dim]
                                .copy_from_slice(&v_t[kh * *head_dim..(kh + 1) * *head_dim]);
                        }

                        let kv_lo = match a.sliding_window {
                            Some(w) if pos >= w => pos - w + 1,
                            _ => 0,
                        };
                        let kv_hi = pos + 1;
                        let z_t = &mut attn_z_b[t * qw..(t + 1) * qw];
                        let g_t = if has_gate {
                            &gate_b[t * qw..(t + 1) * qw]
                        } else {
                            &[]
                        };
                        for h in 0..a.n_heads {
                            let kh = h / n_rep;
                            let qh = &q_t[h * a.head_dim..(h + 1) * a.head_dim];
                            let kv_base = kh * *max_seq * *head_dim;
                            let mut m_val = f32::NEG_INFINITY;
                            for tk in kv_lo..kv_hi {
                                let k_row = &k_cache
                                    [kv_base + tk * *head_dim..kv_base + (tk + 1) * *head_dim];
                                let s = dot_f32(qh, k_row) * a.scale;
                                sc.scores[tk] = s;
                                if s > m_val {
                                    m_val = s;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for s_slot in &mut sc.scores[kv_lo..kv_hi] {
                                let p = (*s_slot - m_val).exp();
                                *s_slot = p;
                                sum_e += p;
                            }
                            let inv_s = 1.0 / sum_e;
                            let zh = &mut z_t[h * a.head_dim..(h + 1) * a.head_dim];
                            zh.fill(0.0);
                            for tk in kv_lo..kv_hi {
                                let w = sc.scores[tk] * inv_s;
                                let v_row = &v_cache
                                    [kv_base + tk * *head_dim..kv_base + (tk + 1) * *head_dim];
                                for j in 0..*head_dim {
                                    zh[j] += w * v_row[j];
                                }
                            }
                            if has_gate {
                                let gh = &g_t[h * a.head_dim..(h + 1) * a.head_dim];
                                for j in 0..a.head_dim {
                                    zh[j] *= 1.0 / (1.0 + (-gh[j]).exp());
                                }
                            }
                        }
                    }

                    a.o_proj.matvec_batch(
                        &attn_z_b[..b * qw],
                        b,
                        a.o_bias.as_deref(),
                        &mut attn_out_b[..b * d],
                    );
                }
                (CpuMixer::GatedDeltaNet(dn), CpuLayerCache::Recurrent { state, conv_tail }) => {
                    let kd = dn.n_k_heads * dn.d_k;
                    let vd = dn.n_v_heads * dn.d_v;
                    let conv_dim = 2 * kd + vd;
                    let ks = dn.conv_kernel_size;
                    let tail_len = ks - 1;

                    dn.in_proj_qkv
                        .matvec_batch(mixer_in, b, None, &mut dn_qkv_b[..b * conv_dim]);
                    dn.in_proj_z
                        .matvec_batch(mixer_in, b, None, &mut gate_b[..b * vd]);
                    dn.in_proj_a
                        .matvec_batch(mixer_in, b, None, &mut dn_a_b[..b * dn.n_v_heads]);
                    dn.in_proj_b
                        .matvec_batch(mixer_in, b, None, &mut dn_b_b[..b * dn.n_v_heads]);

                    let q_scale = (dn.d_k as f32).powf(-0.5);
                    let rep = dn.n_v_heads / dn.n_k_heads;
                    for t in 0..b {
                        let qkv_t = &dn_qkv_b[t * conv_dim..(t + 1) * conv_dim];
                        let a_t = &dn_a_b[t * dn.n_v_heads..(t + 1) * dn.n_v_heads];
                        let b_t = &dn_b_b[t * dn.n_v_heads..(t + 1) * dn.n_v_heads];
                        let g_all = &gate_b[t * vd..(t + 1) * vd];
                        let z_all = &mut attn_z_b[t * vd..(t + 1) * vd];

                        for c in 0..conv_dim {
                            let tb = c * tail_len;
                            let wb = c * ks;
                            let x_val = qkv_t[c];
                            let mut acc = 0.0f32;
                            for j in 0..tail_len {
                                acc += conv_tail[tb + j] * dn.conv_weight[wb + j];
                            }
                            acc += x_val * dn.conv_weight[wb + tail_len];
                            for j in 0..tail_len.saturating_sub(1) {
                                conv_tail[tb + j] = conv_tail[tb + j + 1];
                            }
                            if tail_len > 0 {
                                conv_tail[tb + tail_len - 1] = x_val;
                            }
                            let act = acc / (1.0 + (-acc).exp());
                            if c < kd {
                                sc.dn_q[c] = act;
                            } else if c < 2 * kd {
                                sc.dn_k[c - kd] = act;
                            } else {
                                sc.dn_v[c - 2 * kd] = act;
                            }
                        }

                        for hk in 0..dn.n_k_heads {
                            let qb = hk * dn.d_k;
                            let q_sq: f32 = sc.dn_q[qb..qb + dn.d_k].iter().map(|v| v * v).sum();
                            let q_f = q_scale / (q_sq + 1e-6).sqrt();
                            for v in &mut sc.dn_q[qb..qb + dn.d_k] {
                                *v *= q_f;
                            }
                            let k_sq: f32 = sc.dn_k[qb..qb + dn.d_k].iter().map(|v| v * v).sum();
                            let k_f = 1.0 / (k_sq + 1e-6).sqrt();
                            for v in &mut sc.dn_k[qb..qb + dn.d_k] {
                                *v *= k_f;
                            }
                        }

                        for hv in 0..dn.n_v_heads {
                            let hk = hv / rep;
                            let q_h = &sc.dn_q[hk * dn.d_k..(hk + 1) * dn.d_k];
                            let k_h = &sc.dn_k[hk * dn.d_k..(hk + 1) * dn.d_k];
                            let v_h = &sc.dn_v[hv * dn.d_v..(hv + 1) * dn.d_v];
                            let beta = dn.beta_scale / (1.0 + (-b_t[hv]).exp());
                            let x_sp = a_t[hv] + dn.dt_bias[hv];
                            let sp = if x_sp > 20.0 {
                                x_sp
                            } else {
                                (1.0 + x_sp.exp()).ln()
                            };
                            let dec = (-dn.a_log[hv].exp() * sp).exp();

                            let s_base = hv * dn.d_k * dn.d_v;
                            let o_h = &mut sc.dn_o[hv * dn.d_v..(hv + 1) * dn.d_v];
                            o_h.fill(0.0);

                            let kv_mem = &mut sc.dn_kv_mem[..dn.d_v];
                            kv_mem.fill(0.0);
                            for c in 0..dn.d_k {
                                let kc = k_h[c];
                                let row =
                                    &mut state[s_base + c * dn.d_v..s_base + (c + 1) * dn.d_v];
                                for j in 0..dn.d_v {
                                    let sd = row[j] * dec;
                                    row[j] = sd;
                                    kv_mem[j] += kc * sd;
                                }
                            }
                            let delta = &mut sc.dn_delta[..dn.d_v];
                            for j in 0..dn.d_v {
                                delta[j] = (v_h[j] - kv_mem[j]) * beta;
                            }
                            for c in 0..dn.d_k {
                                let kc = k_h[c];
                                let qc = q_h[c];
                                let row =
                                    &mut state[s_base + c * dn.d_v..s_base + (c + 1) * dn.d_v];
                                for j in 0..dn.d_v {
                                    let sn = row[j] + kc * delta[j];
                                    row[j] = sn;
                                    o_h[j] += qc * sn;
                                }
                            }

                            let sum_sq: f32 = o_h.iter().map(|v| v * v).sum();
                            let inv_rms = 1.0 / (sum_sq / (dn.d_v as f32) + dn.o_norm_eps).sqrt();
                            let g_h = &g_all[hv * dn.d_v..(hv + 1) * dn.d_v];
                            let z_h = &mut z_all[hv * dn.d_v..(hv + 1) * dn.d_v];
                            for j in 0..dn.d_v {
                                let g = g_h[j];
                                let silu_g = g / (1.0 + (-g).exp());
                                z_h[j] = (o_h[j] * inv_rms * dn.o_norm_weight[j]) * silu_g;
                            }
                        }
                    }

                    dn.out_proj.matvec_batch(
                        &attn_z_b[..b * vd],
                        b,
                        None,
                        &mut attn_out_b[..b * d],
                    );
                }
                _ => {
                    return Err(MelatoninError::Config(
                        "CPU session cache layout mismatch".into(),
                    ));
                }
            }

            let attn_delta: &[f32] = if let Some(post1) = &blk.post1 {
                for t in 0..b {
                    post1.apply(
                        &attn_out_b[t * d..(t + 1) * d],
                        &mut post_tmp_b[t * d..(t + 1) * d],
                    );
                }
                &post_tmp_b[..b * d]
            } else {
                &attn_out_b[..b * d]
            };

            if blk.parallel_residual {
                let mlp_in: &[f32] = if let Some(n2) = &blk.n2 {
                    for t in 0..b {
                        n2.apply(
                            &resid_b[t * d..(t + 1) * d],
                            &mut norm_b[t * d..(t + 1) * d],
                        );
                    }
                    &norm_b[..b * d]
                } else {
                    &resid_b[..b * d]
                };
                match &blk.mlp {
                    CpuMlp::DenseGated {
                        gate_proj,
                        up_proj,
                        down_proj,
                        act,
                    } => {
                        let inter = gate_proj.rows;
                        gate_proj.matvec_batch(mlp_in, b, None, &mut mlp_a_b[..b * inter]);
                        up_proj.matvec_batch(mlp_in, b, None, &mut mlp_b_b[..b * inter]);
                        for i in 0..b * inter {
                            mlp_a_b[i] = apply_act(mlp_a_b[i], *act) * mlp_b_b[i];
                        }
                        down_proj.matvec_batch(
                            &mlp_a_b[..b * inter],
                            b,
                            None,
                            &mut mlp_out_b[..b * d],
                        );
                    }
                    CpuMlp::DenseUngated {
                        fc_proj,
                        fc_bias,
                        out_proj,
                        out_bias,
                        act,
                    } => {
                        let inter = fc_proj.rows;
                        fc_proj.matvec_batch(
                            mlp_in,
                            b,
                            fc_bias.as_deref(),
                            &mut mlp_a_b[..b * inter],
                        );
                        for v in &mut mlp_a_b[..b * inter] {
                            *v = apply_act(*v, *act);
                        }
                        out_proj.matvec_batch(
                            &mlp_a_b[..b * inter],
                            b,
                            out_bias.as_deref(),
                            &mut mlp_out_b[..b * d],
                        );
                    }
                }
                let mlp_delta: &[f32] = if let Some(post2) = &blk.post2 {
                    for t in 0..b {
                        post2.apply(
                            &mlp_out_b[t * d..(t + 1) * d],
                            &mut norm_b[t * d..(t + 1) * d],
                        );
                    }
                    &norm_b[..b * d]
                } else {
                    &mlp_out_b[..b * d]
                };
                for i in 0..b * d {
                    resid_b[i] += attn_delta[i] + mlp_delta[i];
                }
            } else {
                for i in 0..b * d {
                    resid_b[i] += attn_delta[i];
                }
                let mlp_in: &[f32] = if let Some(n2) = &blk.n2 {
                    for t in 0..b {
                        n2.apply(
                            &resid_b[t * d..(t + 1) * d],
                            &mut norm_b[t * d..(t + 1) * d],
                        );
                    }
                    &norm_b[..b * d]
                } else {
                    &resid_b[..b * d]
                };
                match &blk.mlp {
                    CpuMlp::DenseGated {
                        gate_proj,
                        up_proj,
                        down_proj,
                        act,
                    } => {
                        let inter = gate_proj.rows;
                        gate_proj.matvec_batch(mlp_in, b, None, &mut mlp_a_b[..b * inter]);
                        up_proj.matvec_batch(mlp_in, b, None, &mut mlp_b_b[..b * inter]);
                        for i in 0..b * inter {
                            mlp_a_b[i] = apply_act(mlp_a_b[i], *act) * mlp_b_b[i];
                        }
                        down_proj.matvec_batch(
                            &mlp_a_b[..b * inter],
                            b,
                            None,
                            &mut mlp_out_b[..b * d],
                        );
                    }
                    CpuMlp::DenseUngated {
                        fc_proj,
                        fc_bias,
                        out_proj,
                        out_bias,
                        act,
                    } => {
                        let inter = fc_proj.rows;
                        fc_proj.matvec_batch(
                            mlp_in,
                            b,
                            fc_bias.as_deref(),
                            &mut mlp_a_b[..b * inter],
                        );
                        for v in &mut mlp_a_b[..b * inter] {
                            *v = apply_act(*v, *act);
                        }
                        out_proj.matvec_batch(
                            &mlp_a_b[..b * inter],
                            b,
                            out_bias.as_deref(),
                            &mut mlp_out_b[..b * d],
                        );
                    }
                }
                let mlp_delta: &[f32] = if let Some(post2) = &blk.post2 {
                    for t in 0..b {
                        post2.apply(
                            &mlp_out_b[t * d..(t + 1) * d],
                            &mut post_tmp_b[t * d..(t + 1) * d],
                        );
                    }
                    &post_tmp_b[..b * d]
                } else {
                    &mlp_out_b[..b * d]
                };
                for i in 0..b * d {
                    resid_b[i] += mlp_delta[i];
                }
            }
        }

        final_resid_out[..b * d].copy_from_slice(&resid_b);
        session.pos = pos0 + b;
        Ok(())
    }

    fn apply_lm_head_single(&self, resid: &[f32], norm_buf: &mut [f32], logits_out: &mut [f32]) {
        self.norm_final.apply(resid, norm_buf);
        self.lm_head.matvec(norm_buf, None, logits_out);
        if let Some(cap) = self.final_logit_softcapping {
            for v in logits_out.iter_mut() {
                *v = (*v / cap).clamp(-20.0, 20.0).tanh() * cap;
            }
        }
    }

    /// Forward `input_ids` (`batch_size == 1`) on CPU with exact `LogitsMode` semantics.
    /// Uses 8-token batched weight sweeps when `seq_len > 1` (~4x–6x faster prefill!).
    pub fn forward_logits(
        &self,
        input_ids: &[u32],
        session: Option<&mut CpuSession>,
        logits_mode: &LogitsMode,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        if input_ids.is_empty() {
            return Err(MelatoninError::ShapeMismatch("empty input_ids".into()));
        }
        let seq_len = input_ids.len();
        let vocab = self.info.vocab_size;
        let d = self.info.hidden_size;
        let mut owned = if session.is_none() {
            Some(self.new_session(seq_len))
        } else {
            None
        };
        let sess = match session {
            Some(s) => s,
            None => owned.as_mut().unwrap(),
        };
        let initial_pos = sess.pos;

        if let LogitsMode::Positions(pos_list) = logits_mode {
            for &p in pos_list {
                if (p as usize) >= seq_len {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "logits position {p} out of range for seq_len {seq_len}"
                    )));
                }
            }
        }

        // Fast zero-allocation single-token decode path
        if seq_len == 1 {
            let want_logits = match logits_mode {
                LogitsMode::None => false,
                LogitsMode::Positions(p) => !p.is_empty(),
                LogitsMode::Last | LogitsMode::All => true,
            };
            self.step_one(input_ids[0], sess, want_logits)?;
            if initial_pos > 0 {
                sess.step += 1;
            }
            return match logits_mode {
                LogitsMode::None => Ok((Vec::new(), vec![1, 0, vocab])),
                LogitsMode::Last | LogitsMode::All => {
                    Ok((sess.scratch.logits.clone(), vec![1, 1, vocab]))
                }
                LogitsMode::Positions(pos_list) => {
                    let mut out = Vec::with_capacity(pos_list.len() * vocab);
                    for _ in pos_list {
                        out.extend_from_slice(&sess.scratch.logits);
                    }
                    Ok((out, vec![1, pos_list.len(), vocab]))
                }
            };
        }

        // Multi-token batched prefill (`B <= 8` tokens per matrix sweep!)
        const PREFILL_CHUNK: usize = 8;
        let mut chunk_resid = vec![0.0f32; PREFILL_CHUNK * d];
        let mut chunk_norm = vec![0.0f32; PREFILL_CHUNK * d];

        let result: (Vec<f32>, Vec<usize>) = match logits_mode {
            LogitsMode::None => {
                for chunk in input_ids.chunks(PREFILL_CHUNK) {
                    self.step_batch(chunk, sess, &mut chunk_resid)?;
                }
                (Vec::new(), vec![1, 0, vocab])
            }
            LogitsMode::Last => {
                let mut last_len = 0usize;
                for chunk in input_ids.chunks(PREFILL_CHUNK) {
                    last_len = chunk.len();
                    self.step_batch(chunk, sess, &mut chunk_resid)?;
                }
                let last_r = &chunk_resid[(last_len - 1) * d..last_len * d];
                self.apply_lm_head_single(
                    last_r,
                    &mut sess.scratch.norm[..d],
                    &mut sess.scratch.logits[..vocab],
                );
                (sess.scratch.logits.clone(), vec![1, 1, vocab])
            }
            LogitsMode::All => {
                let mut out = vec![0.0f32; seq_len * vocab];
                let mut offset = 0usize;
                for chunk in input_ids.chunks(PREFILL_CHUNK) {
                    let b = chunk.len();
                    self.step_batch(chunk, sess, &mut chunk_resid)?;
                    for t in 0..b {
                        self.norm_final.apply(
                            &chunk_resid[t * d..(t + 1) * d],
                            &mut chunk_norm[t * d..(t + 1) * d],
                        );
                    }
                    self.lm_head.matvec_batch(
                        &chunk_norm[..b * d],
                        b,
                        None,
                        &mut out[offset * vocab..(offset + b) * vocab],
                    );
                    if let Some(cap) = self.final_logit_softcapping {
                        for v in &mut out[offset * vocab..(offset + b) * vocab] {
                            *v = (*v / cap).clamp(-20.0, 20.0).tanh() * cap;
                        }
                    }
                    offset += b;
                }
                (out, vec![1, seq_len, vocab])
            }
            LogitsMode::Positions(pos_list) => {
                let mut captured: HashMap<usize, Vec<f32>> = HashMap::new();
                let mut offset = 0usize;
                for chunk in input_ids.chunks(PREFILL_CHUNK) {
                    let b = chunk.len();
                    self.step_batch(chunk, sess, &mut chunk_resid)?;
                    for t in 0..b {
                        let global_i = offset + t;
                        if pos_list.contains(&(global_i as u32)) {
                            self.apply_lm_head_single(
                                &chunk_resid[t * d..(t + 1) * d],
                                &mut sess.scratch.norm[..d],
                                &mut sess.scratch.logits[..vocab],
                            );
                            captured.insert(global_i, sess.scratch.logits.clone());
                        }
                    }
                    offset += b;
                }
                let mut out = Vec::with_capacity(pos_list.len() * vocab);
                for &p in pos_list {
                    out.extend_from_slice(&captured[&(p as usize)]);
                }
                (out, vec![1, pos_list.len(), vocab])
            }
        };

        if initial_pos > 0 {
            sess.step += 1;
        }
        Ok(result)
    }

    /// Sample one next token on CPU matching `Ops::sample_next_async` semantics identically.
    pub fn sample_next(
        &self,
        input_ids: &[u32],
        session: Option<&mut CpuSession>,
        params: SampleParams,
    ) -> Result<SampleResult> {
        let (logits, _) = self.forward_logits(input_ids, session, &LogitsMode::Last)?;
        Ok(sample_from_logits_cpu(&logits, params))
    }

    /// Greedy generation on CPU.
    pub fn generate_greedy(&self, prompt_ids: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        self.generate_fast(
            prompt_ids,
            None,
            FastGenerateOptions {
                max_new_tokens,
                temperature: 0.0,
                ..Default::default()
            },
            None,
        )
    }

    /// Streaming fast generation on CPU (supports greedy, temperature/top-k/top-p, EOS stop, callback).
    pub fn generate_fast(
        &self,
        prompt_ids: &[u32],
        session: Option<&mut CpuSession>,
        opts: FastGenerateOptions,
        mut on_token: Option<&mut dyn FnMut(u32) -> bool>,
    ) -> Result<Vec<u32>> {
        if prompt_ids.is_empty() {
            return Err(MelatoninError::ShapeMismatch("empty prompt_ids".into()));
        }
        if opts.max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut owned = if session.is_none() {
            Some(self.new_session(prompt_ids.len() + opts.max_new_tokens + 1))
        } else {
            None
        };
        let sess = match session {
            Some(s) => s,
            None => owned.as_mut().unwrap(),
        };

        let mut generated = Vec::with_capacity(opts.max_new_tokens);
        let greedy = opts.temperature <= 0.0;

        // Prefill prompt via batched 8-token weight sweeps (only compute lm_head on last prompt token!)
        let initial_pos = sess.pos;
        if prompt_ids.len() == 1 {
            self.step_one(prompt_ids[0], sess, true)?;
        } else {
            const PREFILL_CHUNK: usize = 8;
            let d = self.info.hidden_size;
            let vocab = self.info.vocab_size;
            let mut chunk_resid = vec![0.0f32; PREFILL_CHUNK * d];
            let mut last_len = 0usize;
            for chunk in prompt_ids.chunks(PREFILL_CHUNK) {
                last_len = chunk.len();
                self.step_batch(chunk, sess, &mut chunk_resid)?;
            }
            let last_r = &chunk_resid[(last_len - 1) * d..last_len * d];
            self.apply_lm_head_single(
                last_r,
                &mut sess.scratch.norm[..d],
                &mut sess.scratch.logits[..vocab],
            );
        }
        if initial_pos > 0 {
            sess.step += 1;
        }

        for step in 0..opts.max_new_tokens {
            let tok = if greedy {
                argmax_cpu(&sess.scratch.logits)
            } else {
                sample_from_logits_cpu(
                    &sess.scratch.logits,
                    SampleParams {
                        temperature: opts.temperature,
                        top_k: opts.top_k,
                        top_p: opts.top_p,
                        seed: opts.seed.wrapping_add(step as u64),
                        return_top_k: 1,
                    },
                )
                .token_id
            };
            generated.push(tok);
            let hit_eos = opts.eos_token_ids.contains(&tok);
            if let Some(cb) = on_token.as_deref_mut()
                && !cb(tok)
            {
                break;
            }
            if hit_eos || step + 1 == opts.max_new_tokens {
                break;
            }
            self.step_one(tok, sess, true)?;
            sess.step += 1;
        }
        Ok(generated)
    }
}

#[inline]
fn argmax_cpu(logits: &[f32]) -> u32 {
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_nan() && v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    best_i
}

/// Exact CPU sampling matching `Ops::sample_next_async` (logsumexp, entropy, top-k, top-p, murmur3).
pub(crate) fn sample_from_logits_cpu(logits: &[f32], params: SampleParams) -> SampleResult {
    let vocab = logits.len();
    let greedy = params.temperature <= 0.0;
    let inv_temp = if greedy {
        1.0
    } else {
        1.0 / params.temperature
    };
    let mut g_max = f64::NEG_INFINITY;
    for &v in logits {
        let s = (v * inv_temp) as f64;
        if s.is_finite() && s > g_max {
            g_max = s;
        }
    }
    let mut sum_e = 0.0f64;
    let mut sum_xe = 0.0f64;
    for &v in logits {
        let s = (v * inv_temp) as f64;
        if s.is_finite() {
            let e = (s - g_max).exp();
            sum_e += e;
            sum_xe += s * e;
        }
    }
    let lse = if sum_e > 0.0 { g_max + sum_e.ln() } else { 0.0 };
    let entropy = if sum_e > 0.0 {
        (lse - sum_xe / sum_e).max(0.0) as f32
    } else {
        0.0
    };

    let pool_k = if greedy {
        params.return_top_k.max(1).min(vocab)
    } else {
        let want = if params.top_k == 0 { 256 } else { params.top_k };
        want.max(params.return_top_k).clamp(1, vocab)
    };

    // Partial selection of top `pool_k` (descending value, tie-break ascending id)
    let mut pairs: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (v * inv_temp, i as u32))
        .collect();
    if pool_k < pairs.len() {
        pairs.select_nth_unstable_by(pool_k, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        pairs.truncate(pool_k);
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let ret_k = params.return_top_k.min(pairs.len());
    let top_ids: Vec<u32> = pairs[..ret_k].iter().map(|p| p.1).collect();
    let top_probs: Vec<f32> = pairs[..ret_k]
        .iter()
        .map(|p| (p.0 - lse as f32).exp())
        .collect();

    if greedy {
        return SampleResult {
            token_id: pairs[0].1,
            logprob: pairs[0].0 - lse as f32,
            entropy,
            top_ids,
            top_probs,
        };
    }

    let active_k = if params.top_k == 0 {
        pairs.len()
    } else {
        params.top_k.min(pairs.len())
    };
    let mut probs: Vec<f64> = pairs[..active_k]
        .iter()
        .map(|p| ((p.0 as f64) - lse).exp())
        .collect();
    let sum_all: f64 = probs.iter().sum();
    if sum_all > 0.0 {
        for p in &mut probs {
            *p /= sum_all;
        }
    }
    let mut keep = active_k;
    if params.top_p < 1.0 && params.top_p > 0.0 {
        let mut cum = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    let kept_sum: f64 = probs[..keep].iter().sum();
    let u = murmur3_f32(params.seed) as f64 * kept_sum;
    let mut acc = 0.0f64;
    let mut chosen = keep - 1;
    for (i, &p) in probs[..keep].iter().enumerate() {
        acc += p;
        if u < acc {
            chosen = i;
            break;
        }
    }
    SampleResult {
        token_id: pairs[chosen].1,
        logprob: pairs[chosen].0 - lse as f32,
        entropy,
        top_ids,
        top_probs,
    }
}
