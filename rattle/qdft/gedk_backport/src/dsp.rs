//! Pure-Rust Constant-Q Sliding Discrete Fourier Transform (QDFT).
//!
//! Port of `jurihock/qdft` (`upstream/rust/src/lib.rs`, commit
//! `55ca40efc962b96f2e32fc375c306dc9e30dede8`) using only `std`.
//! Matches upstream IEEE-754 operations bit-for-bit (`0 ULP`).

use std::ops::{Add, Div, Mul, Sub};

/// Cosine-family Hann window coefficients `(+0.5, -0.5)`.
pub const WINDOW_HANN: (f64, f64) = (0.5, -0.5);

/// Cosine-family Hamming window coefficients `(+0.54, -0.46)`.
pub const WINDOW_HAMMING: (f64, f64) = (0.54, -0.46);

/// Cast between primitive floating-point types (`f32` and `f64`).
pub trait CastFrom<T>: Sized {
    /// Casts `value` to `Self` using Rust's `as` conversion.
    fn cast(value: T) -> Self;

    #[doc(hidden)]
    fn with_cast_slice<R>(src: &[T], scratch: &mut Vec<Self>, f: impl FnOnce(&[Self]) -> R) -> R
    where
        T: Copy,
    {
        scratch.clear();
        scratch.extend(src.iter().map(|&v| Self::cast(v)));
        f(scratch.as_slice())
    }

    #[doc(hidden)]
    fn with_cast_slice_mut(dst: &mut [T], scratch: &mut Vec<Self>, f: impl FnOnce(&mut [Self]))
    where
        Self: Copy + Default,
        T: CastFrom<Self>,
    {
        scratch.resize(dst.len(), Self::default());
        f(scratch.as_mut_slice());
        for (out, &val) in dst.iter_mut().zip(scratch.iter()) {
            *out = T::cast(val);
        }
    }
}

impl CastFrom<f32> for f32 {
    #[inline]
    fn cast(value: f32) -> f32 {
        value
    }

    #[inline]
    fn with_cast_slice<R>(src: &[f32], _scratch: &mut Vec<f32>, f: impl FnOnce(&[f32]) -> R) -> R {
        f(src)
    }

    #[inline]
    fn with_cast_slice_mut(dst: &mut [f32], _scratch: &mut Vec<f32>, f: impl FnOnce(&mut [f32])) {
        f(dst);
    }
}

impl CastFrom<f64> for f64 {
    #[inline]
    fn cast(value: f64) -> f64 {
        value
    }

    #[inline]
    fn with_cast_slice<R>(src: &[f64], _scratch: &mut Vec<f64>, f: impl FnOnce(&[f64]) -> R) -> R {
        f(src)
    }

    #[inline]
    fn with_cast_slice_mut(dst: &mut [f64], _scratch: &mut Vec<f64>, f: impl FnOnce(&mut [f64])) {
        f(dst);
    }
}

impl CastFrom<f32> for f64 {
    #[inline]
    fn cast(value: f32) -> f64 {
        value as f64
    }
}

impl CastFrom<f64> for f32 {
    #[inline]
    fn cast(value: f64) -> f32 {
        value as f32
    }
}

/// Minimal floating-point trait covering the operations required by `QDFT`.
pub trait QdftFloat:
    Copy
    + Default
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn cos(self) -> Self;
    fn sin(self) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn is_finite(self) -> bool;
    fn simd_tile_width() -> usize;

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn rust_opt_windowed_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_aosoa: &[Self],
        tw_aosoa: &[Self],
        out_aosoa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
        a: Self,
        b: Self,
    );

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn rust_opt_rect_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_aosoa: &[Self],
        tw_aosoa: &[Self],
        out_aosoa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
    );

    #[doc(hidden)]
    fn rust_opt_iqdft_block(
        tw1_interleaved: &[Self],
        dfts: &[Self],
        samples: &mut [Self],
        size: usize,
    );

    #[cfg(feature = "rattle")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn rattle_base_windowed_block(
        samples: &[Self],
        inputs: &mut [Self],
        head: &mut usize,
        periods: &[usize],
        offsets: &[usize],
        weights: &[Self],
        fiddles: &[Self],
        twiddles: &[Self],
        outputs: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        a: Self,
        b: Self,
    );

    #[cfg(feature = "rattle")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn rattle_base_rect_block(
        samples: &[Self],
        inputs: &mut [Self],
        head: &mut usize,
        periods: &[usize],
        offsets: &[usize],
        weights: &[Self],
        fiddles: &[Self],
        twiddles: &[Self],
        outputs: &mut [Self],
        dfts: &mut [Self],
        size: usize,
    );

    #[cfg(feature = "rattle")]
    #[doc(hidden)]
    fn rattle_base_iqdft_block(twiddles: &[Self], dfts: &[Self], samples: &mut [Self], size: usize);

    #[cfg(feature = "rattle")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn rattle_opt_windowed_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_soa: &[Self],
        tw_soa: &[Self],
        out_soa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
        a: Self,
        b: Self,
    );

    #[cfg(feature = "rattle")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn rattle_opt_rect_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_soa: &[Self],
        tw_soa: &[Self],
        out_soa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
    );

    #[cfg(feature = "rattle")]
    #[doc(hidden)]
    fn rattle_opt_iqdft_block(tw_soa: &[Self], dfts: &[Self], samples: &mut [Self], size: usize);
}

impl QdftFloat for f32 {
    #[inline]
    fn zero() -> Self {
        0.0
    }

    #[inline]
    fn one() -> Self {
        1.0
    }

    #[inline]
    fn cos(self) -> Self {
        f32::cos(self)
    }

    #[inline]
    fn sin(self) -> Self {
        f32::sin(self)
    }

    #[inline]
    fn hypot(self, other: Self) -> Self {
        f32::hypot(self, other)
    }

    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }

    #[inline]
    fn simd_tile_width() -> usize {
        8
    }

    fn rust_opt_windowed_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_aosoa: &[Self],
        tw_aosoa: &[Self],
        out_aosoa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
        a: Self,
        b: Self,
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                rust_avx2_qdft_windowed_block_f32(
                    samples,
                    inputs_mirrored,
                    head,
                    pos_left,
                    pos_right,
                    weights,
                    fid_aosoa,
                    tw_aosoa,
                    out_aosoa,
                    dfts,
                    size,
                    in_len,
                    a,
                    b,
                );
            }
            return;
        }
        rust_scalar_qdft_windowed_block_f32(
            samples,
            inputs_mirrored,
            head,
            pos_left,
            pos_right,
            weights,
            fid_aosoa,
            tw_aosoa,
            out_aosoa,
            dfts,
            size,
            in_len,
            a,
            b,
        );
    }

    fn rust_opt_rect_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_aosoa: &[Self],
        tw_aosoa: &[Self],
        out_aosoa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                rust_avx2_qdft_rect_block_f32(
                    samples,
                    inputs_mirrored,
                    head,
                    pos_left,
                    pos_right,
                    weights,
                    fid_aosoa,
                    tw_aosoa,
                    out_aosoa,
                    dfts,
                    size,
                    in_len,
                );
            }
            return;
        }
        rust_scalar_qdft_rect_block_f32(
            samples,
            inputs_mirrored,
            head,
            pos_left,
            pos_right,
            weights,
            fid_aosoa,
            tw_aosoa,
            out_aosoa,
            dfts,
            size,
            in_len,
        );
    }

    fn rust_opt_iqdft_block(
        tw1_interleaved: &[Self],
        dfts: &[Self],
        samples: &mut [Self],
        size: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                rust_avx2_iqdft_block_f32(tw1_interleaved, dfts, samples, size);
            }
            return;
        }
        rust_scalar_iqdft_block_f32(tw1_interleaved, dfts, samples, size);
    }

    #[cfg(feature = "rattle")]
    fn rattle_base_windowed_block(
        samples: &[Self],
        inputs: &mut [Self],
        head: &mut usize,
        periods: &[usize],
        offsets: &[usize],
        weights: &[Self],
        fiddles: &[Self],
        twiddles: &[Self],
        outputs: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        a: Self,
        b: Self,
    ) {
        crate::rattle_bridge::base_windowed_block_f32(
            samples, inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dfts,
            size, a, b,
        );
    }

    #[cfg(feature = "rattle")]
    fn rattle_base_rect_block(
        samples: &[Self],
        inputs: &mut [Self],
        head: &mut usize,
        periods: &[usize],
        offsets: &[usize],
        weights: &[Self],
        fiddles: &[Self],
        twiddles: &[Self],
        outputs: &mut [Self],
        dfts: &mut [Self],
        size: usize,
    ) {
        crate::rattle_bridge::base_rect_block_f32(
            samples, inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dfts,
            size,
        );
    }

    #[cfg(feature = "rattle")]
    fn rattle_base_iqdft_block(
        twiddles: &[Self],
        dfts: &[Self],
        samples: &mut [Self],
        size: usize,
    ) {
        crate::rattle_bridge::base_iqdft_block_f32(twiddles, dfts, samples, size);
    }

    #[cfg(feature = "rattle")]
    fn rattle_opt_windowed_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_soa: &[Self],
        tw_soa: &[Self],
        out_soa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
        a: Self,
        b: Self,
    ) {
        crate::rattle_bridge::opt_windowed_block_f32(
            samples,
            inputs_mirrored,
            head,
            pos_left,
            pos_right,
            weights,
            fid_soa,
            tw_soa,
            out_soa,
            dfts,
            size,
            in_len,
            a,
            b,
        );
    }

    #[cfg(feature = "rattle")]
    fn rattle_opt_rect_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_soa: &[Self],
        tw_soa: &[Self],
        out_soa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
    ) {
        crate::rattle_bridge::opt_rect_block_f32(
            samples,
            inputs_mirrored,
            head,
            pos_left,
            pos_right,
            weights,
            fid_soa,
            tw_soa,
            out_soa,
            dfts,
            size,
            in_len,
        );
    }

    #[cfg(feature = "rattle")]
    fn rattle_opt_iqdft_block(tw_soa: &[Self], dfts: &[Self], samples: &mut [Self], size: usize) {
        crate::rattle_bridge::opt_iqdft_block_f32(tw_soa, dfts, samples, size);
    }
}

impl QdftFloat for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }

    #[inline]
    fn one() -> Self {
        1.0
    }

    #[inline]
    fn cos(self) -> Self {
        f64::cos(self)
    }

    #[inline]
    fn sin(self) -> Self {
        f64::sin(self)
    }

    #[inline]
    fn hypot(self, other: Self) -> Self {
        f64::hypot(self, other)
    }

    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    #[inline]
    fn simd_tile_width() -> usize {
        4
    }

    fn rust_opt_windowed_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_aosoa: &[Self],
        tw_aosoa: &[Self],
        out_aosoa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
        a: Self,
        b: Self,
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                rust_avx2_qdft_windowed_block_f64(
                    samples,
                    inputs_mirrored,
                    head,
                    pos_left,
                    pos_right,
                    weights,
                    fid_aosoa,
                    tw_aosoa,
                    out_aosoa,
                    dfts,
                    size,
                    in_len,
                    a,
                    b,
                );
            }
            return;
        }
        rust_scalar_qdft_windowed_block_f64(
            samples,
            inputs_mirrored,
            head,
            pos_left,
            pos_right,
            weights,
            fid_aosoa,
            tw_aosoa,
            out_aosoa,
            dfts,
            size,
            in_len,
            a,
            b,
        );
    }

    fn rust_opt_rect_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_aosoa: &[Self],
        tw_aosoa: &[Self],
        out_aosoa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                rust_avx2_qdft_rect_block_f64(
                    samples,
                    inputs_mirrored,
                    head,
                    pos_left,
                    pos_right,
                    weights,
                    fid_aosoa,
                    tw_aosoa,
                    out_aosoa,
                    dfts,
                    size,
                    in_len,
                );
            }
            return;
        }
        rust_scalar_qdft_rect_block_f64(
            samples,
            inputs_mirrored,
            head,
            pos_left,
            pos_right,
            weights,
            fid_aosoa,
            tw_aosoa,
            out_aosoa,
            dfts,
            size,
            in_len,
        );
    }

    fn rust_opt_iqdft_block(
        tw1_interleaved: &[Self],
        dfts: &[Self],
        samples: &mut [Self],
        size: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                rust_avx2_iqdft_block_f64(tw1_interleaved, dfts, samples, size);
            }
            return;
        }
        rust_scalar_iqdft_block_f64(tw1_interleaved, dfts, samples, size);
    }

    #[cfg(feature = "rattle")]
    fn rattle_base_windowed_block(
        samples: &[Self],
        inputs: &mut [Self],
        head: &mut usize,
        periods: &[usize],
        offsets: &[usize],
        weights: &[Self],
        fiddles: &[Self],
        twiddles: &[Self],
        outputs: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        a: Self,
        b: Self,
    ) {
        crate::rattle_bridge::base_windowed_block_f64(
            samples, inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dfts,
            size, a, b,
        );
    }

    #[cfg(feature = "rattle")]
    fn rattle_base_rect_block(
        samples: &[Self],
        inputs: &mut [Self],
        head: &mut usize,
        periods: &[usize],
        offsets: &[usize],
        weights: &[Self],
        fiddles: &[Self],
        twiddles: &[Self],
        outputs: &mut [Self],
        dfts: &mut [Self],
        size: usize,
    ) {
        crate::rattle_bridge::base_rect_block_f64(
            samples, inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dfts,
            size,
        );
    }

    #[cfg(feature = "rattle")]
    fn rattle_base_iqdft_block(
        twiddles: &[Self],
        dfts: &[Self],
        samples: &mut [Self],
        size: usize,
    ) {
        crate::rattle_bridge::base_iqdft_block_f64(twiddles, dfts, samples, size);
    }

    #[cfg(feature = "rattle")]
    fn rattle_opt_windowed_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_soa: &[Self],
        tw_soa: &[Self],
        out_soa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
        a: Self,
        b: Self,
    ) {
        crate::rattle_bridge::opt_windowed_block_f64(
            samples,
            inputs_mirrored,
            head,
            pos_left,
            pos_right,
            weights,
            fid_soa,
            tw_soa,
            out_soa,
            dfts,
            size,
            in_len,
            a,
            b,
        );
    }

    #[cfg(feature = "rattle")]
    fn rattle_opt_rect_block(
        samples: &[Self],
        inputs_mirrored: &mut [Self],
        head: &mut usize,
        pos_left: &[usize],
        pos_right: &[usize],
        weights: &[Self],
        fid_soa: &[Self],
        tw_soa: &[Self],
        out_soa: &mut [Self],
        dfts: &mut [Self],
        size: usize,
        in_len: usize,
    ) {
        crate::rattle_bridge::opt_rect_block_f64(
            samples,
            inputs_mirrored,
            head,
            pos_left,
            pos_right,
            weights,
            fid_soa,
            tw_soa,
            out_soa,
            dfts,
            size,
            in_len,
        );
    }

    #[cfg(feature = "rattle")]
    fn rattle_opt_iqdft_block(tw_soa: &[Self], dfts: &[Self], samples: &mut [Self], size: usize) {
        crate::rattle_bridge::opt_iqdft_block_f64(tw_soa, dfts, samples, size);
    }
}

/// Complex number with interleaved `[re, im]` layout matching `num_complex::Complex<F>`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex<F> {
    pub re: F,
    pub im: F,
}

impl<F: QdftFloat> Complex<F> {
    #[inline]
    pub const fn new(re: F, im: F) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn zero() -> Self {
        Self {
            re: F::zero(),
            im: F::zero(),
        }
    }

    /// Construct from polar coordinates matching `num_complex::Complex::from_polar`.
    #[inline]
    pub fn from_polar(r: F, theta: F) -> Self {
        Self {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    /// Euclidean magnitude matching `num_complex::Complex::norm`.
    #[inline]
    pub fn norm(self) -> F {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl<F: QdftFloat> Add for Complex<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<F: QdftFloat> Sub for Complex<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<F: QdftFloat> Sub<F> for Complex<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        Self {
            re: self.re - rhs,
            im: self.im,
        }
    }
}

impl<F: QdftFloat> Mul<Complex<F>> for Complex<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<F: QdftFloat> Mul<F> for Complex<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

/// Read logical index `pos` (where `0` is oldest and `len - 1` is newest) from ring buffer.
#[inline]
fn ring_get<T: Copy>(inputs: &[T], head: usize, pos: usize) -> T {
    let len = inputs.len();
    let idx = head + pos;
    let wrapped = if idx >= len { idx - len } else { idx };
    inputs[wrapped]
}

/// Narrow slice-oriented forward windowed QDFT hot kernel (one sample step).
#[inline]
pub fn qdft_windowed_step<T, F>(
    inputs: &[T],
    head: usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[F],
    fiddles: &[Complex<F>],
    twiddles: &[Complex<F>],
    outputs: &mut [Complex<F>],
    dft: &mut [Complex<F>],
    a: F,
    b: F,
) where
    T: QdftFloat + CastFrom<F>,
    F: QdftFloat + CastFrom<T> + CastFrom<f64>,
{
    let size = dft.len();
    assert_eq!(periods.len(), size);
    assert_eq!(offsets.len(), size);
    assert_eq!(weights.len(), size);
    assert_eq!(fiddles.len(), size * 3);
    assert_eq!(twiddles.len(), size * 3);
    assert_eq!(outputs.len(), size * 3);

    let mut i = 0;
    let mut j = 1;

    while i < size {
        let period = periods[i];
        let offset = offsets[i];
        let weight = weights[i];

        let left = F::cast(ring_get(inputs, head, offset + period));
        let right = F::cast(ring_get(inputs, head, offset));

        let k0 = j - 1;
        let k1 = j;
        let k2 = j + 1;

        let d0 = (fiddles[k0] * left - right) * weight;
        let d1 = (fiddles[k1] * left - right) * weight;
        let d2 = (fiddles[k2] * left - right) * weight;

        outputs[k0] = twiddles[k0] * (outputs[k0] + d0);
        outputs[k1] = twiddles[k1] * (outputs[k1] + d1);
        outputs[k2] = twiddles[k2] * (outputs[k2] + d2);

        dft[i] = outputs[k1] * a + (outputs[k0] + outputs[k2]) * b;

        i += 1;
        j += 3;
    }
}

/// Narrow slice-oriented forward rectangular (unwindowed) QDFT hot kernel (one sample step).
#[inline]
pub fn qdft_rect_step<T, F>(
    inputs: &[T],
    head: usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[F],
    fiddles: &[Complex<F>],
    twiddles: &[Complex<F>],
    outputs: &mut [Complex<F>],
    dft: &mut [Complex<F>],
) where
    T: QdftFloat + CastFrom<F>,
    F: QdftFloat + CastFrom<T> + CastFrom<f64>,
{
    let size = dft.len();
    assert_eq!(periods.len(), size);
    assert_eq!(offsets.len(), size);
    assert_eq!(weights.len(), size);
    assert_eq!(fiddles.len(), size * 3);
    assert_eq!(twiddles.len(), size * 3);
    assert_eq!(outputs.len(), size * 3);

    let mut i = 0;
    let mut j = 1;

    while i < size {
        let period = periods[i];
        let offset = offsets[i];
        let weight = weights[i];

        let fiddle = fiddles[j];
        let twiddle = twiddles[j];

        let left = F::cast(ring_get(inputs, head, offset + period));
        let right = F::cast(ring_get(inputs, head, offset));

        let delta = (fiddle * left - right) * weight;

        outputs[j] = twiddle * (outputs[j] + delta);
        dft[i] = outputs[j];

        i += 1;
        j += 3;
    }
}

/// Narrow slice-oriented inverse QDFT hot kernel (one sample step).
#[inline]
pub fn iqdft_step<T, F>(twiddles: &[Complex<F>], dft: &[Complex<F>]) -> T
where
    T: QdftFloat + CastFrom<F>,
    F: QdftFloat + CastFrom<T> + CastFrom<f64>,
{
    let size = dft.len();
    assert_eq!(twiddles.len(), size * 3);

    let mut result = F::zero();
    let mut i = 0;
    let mut j = 1;

    while i < size {
        result = result + (dft[i] * twiddles[j]).re;
        i += 1;
        j += 3;
    }

    T::cast(result)
}

/// Monomorphic `f64`/`f64` windowed forward kernel boundary for Stage 3 Rattle extraction.
#[allow(clippy::too_many_arguments)]
pub fn qdft_windowed_step_f64(
    inputs: &[f64],
    head: usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f64],
    fiddles: &[Complex<f64>],
    twiddles: &[Complex<f64>],
    outputs: &mut [Complex<f64>],
    dft: &mut [Complex<f64>],
    a: f64,
    b: f64,
) {
    qdft_windowed_step(
        inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dft, a, b,
    );
}

/// Monomorphic `f64`/`f64` rectangular forward kernel boundary for Stage 3 Rattle extraction.
#[allow(clippy::too_many_arguments)]
pub fn qdft_rect_step_f64(
    inputs: &[f64],
    head: usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f64],
    fiddles: &[Complex<f64>],
    twiddles: &[Complex<f64>],
    outputs: &mut [Complex<f64>],
    dft: &mut [Complex<f64>],
) {
    qdft_rect_step(
        inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dft,
    );
}

/// Monomorphic `f64`/`f64` inverse kernel boundary for Stage 3 Rattle extraction.
pub fn iqdft_step_f64(twiddles: &[Complex<f64>], dft: &[Complex<f64>]) -> f64 {
    iqdft_step(twiddles, dft)
}

/// Monomorphic `f32`/`f32` windowed forward kernel boundary for Stage 3 Rattle extraction.
#[allow(clippy::too_many_arguments)]
pub fn qdft_windowed_step_f32(
    inputs: &[f32],
    head: usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f32],
    fiddles: &[Complex<f32>],
    twiddles: &[Complex<f32>],
    outputs: &mut [Complex<f32>],
    dft: &mut [Complex<f32>],
    a: f32,
    b: f32,
) {
    qdft_windowed_step(
        inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dft, a, b,
    );
}

/// Monomorphic `f32`/`f32` rectangular forward kernel boundary for Stage 3 Rattle extraction.
#[allow(clippy::too_many_arguments)]
pub fn qdft_rect_step_f32(
    inputs: &[f32],
    head: usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f32],
    fiddles: &[Complex<f32>],
    twiddles: &[Complex<f32>],
    outputs: &mut [Complex<f32>],
    dft: &mut [Complex<f32>],
) {
    qdft_rect_step(
        inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dft,
    );
}

/// Monomorphic `f32`/`f32` inverse kernel boundary for Stage 3 Rattle extraction.
pub fn iqdft_step_f32(twiddles: &[Complex<f32>], dft: &[Complex<f32>]) -> f32 {
    iqdft_step(twiddles, dft)
}

/// Monomorphic `f32`/`f64` windowed forward kernel boundary for Stage 3 Rattle extraction.
#[allow(clippy::too_many_arguments)]
pub fn qdft_windowed_step_f32_f64(
    inputs: &[f32],
    head: usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f64],
    fiddles: &[Complex<f64>],
    twiddles: &[Complex<f64>],
    outputs: &mut [Complex<f64>],
    dft: &mut [Complex<f64>],
    a: f64,
    b: f64,
) {
    qdft_windowed_step(
        inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dft, a, b,
    );
}

/// Monomorphic `f32`/`f64` rectangular forward kernel boundary for Stage 3 Rattle extraction.
#[allow(clippy::too_many_arguments)]
pub fn qdft_rect_step_f32_f64(
    inputs: &[f32],
    head: usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f64],
    fiddles: &[Complex<f64>],
    twiddles: &[Complex<f64>],
    outputs: &mut [Complex<f64>],
    dft: &mut [Complex<f64>],
) {
    qdft_rect_step(
        inputs, head, periods, offsets, weights, fiddles, twiddles, outputs, dft,
    );
}

/// Monomorphic `f32`/`f64` inverse kernel boundary for Stage 3 Rattle extraction.
pub fn iqdft_step_f32_f64(twiddles: &[Complex<f64>], dft: &[Complex<f64>]) -> f32 {
    iqdft_step(twiddles, dft)
}

/// Constant-Q Sliding Discrete Fourier Transform (QDFT).
///
/// - `T` - Time-domain scalar sample type (`f32` or `f64`).
/// - `F` - Frequency-domain complex component type (`f32` or `f64`).
pub struct QDFT<T, F>
where
    T: QdftFloat + CastFrom<F>,
    F: QdftFloat + CastFrom<T> + CastFrom<f64>,
{
    samplerate: f64,
    bandwidth: (f64, f64),
    resolution: f64,
    quality: f64,
    latency: f64,
    window: Option<(f64, f64)>,
    size: usize,
    frequencies: Vec<f64>,
    qualities: Vec<f64>,
    latencies: Vec<f64>,
    periods: Vec<usize>,
    offsets: Vec<usize>,
    weights: Vec<F>,
    fiddles: Vec<Complex<F>>,
    twiddles: Vec<Complex<F>>,
    inputs: Vec<T>,
    head: usize,
    outputs: Vec<Complex<F>>,
    pos_left: Vec<usize>,
    pos_right: Vec<usize>,
    inputs_mirrored: Vec<F>,
    fid_soa: Vec<F>,
    tw_soa: Vec<F>,
    out_soa: Vec<F>,
    tw1_interleaved: Vec<F>,
    sample_scratch: Vec<F>,
}

#[inline]
fn complex_slice_as_flat<F>(slice: &[Complex<F>]) -> &[F] {
    debug_assert_eq!(
        std::mem::size_of::<Complex<F>>(),
        2 * std::mem::size_of::<F>()
    );
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<F>(), slice.len() * 2) }
}

#[inline]
fn complex_slice_as_flat_mut<F>(slice: &mut [Complex<F>]) -> &mut [F] {
    debug_assert_eq!(
        std::mem::size_of::<Complex<F>>(),
        2 * std::mem::size_of::<F>()
    );
    unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<F>(), slice.len() * 2) }
}

pub type QDFT32 = QDFT<f32, f64>;
pub type QDFT64 = QDFT<f64, f64>;

impl<T, F> QDFT<T, F>
where
    T: QdftFloat + CastFrom<F>,
    F: QdftFloat + CastFrom<T> + CastFrom<f64>,
{
    /// Returns a new QDFT plan instance for the specified parameters.
    ///
    /// - `samplerate` - Sample rate in hertz.
    /// - `bandwidth`  - Lowest and highest frequency in hertz to be resolved.
    /// - `resolution` - Octave resolution, e.g. number of DFT bins per octave.
    /// - `quality`    - Bandwidth offset for determining filter lengths (`< 0` enables ERB).
    /// - `latency`    - Analysis latency adjustment between `-1` and `+1`.
    /// - `window`     - Cosine family window coeffs, e.g. `Some((0.5, -0.5))` for Hann, `None` for Rect.
    pub fn new(
        samplerate: f64,
        bandwidth: (f64, f64),
        resolution: f64,
        quality: f64,
        latency: f64,
        window: Option<(f64, f64)>,
    ) -> Self {
        let size = f64::ceil(resolution * f64::log2(bandwidth.1 / bandwidth.0)) as usize;

        let alpha = f64::powf(2.0, 1.0 / resolution) - 1.0;
        let beta = if quality < 0.0 {
            alpha * 24.7 / 0.108
        } else {
            quality
        };

        let mut frequencies = vec![0.0_f64; size];
        let mut qualities = vec![0.0_f64; size];
        let mut latencies = vec![0.0_f64; size];
        let mut periods = vec![0_usize; size];
        let mut offsets = vec![0_usize; size];
        let mut weights = vec![F::zero(); size];

        for i in 0..size {
            let frequency = bandwidth.0 * f64::powf(2.0, (i as f64) / resolution);
            frequencies[i] = frequency;

            let q = frequency / (alpha * frequency + beta);
            qualities[i] = q;

            let period = f64::ceil(q * samplerate / frequency);
            periods[i] = period as usize;

            let offset = f64::ceil(
                ((periods[0] as f64) - period) * f64::clamp(latency * 0.5 + 0.5, 0.0, 1.0),
            );
            offsets[i] = offset as usize;

            let lat = (periods[0] as f64 - offset) / samplerate;
            latencies[i] = lat;

            let weight = F::one() / F::cast(period);
            weights[i] = weight;
        }

        let mut fiddles = vec![Complex::<F>::zero(); size * 3];
        let mut twiddles = vec![Complex::<F>::zero(); size * 3];

        for k in [-1_isize, 0, 1] {
            let pi = std::f64::consts::PI;

            let mut i = 0;
            let mut j = 1_isize;

            while i < size {
                let q = qualities[i];
                let period = periods[i] as f64;

                let fiddle =
                    Complex::<F>::from_polar(F::one(), F::cast(-2.0 * pi * (q + (k as f64))));
                fiddles[(j + k) as usize] = fiddle;

                let twiddle = Complex::<F>::from_polar(
                    F::one(),
                    F::cast(2.0 * pi * (q + (k as f64)) / period),
                );
                twiddles[(j + k) as usize] = twiddle;

                i += 1;
                j += 3;
            }
        }

        let in_len = periods[0] + 1;
        let inputs = vec![T::zero(); in_len];
        let outputs = vec![Complex::<F>::zero(); size * 3];

        let mut pos_left = vec![0_usize; size];
        let mut pos_right = vec![0_usize; size];
        for i in 0..size {
            pos_left[i] = offsets[i] + periods[i];
            pos_right[i] = offsets[i];
        }

        let inputs_mirrored = vec![F::zero(); in_len * 2];
        let mut fid_soa = vec![F::zero(); size * 6];
        let mut tw_soa = vec![F::zero(); size * 6];
        let mut tw1_interleaved = vec![F::zero(); size * 2];
        let w_tile = F::simd_tile_width();
        let mut i = 0;
        while i + w_tile <= size {
            let base = i * 6;
            for l in 0..w_tile {
                let bin = i + l;
                let f0 = fiddles[bin * 3];
                let f1 = fiddles[bin * 3 + 1];
                let f2 = fiddles[bin * 3 + 2];
                fid_soa[base + l] = f0.re;
                fid_soa[base + w_tile + l] = f0.im;
                fid_soa[base + w_tile * 2 + l] = f2.re;
                fid_soa[base + w_tile * 3 + l] = f2.im;
                fid_soa[base + w_tile * 4 + l] = f1.re;
                fid_soa[base + w_tile * 5 + l] = f1.im;

                let t0 = twiddles[bin * 3];
                let t1 = twiddles[bin * 3 + 1];
                let t2 = twiddles[bin * 3 + 2];
                tw_soa[base + l] = t0.re;
                tw_soa[base + w_tile + l] = t0.im;
                tw_soa[base + w_tile * 2 + l] = t2.re;
                tw_soa[base + w_tile * 3 + l] = t2.im;
                tw_soa[base + w_tile * 4 + l] = t1.re;
                tw_soa[base + w_tile * 5 + l] = t1.im;
            }
            i += w_tile;
        }
        while i < size {
            let base = i * 6;
            let f0 = fiddles[i * 3];
            let f1 = fiddles[i * 3 + 1];
            let f2 = fiddles[i * 3 + 2];
            fid_soa[base] = f0.re;
            fid_soa[base + 1] = f0.im;
            fid_soa[base + 2] = f2.re;
            fid_soa[base + 3] = f2.im;
            fid_soa[base + 4] = f1.re;
            fid_soa[base + 5] = f1.im;

            let t0 = twiddles[i * 3];
            let t1 = twiddles[i * 3 + 1];
            let t2 = twiddles[i * 3 + 2];
            tw_soa[base] = t0.re;
            tw_soa[base + 1] = t0.im;
            tw_soa[base + 2] = t2.re;
            tw_soa[base + 3] = t2.im;
            tw_soa[base + 4] = t1.re;
            tw_soa[base + 5] = t1.im;
            i += 1;
        }
        for bin in 0..size {
            let t1 = twiddles[bin * 3 + 1];
            tw1_interleaved[bin * 2] = t1.re;
            tw1_interleaved[bin * 2 + 1] = t1.im;
        }
        let out_soa = vec![F::zero(); size * 6];

        QDFT {
            samplerate,
            bandwidth,
            resolution,
            quality,
            latency,
            window,
            size,
            frequencies,
            qualities,
            latencies,
            periods,
            offsets,
            weights,
            fiddles,
            twiddles,
            inputs,
            head: 0,
            outputs,
            pos_left,
            pos_right,
            inputs_mirrored,
            fid_soa,
            tw_soa,
            out_soa,
            tw1_interleaved,
            sample_scratch: Vec::new(),
        }
    }

    /// Returns the number of DFT bins derived from `bandwidth` and `resolution`.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Returns the sample rate in hertz.
    pub fn samplerate(&self) -> f64 {
        self.samplerate
    }

    /// Returns the lowest and highest frequency in hertz to be resolved.
    pub fn bandwidth(&self) -> (f64, f64) {
        self.bandwidth
    }

    /// Returns the octave resolution (DFT bins per octave).
    pub fn resolution(&self) -> f64 {
        self.resolution
    }

    /// Returns the bandwidth offset for determining filter lengths.
    pub fn quality(&self) -> f64 {
        self.quality
    }

    /// Returns the analysis latency factor.
    pub fn latency(&self) -> f64 {
        self.latency
    }

    /// Returns frequency values in hertz of the individual DFT bins.
    pub fn frequencies(&self) -> &[f64] {
        self.frequencies.as_slice()
    }

    /// Returns Q-factors (relative frequency resolution) of the individual DFT bins.
    pub fn qualities(&self) -> &[f64] {
        self.qualities.as_slice()
    }

    /// Returns latency values in seconds of the individual DFT bins.
    pub fn latencies(&self) -> &[f64] {
        self.latencies.as_slice()
    }

    /// Returns filter window lengths (periods in samples) of the individual DFT bins.
    pub fn periods(&self) -> &[usize] {
        self.periods.as_slice()
    }

    /// Returns input delay-line offsets (in samples) of the individual DFT bins.
    pub fn offsets(&self) -> &[usize] {
        self.offsets.as_slice()
    }

    /// Returns normalization weights (`1 / period`) of the individual DFT bins.
    pub fn weights(&self) -> &[F] {
        self.weights.as_slice()
    }

    /// Returns precomputed fiddle factors (`size * 3`).
    pub fn fiddles(&self) -> &[Complex<F>] {
        self.fiddles.as_slice()
    }

    /// Returns precomputed twiddle factors (`size * 3`).
    pub fn twiddles(&self) -> &[Complex<F>] {
        self.twiddles.as_slice()
    }

    /// Returns the cosine family window coeffs, e.g. `Some((0.5, -0.5))` for Hann.
    pub fn window(&self) -> Option<(f64, f64)> {
        self.window
    }

    /// Clear delay line and recursive DFT state back to exact zero without reallocating.
    pub fn reset(&mut self) {
        self.inputs.fill(T::zero());
        self.inputs_mirrored.fill(F::zero());
        self.head = 0;
        self.outputs.fill(Complex::<F>::zero());
        self.out_soa.fill(F::zero());
    }

    /// Estimate the DFT vector for a single sample.
    pub fn qdft_scalar(&mut self, sample: &T, dft: &mut [Complex<F>]) {
        assert_eq!(dft.len(), self.size);
        #[cfg(feature = "rattle")]
        {
            let sel = crate::rattle_bridge::QdftSelector::active();
            if sel.is_opt() {
                let s = [F::cast(*sample)];
                let in_len = self.inputs.len();
                let dft_flat = complex_slice_as_flat_mut(dft);
                if let Some(w) = self.window {
                    F::rattle_opt_windowed_block(
                        &s,
                        &mut self.inputs_mirrored,
                        &mut self.head,
                        &self.pos_left,
                        &self.pos_right,
                        &self.weights,
                        &self.fid_soa,
                        &self.tw_soa,
                        &mut self.out_soa,
                        dft_flat,
                        self.size,
                        in_len,
                        F::cast(w.0),
                        F::cast(w.1 / 2.0),
                    );
                } else {
                    F::rattle_opt_rect_block(
                        &s,
                        &mut self.inputs_mirrored,
                        &mut self.head,
                        &self.pos_left,
                        &self.pos_right,
                        &self.weights,
                        &self.fid_soa,
                        &self.tw_soa,
                        &mut self.out_soa,
                        dft_flat,
                        self.size,
                        in_len,
                    );
                }
                return;
            }
            if sel.is_base() {
                let s = [F::cast(*sample)];
                let in_len = self.inputs.len();
                let fiddles_flat = complex_slice_as_flat(&self.fiddles);
                let twiddles_flat = complex_slice_as_flat(&self.twiddles);
                let outputs_flat = complex_slice_as_flat_mut(&mut self.outputs);
                let dft_flat = complex_slice_as_flat_mut(dft);
                if let Some(w) = self.window {
                    F::rattle_base_windowed_block(
                        &s,
                        &mut self.inputs_mirrored[..in_len],
                        &mut self.head,
                        &self.periods,
                        &self.offsets,
                        &self.weights,
                        fiddles_flat,
                        twiddles_flat,
                        outputs_flat,
                        dft_flat,
                        self.size,
                        F::cast(w.0),
                        F::cast(w.1 / 2.0),
                    );
                } else {
                    F::rattle_base_rect_block(
                        &s,
                        &mut self.inputs_mirrored[..in_len],
                        &mut self.head,
                        &self.periods,
                        &self.offsets,
                        &self.weights,
                        fiddles_flat,
                        twiddles_flat,
                        outputs_flat,
                        dft_flat,
                        self.size,
                    );
                }
                return;
            }
        }
        let s = [F::cast(*sample)];
        let in_len = self.inputs.len();
        let dft_flat = complex_slice_as_flat_mut(dft);
        if let Some(w) = self.window {
            F::rust_opt_windowed_block(
                &s,
                &mut self.inputs_mirrored,
                &mut self.head,
                &self.pos_left,
                &self.pos_right,
                &self.weights,
                &self.fid_soa,
                &self.tw_soa,
                &mut self.out_soa,
                dft_flat,
                self.size,
                in_len,
                F::cast(w.0),
                F::cast(w.1 / 2.0),
            );
        } else {
            F::rust_opt_rect_block(
                &s,
                &mut self.inputs_mirrored,
                &mut self.head,
                &self.pos_left,
                &self.pos_right,
                &self.weights,
                &self.fid_soa,
                &self.tw_soa,
                &mut self.out_soa,
                dft_flat,
                self.size,
                in_len,
            );
        }
    }

    /// Synthesize a single sample from the given DFT vector.
    pub fn iqdft_scalar(&mut self, dft: &[Complex<F>], sample: &mut T) {
        assert_eq!(dft.len(), self.size);
        #[cfg(feature = "rattle")]
        {
            let sel = crate::rattle_bridge::QdftSelector::active();
            if sel.is_opt() {
                let mut out = [F::zero()];
                let dft_flat = complex_slice_as_flat(dft);
                F::rattle_opt_iqdft_block(&self.tw1_interleaved, dft_flat, &mut out, self.size);
                *sample = T::cast(out[0]);
                return;
            }
            if sel.is_base() {
                let mut out = [F::zero()];
                let tw_flat = complex_slice_as_flat(&self.twiddles);
                let dft_flat = complex_slice_as_flat(dft);
                F::rattle_base_iqdft_block(tw_flat, dft_flat, &mut out, self.size);
                *sample = T::cast(out[0]);
                return;
            }
        }
        let mut out = [F::zero()];
        let dft_flat = complex_slice_as_flat(dft);
        F::rust_opt_iqdft_block(&self.tw1_interleaved, dft_flat, &mut out, self.size);
        *sample = T::cast(out[0]);
    }

    /// Estimate the DFT matrix for the given sample array.
    #[inline]
    pub fn qdft_vector(&mut self, samples: &[T], dfts: &mut [Complex<F>]) {
        assert_eq!(dfts.len(), samples.len() * self.size);
        #[cfg(feature = "rattle")]
        {
            let sel = crate::rattle_bridge::QdftSelector::active();
            if sel.is_opt() {
                let in_len = self.inputs.len();
                let dfts_flat = complex_slice_as_flat_mut(dfts);
                let size = self.size;
                let window = self.window;
                let inputs_mirrored = &mut self.inputs_mirrored;
                let head = &mut self.head;
                let pos_left = &self.pos_left;
                let pos_right = &self.pos_right;
                let weights = &self.weights;
                let fid_soa = &self.fid_soa;
                let tw_soa = &self.tw_soa;
                let out_soa = &mut self.out_soa;
                F::with_cast_slice(samples, &mut self.sample_scratch, |s_f| {
                    if let Some(w) = window {
                        F::rattle_opt_windowed_block(
                            s_f,
                            inputs_mirrored,
                            head,
                            pos_left,
                            pos_right,
                            weights,
                            fid_soa,
                            tw_soa,
                            out_soa,
                            dfts_flat,
                            size,
                            in_len,
                            F::cast(w.0),
                            F::cast(w.1 / 2.0),
                        );
                    } else {
                        F::rattle_opt_rect_block(
                            s_f,
                            inputs_mirrored,
                            head,
                            pos_left,
                            pos_right,
                            weights,
                            fid_soa,
                            tw_soa,
                            out_soa,
                            dfts_flat,
                            size,
                            in_len,
                        );
                    }
                });
                return;
            }
            if sel.is_base() {
                let in_len = self.inputs.len();
                let fiddles_flat = complex_slice_as_flat(&self.fiddles);
                let twiddles_flat = complex_slice_as_flat(&self.twiddles);
                let outputs_flat = complex_slice_as_flat_mut(&mut self.outputs);
                let dfts_flat = complex_slice_as_flat_mut(dfts);
                let size = self.size;
                let window = self.window;
                let inputs_buf = &mut self.inputs_mirrored[..in_len];
                let head = &mut self.head;
                let periods = &self.periods;
                let offsets = &self.offsets;
                let weights = &self.weights;
                F::with_cast_slice(samples, &mut self.sample_scratch, |s_f| {
                    if let Some(w) = window {
                        F::rattle_base_windowed_block(
                            s_f,
                            inputs_buf,
                            head,
                            periods,
                            offsets,
                            weights,
                            fiddles_flat,
                            twiddles_flat,
                            outputs_flat,
                            dfts_flat,
                            size,
                            F::cast(w.0),
                            F::cast(w.1 / 2.0),
                        );
                    } else {
                        F::rattle_base_rect_block(
                            s_f,
                            inputs_buf,
                            head,
                            periods,
                            offsets,
                            weights,
                            fiddles_flat,
                            twiddles_flat,
                            outputs_flat,
                            dfts_flat,
                            size,
                        );
                    }
                });
                return;
            }
        }
        let in_len = self.inputs.len();
        let dfts_flat = complex_slice_as_flat_mut(dfts);
        let size = self.size;
        let window = self.window;
        let inputs_mirrored = &mut self.inputs_mirrored;
        let head = &mut self.head;
        let pos_left = &self.pos_left;
        let pos_right = &self.pos_right;
        let weights = &self.weights;
        let fid_soa = &self.fid_soa;
        let tw_soa = &self.tw_soa;
        let out_soa = &mut self.out_soa;
        F::with_cast_slice(samples, &mut self.sample_scratch, |s_f| {
            if let Some(w) = window {
                F::rust_opt_windowed_block(
                    s_f,
                    inputs_mirrored,
                    head,
                    pos_left,
                    pos_right,
                    weights,
                    fid_soa,
                    tw_soa,
                    out_soa,
                    dfts_flat,
                    size,
                    in_len,
                    F::cast(w.0),
                    F::cast(w.1 / 2.0),
                );
            } else {
                F::rust_opt_rect_block(
                    s_f,
                    inputs_mirrored,
                    head,
                    pos_left,
                    pos_right,
                    weights,
                    fid_soa,
                    tw_soa,
                    out_soa,
                    dfts_flat,
                    size,
                    in_len,
                );
            }
        });
    }

    /// Synthesize the sample array from the given DFT matrix.
    #[inline]
    pub fn iqdft_vector(&mut self, dfts: &[Complex<F>], samples: &mut [T]) {
        assert_eq!(dfts.len(), samples.len() * self.size);
        #[cfg(feature = "rattle")]
        {
            let sel = crate::rattle_bridge::QdftSelector::active();
            if sel.is_opt() {
                let dfts_flat = complex_slice_as_flat(dfts);
                let tw1_interleaved = &self.tw1_interleaved;
                let size = self.size;
                F::with_cast_slice_mut(samples, &mut self.sample_scratch, |out_f| {
                    F::rattle_opt_iqdft_block(tw1_interleaved, dfts_flat, out_f, size);
                });
                return;
            }
            if sel.is_base() {
                let tw_flat = complex_slice_as_flat(&self.twiddles);
                let dfts_flat = complex_slice_as_flat(dfts);
                let size = self.size;
                F::with_cast_slice_mut(samples, &mut self.sample_scratch, |out_f| {
                    F::rattle_base_iqdft_block(tw_flat, dfts_flat, out_f, size);
                });
                return;
            }
        }
        let dfts_flat = complex_slice_as_flat(dfts);
        let tw1_interleaved = &self.tw1_interleaved;
        let size = self.size;
        F::with_cast_slice_mut(samples, &mut self.sample_scratch, |out_f| {
            F::rust_opt_iqdft_block(tw1_interleaved, dfts_flat, out_f, size);
        });
    }

    /// Estimate the DFT matrix for the given sample array (shortcut for [`Self::qdft_vector`]).
    #[inline]
    pub fn qdft(&mut self, samples: &[T], dfts: &mut [Complex<F>]) {
        self.qdft_vector(samples, dfts);
    }

    /// Synthesize the sample array from the given DFT matrix (shortcut for [`Self::iqdft_vector`]).
    #[inline]
    pub fn iqdft(&mut self, dfts: &[Complex<F>], samples: &mut [T]) {
        self.iqdft_vector(dfts, samples);
    }
}

// ============================================================================
// Stage 5 Bucket A pure-Rust backported kernels (zero Rattle dependency):
//   - AoSoA-4 (`f64`) / AoSoA-8 (`f32`) split-complex layout
//   - Mirrored circular delay buffer (`2 * in_len`) + precomputed `(pos_left, pos_right)`
//   - Safe bounds-checked AVX2 (`#[target_feature(enable = "avx2")]`, NO FMA -> 0 ULP)
//     behind `is_x86_feature_detected!("avx2")` + portable scalar fallback
//   - Contiguous 4-frame tiled `iqdft` breaking the `vaddsd`/`vaddss` latency wall
// ============================================================================

#[inline(always)]
fn scalar_subband_step_f64(
    left: f64,
    right: f64,
    w: f64,
    fid: &[f64],
    tw: &[f64],
    out: &mut [f64],
    off: usize,
) -> (f64, f64) {
    let dr = (fid[off] * left - right) * w;
    let di = (fid[off + 1] * left) * w;
    let sr = out[off] + dr;
    let si = out[off + 1] + di;
    let tr = tw[off];
    let ti = tw[off + 1];
    let or = tr * sr - ti * si;
    let oi = tr * si + ti * sr;
    out[off] = or;
    out[off + 1] = oi;
    (or, oi)
}

#[inline(always)]
fn scalar_subband_step_f32(
    left: f32,
    right: f32,
    w: f32,
    fid: &[f32],
    tw: &[f32],
    out: &mut [f32],
    off: usize,
) -> (f32, f32) {
    let dr = (fid[off] * left - right) * w;
    let di = (fid[off + 1] * left) * w;
    let sr = out[off] + dr;
    let si = out[off + 1] + di;
    let tr = tw[off];
    let ti = tw[off + 1];
    let or = tr * sr - ti * si;
    let oi = tr * si + ti * sr;
    out[off] = or;
    out[off + 1] = oi;
    (or, oi)
}

#[allow(clippy::too_many_arguments)]
fn rust_scalar_qdft_windowed_block_f64(
    samples: &[f64],
    inputs_mirrored: &mut [f64],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f64],
    fid_aosoa: &[f64],
    tw_aosoa: &[f64],
    out_aosoa: &mut [f64],
    dfts: &mut [f64],
    size: usize,
    in_len: usize,
    a: f64,
    b: f64,
) {
    assert_eq!(inputs_mirrored.len(), in_len * 2);
    assert_eq!(fid_aosoa.len(), size * 6);
    assert_eq!(tw_aosoa.len(), size * 6);
    assert_eq!(out_aosoa.len(), size * 6);
    assert_eq!(dfts.len(), samples.len() * size * 2);

    let frame_len = size * 2;
    let mut h = *head;
    for (t, &s_val) in samples.iter().enumerate() {
        inputs_mirrored[h] = s_val;
        inputs_mirrored[h + in_len] = s_val;
        h = if h + 1 == in_len { 0 } else { h + 1 };
        let inp_win = &inputs_mirrored[h..h + in_len];
        let frame = &mut dfts[t * frame_len..(t + 1) * frame_len];

        let mut i = 0;
        while i + 4 <= size {
            let base = i * 6;
            for l in 0..4 {
                let bin = i + l;
                let left = inp_win[pos_left[bin]];
                let right = inp_win[pos_right[bin]];
                let w = weights[bin];

                let d0r = (fid_aosoa[base + l] * left - right) * w;
                let d0i = (fid_aosoa[base + 4 + l] * left) * w;
                let s0r = out_aosoa[base + l] + d0r;
                let s0i = out_aosoa[base + 4 + l] + d0i;
                let o0r = tw_aosoa[base + l] * s0r - tw_aosoa[base + 4 + l] * s0i;
                let o0i = tw_aosoa[base + l] * s0i + tw_aosoa[base + 4 + l] * s0r;
                out_aosoa[base + l] = o0r;
                out_aosoa[base + 4 + l] = o0i;

                let d2r = (fid_aosoa[base + 8 + l] * left - right) * w;
                let d2i = (fid_aosoa[base + 12 + l] * left) * w;
                let s2r = out_aosoa[base + 8 + l] + d2r;
                let s2i = out_aosoa[base + 12 + l] + d2i;
                let o2r = tw_aosoa[base + 8 + l] * s2r - tw_aosoa[base + 12 + l] * s2i;
                let o2i = tw_aosoa[base + 8 + l] * s2i + tw_aosoa[base + 12 + l] * s2r;
                out_aosoa[base + 8 + l] = o2r;
                out_aosoa[base + 12 + l] = o2i;

                let d1r = (fid_aosoa[base + 16 + l] * left - right) * w;
                let d1i = (fid_aosoa[base + 20 + l] * left) * w;
                let s1r = out_aosoa[base + 16 + l] + d1r;
                let s1i = out_aosoa[base + 20 + l] + d1i;
                let o1r = tw_aosoa[base + 16 + l] * s1r - tw_aosoa[base + 20 + l] * s1i;
                let o1i = tw_aosoa[base + 16 + l] * s1i + tw_aosoa[base + 20 + l] * s1r;
                out_aosoa[base + 16 + l] = o1r;
                out_aosoa[base + 20 + l] = o1i;

                frame[bin * 2] = o1r * a + (o0r + o2r) * b;
                frame[bin * 2 + 1] = o1i * a + (o0i + o2i) * b;
            }
            i += 4;
        }
        while i < size {
            let left = inp_win[pos_left[i]];
            let right = inp_win[pos_right[i]];
            let w = weights[i];
            let base = i * 6;
            let (o0r, o0i) =
                scalar_subband_step_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base);
            let (o2r, o2i) =
                scalar_subband_step_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 2);
            let (o1r, o1i) =
                scalar_subband_step_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 4);
            frame[i * 2] = o1r * a + (o0r + o2r) * b;
            frame[i * 2 + 1] = o1i * a + (o0i + o2i) * b;
            i += 1;
        }
    }
    *head = h;
}

#[allow(clippy::too_many_arguments)]
fn rust_scalar_qdft_rect_block_f64(
    samples: &[f64],
    inputs_mirrored: &mut [f64],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f64],
    fid_aosoa: &[f64],
    tw_aosoa: &[f64],
    out_aosoa: &mut [f64],
    dfts: &mut [f64],
    size: usize,
    in_len: usize,
) {
    assert_eq!(inputs_mirrored.len(), in_len * 2);
    assert_eq!(fid_aosoa.len(), size * 6);
    assert_eq!(tw_aosoa.len(), size * 6);
    assert_eq!(out_aosoa.len(), size * 6);
    assert_eq!(dfts.len(), samples.len() * size * 2);

    let frame_len = size * 2;
    let mut h = *head;
    for (t, &s_val) in samples.iter().enumerate() {
        inputs_mirrored[h] = s_val;
        inputs_mirrored[h + in_len] = s_val;
        h = if h + 1 == in_len { 0 } else { h + 1 };
        let inp_win = &inputs_mirrored[h..h + in_len];
        let frame = &mut dfts[t * frame_len..(t + 1) * frame_len];

        let mut i = 0;
        while i + 4 <= size {
            let base = i * 6;
            for l in 0..4 {
                let bin = i + l;
                let left = inp_win[pos_left[bin]];
                let right = inp_win[pos_right[bin]];
                let w = weights[bin];
                let d1r = (fid_aosoa[base + 16 + l] * left - right) * w;
                let d1i = (fid_aosoa[base + 20 + l] * left) * w;
                let s1r = out_aosoa[base + 16 + l] + d1r;
                let s1i = out_aosoa[base + 20 + l] + d1i;
                let o1r = tw_aosoa[base + 16 + l] * s1r - tw_aosoa[base + 20 + l] * s1i;
                let o1i = tw_aosoa[base + 16 + l] * s1i + tw_aosoa[base + 20 + l] * s1r;
                out_aosoa[base + 16 + l] = o1r;
                out_aosoa[base + 20 + l] = o1i;
                frame[bin * 2] = o1r;
                frame[bin * 2 + 1] = o1i;
            }
            i += 4;
        }
        while i < size {
            let left = inp_win[pos_left[i]];
            let right = inp_win[pos_right[i]];
            let w = weights[i];
            let base = i * 6;
            let (r, m) =
                scalar_subband_step_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 4);
            frame[i * 2] = r;
            frame[i * 2 + 1] = m;
            i += 1;
        }
    }
    *head = h;
}

fn rust_scalar_iqdft_block_f64(
    tw1_interleaved: &[f64],
    dfts: &[f64],
    samples: &mut [f64],
    size: usize,
) {
    let frame_len = size * 2;
    assert_eq!(tw1_interleaved.len(), frame_len);
    assert_eq!(dfts.len(), samples.len() * frame_len);
    for (t, dst) in samples.iter_mut().enumerate() {
        let frame = &dfts[t * frame_len..(t + 1) * frame_len];
        let mut acc = 0.0_f64;
        let mut off = 0;
        while off < frame_len {
            acc += frame[off] * tw1_interleaved[off] - frame[off + 1] * tw1_interleaved[off + 1];
            off += 2;
        }
        *dst = acc;
    }
}

#[allow(clippy::too_many_arguments)]
fn rust_scalar_qdft_windowed_block_f32(
    samples: &[f32],
    inputs_mirrored: &mut [f32],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f32],
    fid_aosoa: &[f32],
    tw_aosoa: &[f32],
    out_aosoa: &mut [f32],
    dfts: &mut [f32],
    size: usize,
    in_len: usize,
    a: f32,
    b: f32,
) {
    assert_eq!(inputs_mirrored.len(), in_len * 2);
    assert_eq!(fid_aosoa.len(), size * 6);
    assert_eq!(tw_aosoa.len(), size * 6);
    assert_eq!(out_aosoa.len(), size * 6);
    assert_eq!(dfts.len(), samples.len() * size * 2);

    let frame_len = size * 2;
    let mut h = *head;
    for (t, &s_val) in samples.iter().enumerate() {
        inputs_mirrored[h] = s_val;
        inputs_mirrored[h + in_len] = s_val;
        h = if h + 1 == in_len { 0 } else { h + 1 };
        let inp_win = &inputs_mirrored[h..h + in_len];
        let frame = &mut dfts[t * frame_len..(t + 1) * frame_len];

        let mut i = 0;
        while i + 8 <= size {
            let base = i * 6;
            for l in 0..8 {
                let bin = i + l;
                let left = inp_win[pos_left[bin]];
                let right = inp_win[pos_right[bin]];
                let w = weights[bin];

                let d0r = (fid_aosoa[base + l] * left - right) * w;
                let d0i = (fid_aosoa[base + 8 + l] * left) * w;
                let s0r = out_aosoa[base + l] + d0r;
                let s0i = out_aosoa[base + 8 + l] + d0i;
                let o0r = tw_aosoa[base + l] * s0r - tw_aosoa[base + 8 + l] * s0i;
                let o0i = tw_aosoa[base + l] * s0i + tw_aosoa[base + 8 + l] * s0r;
                out_aosoa[base + l] = o0r;
                out_aosoa[base + 8 + l] = o0i;

                let d2r = (fid_aosoa[base + 16 + l] * left - right) * w;
                let d2i = (fid_aosoa[base + 24 + l] * left) * w;
                let s2r = out_aosoa[base + 16 + l] + d2r;
                let s2i = out_aosoa[base + 24 + l] + d2i;
                let o2r = tw_aosoa[base + 16 + l] * s2r - tw_aosoa[base + 24 + l] * s2i;
                let o2i = tw_aosoa[base + 16 + l] * s2i + tw_aosoa[base + 24 + l] * s2r;
                out_aosoa[base + 16 + l] = o2r;
                out_aosoa[base + 24 + l] = o2i;

                let d1r = (fid_aosoa[base + 32 + l] * left - right) * w;
                let d1i = (fid_aosoa[base + 40 + l] * left) * w;
                let s1r = out_aosoa[base + 32 + l] + d1r;
                let s1i = out_aosoa[base + 40 + l] + d1i;
                let o1r = tw_aosoa[base + 32 + l] * s1r - tw_aosoa[base + 40 + l] * s1i;
                let o1i = tw_aosoa[base + 32 + l] * s1i + tw_aosoa[base + 40 + l] * s1r;
                out_aosoa[base + 32 + l] = o1r;
                out_aosoa[base + 40 + l] = o1i;

                frame[bin * 2] = o1r * a + (o0r + o2r) * b;
                frame[bin * 2 + 1] = o1i * a + (o0i + o2i) * b;
            }
            i += 8;
        }
        while i < size {
            let left = inp_win[pos_left[i]];
            let right = inp_win[pos_right[i]];
            let w = weights[i];
            let base = i * 6;
            let (o0r, o0i) =
                scalar_subband_step_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base);
            let (o2r, o2i) =
                scalar_subband_step_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 2);
            let (o1r, o1i) =
                scalar_subband_step_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 4);
            frame[i * 2] = o1r * a + (o0r + o2r) * b;
            frame[i * 2 + 1] = o1i * a + (o0i + o2i) * b;
            i += 1;
        }
    }
    *head = h;
}

#[allow(clippy::too_many_arguments)]
fn rust_scalar_qdft_rect_block_f32(
    samples: &[f32],
    inputs_mirrored: &mut [f32],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f32],
    fid_aosoa: &[f32],
    tw_aosoa: &[f32],
    out_aosoa: &mut [f32],
    dfts: &mut [f32],
    size: usize,
    in_len: usize,
) {
    assert_eq!(inputs_mirrored.len(), in_len * 2);
    assert_eq!(fid_aosoa.len(), size * 6);
    assert_eq!(tw_aosoa.len(), size * 6);
    assert_eq!(out_aosoa.len(), size * 6);
    assert_eq!(dfts.len(), samples.len() * size * 2);

    let frame_len = size * 2;
    let mut h = *head;
    for (t, &s_val) in samples.iter().enumerate() {
        inputs_mirrored[h] = s_val;
        inputs_mirrored[h + in_len] = s_val;
        h = if h + 1 == in_len { 0 } else { h + 1 };
        let inp_win = &inputs_mirrored[h..h + in_len];
        let frame = &mut dfts[t * frame_len..(t + 1) * frame_len];

        let mut i = 0;
        while i + 8 <= size {
            let base = i * 6;
            for l in 0..8 {
                let bin = i + l;
                let left = inp_win[pos_left[bin]];
                let right = inp_win[pos_right[bin]];
                let w = weights[bin];
                let d1r = (fid_aosoa[base + 32 + l] * left - right) * w;
                let d1i = (fid_aosoa[base + 40 + l] * left) * w;
                let s1r = out_aosoa[base + 32 + l] + d1r;
                let s1i = out_aosoa[base + 40 + l] + d1i;
                let o1r = tw_aosoa[base + 32 + l] * s1r - tw_aosoa[base + 40 + l] * s1i;
                let o1i = tw_aosoa[base + 32 + l] * s1i + tw_aosoa[base + 40 + l] * s1r;
                out_aosoa[base + 32 + l] = o1r;
                out_aosoa[base + 40 + l] = o1i;
                frame[bin * 2] = o1r;
                frame[bin * 2 + 1] = o1i;
            }
            i += 8;
        }
        while i < size {
            let left = inp_win[pos_left[i]];
            let right = inp_win[pos_right[i]];
            let w = weights[i];
            let base = i * 6;
            let (r, m) =
                scalar_subband_step_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 4);
            frame[i * 2] = r;
            frame[i * 2 + 1] = m;
            i += 1;
        }
    }
    *head = h;
}

fn rust_scalar_iqdft_block_f32(
    tw1_interleaved: &[f32],
    dfts: &[f32],
    samples: &mut [f32],
    size: usize,
) {
    let frame_len = size * 2;
    assert_eq!(tw1_interleaved.len(), frame_len);
    assert_eq!(dfts.len(), samples.len() * frame_len);
    for (t, dst) in samples.iter_mut().enumerate() {
        let frame = &dfts[t * frame_len..(t + 1) * frame_len];
        let mut acc = 0.0_f32;
        let mut off = 0;
        while off < frame_len {
            acc += frame[off] * tw1_interleaved[off] - frame[off + 1] * tw1_interleaved[off + 1];
            off += 2;
        }
        *dst = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_subband4_f64(
    left: std::arch::x86_64::__m256d,
    right: std::arch::x86_64::__m256d,
    w: std::arch::x86_64::__m256d,
    fid: &[f64],
    tw: &[f64],
    out: &mut [f64],
    off: usize,
) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
    use std::arch::x86_64::*;
    unsafe {
        let fr = _mm256_loadu_pd(fid[off..off + 4].as_ptr());
        let fi = _mm256_loadu_pd(fid[off + 4..off + 8].as_ptr());
        let dr = _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(fr, left), right), w);
        let di = _mm256_mul_pd(_mm256_mul_pd(fi, left), w);
        let sr = _mm256_add_pd(_mm256_loadu_pd(out[off..off + 4].as_ptr()), dr);
        let si = _mm256_add_pd(_mm256_loadu_pd(out[off + 4..off + 8].as_ptr()), di);
        let tr = _mm256_loadu_pd(tw[off..off + 4].as_ptr());
        let ti = _mm256_loadu_pd(tw[off + 4..off + 8].as_ptr());
        let or = _mm256_sub_pd(_mm256_mul_pd(tr, sr), _mm256_mul_pd(ti, si));
        let oi = _mm256_add_pd(_mm256_mul_pd(tr, si), _mm256_mul_pd(ti, sr));
        _mm256_storeu_pd(out[off..off + 4].as_mut_ptr(), or);
        _mm256_storeu_pd(out[off + 4..off + 8].as_mut_ptr(), oi);
        (or, oi)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_store_interleaved4_f64(
    frame: &mut [f64],
    off: usize,
    re: std::arch::x86_64::__m256d,
    im: std::arch::x86_64::__m256d,
) {
    use std::arch::x86_64::*;
    unsafe {
        let lo = _mm256_unpacklo_pd(re, im);
        let hi = _mm256_unpackhi_pd(re, im);
        let p0 = _mm256_permute2f128_pd::<0x20>(lo, hi);
        let p1 = _mm256_permute2f128_pd::<0x31>(lo, hi);
        _mm256_storeu_pd(frame[off..off + 4].as_mut_ptr(), p0);
        _mm256_storeu_pd(frame[off + 4..off + 8].as_mut_ptr(), p1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn rust_avx2_qdft_windowed_block_f64(
    samples: &[f64],
    inputs_mirrored: &mut [f64],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f64],
    fid_aosoa: &[f64],
    tw_aosoa: &[f64],
    out_aosoa: &mut [f64],
    dfts: &mut [f64],
    size: usize,
    in_len: usize,
    a: f64,
    b: f64,
) {
    use std::arch::x86_64::*;
    assert_eq!(inputs_mirrored.len(), in_len * 2);
    assert_eq!(pos_left.len(), size);
    assert_eq!(pos_right.len(), size);
    assert_eq!(weights.len(), size);
    assert_eq!(fid_aosoa.len(), size * 6);
    assert_eq!(tw_aosoa.len(), size * 6);
    assert_eq!(out_aosoa.len(), size * 6);
    assert_eq!(dfts.len(), samples.len() * size * 2);

    let frame_len = size * 2;
    let va = _mm256_set1_pd(a);
    let vb = _mm256_set1_pd(b);
    let mut h = *head;

    for (t, &s_val) in samples.iter().enumerate() {
        inputs_mirrored[h] = s_val;
        inputs_mirrored[h + in_len] = s_val;
        h = if h + 1 == in_len { 0 } else { h + 1 };
        let inp_win = &inputs_mirrored[h..h + in_len];
        let frame = &mut dfts[t * frame_len..(t + 1) * frame_len];

        let mut i = 0;
        while i + 4 <= size {
            let left_arr = [
                inp_win[pos_left[i]],
                inp_win[pos_left[i + 1]],
                inp_win[pos_left[i + 2]],
                inp_win[pos_left[i + 3]],
            ];
            let right_arr = [
                inp_win[pos_right[i]],
                inp_win[pos_right[i + 1]],
                inp_win[pos_right[i + 2]],
                inp_win[pos_right[i + 3]],
            ];
            unsafe {
                let left = _mm256_loadu_pd(left_arr.as_ptr());
                let right = _mm256_loadu_pd(right_arr.as_ptr());
                let w = _mm256_loadu_pd(weights[i..i + 4].as_ptr());
                let base = i * 6;
                let (o0r, o0i) =
                    avx2_subband4_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base);
                let (o2r, o2i) =
                    avx2_subband4_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 8);
                let side_r = _mm256_mul_pd(_mm256_add_pd(o0r, o2r), vb);
                let side_i = _mm256_mul_pd(_mm256_add_pd(o0i, o2i), vb);
                let (o1r, o1i) =
                    avx2_subband4_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 16);
                let dr = _mm256_add_pd(_mm256_mul_pd(o1r, va), side_r);
                let di = _mm256_add_pd(_mm256_mul_pd(o1i, va), side_i);
                avx2_store_interleaved4_f64(frame, i * 2, dr, di);
            }
            i += 4;
        }
        while i < size {
            let left = inp_win[pos_left[i]];
            let right = inp_win[pos_right[i]];
            let w = weights[i];
            let base = i * 6;
            let (o0r, o0i) =
                scalar_subband_step_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base);
            let (o2r, o2i) =
                scalar_subband_step_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 2);
            let (o1r, o1i) =
                scalar_subband_step_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 4);
            frame[i * 2] = o1r * a + (o0r + o2r) * b;
            frame[i * 2 + 1] = o1i * a + (o0i + o2i) * b;
            i += 1;
        }
    }
    *head = h;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn rust_avx2_qdft_rect_block_f64(
    samples: &[f64],
    inputs_mirrored: &mut [f64],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f64],
    fid_aosoa: &[f64],
    tw_aosoa: &[f64],
    out_aosoa: &mut [f64],
    dfts: &mut [f64],
    size: usize,
    in_len: usize,
) {
    use std::arch::x86_64::*;
    assert_eq!(inputs_mirrored.len(), in_len * 2);
    assert_eq!(pos_left.len(), size);
    assert_eq!(pos_right.len(), size);
    assert_eq!(weights.len(), size);
    assert_eq!(fid_aosoa.len(), size * 6);
    assert_eq!(tw_aosoa.len(), size * 6);
    assert_eq!(out_aosoa.len(), size * 6);
    assert_eq!(dfts.len(), samples.len() * size * 2);

    let frame_len = size * 2;
    let mut h = *head;

    for (t, &s_val) in samples.iter().enumerate() {
        inputs_mirrored[h] = s_val;
        inputs_mirrored[h + in_len] = s_val;
        h = if h + 1 == in_len { 0 } else { h + 1 };
        let inp_win = &inputs_mirrored[h..h + in_len];
        let frame = &mut dfts[t * frame_len..(t + 1) * frame_len];

        let mut i = 0;
        while i + 4 <= size {
            let left_arr = [
                inp_win[pos_left[i]],
                inp_win[pos_left[i + 1]],
                inp_win[pos_left[i + 2]],
                inp_win[pos_left[i + 3]],
            ];
            let right_arr = [
                inp_win[pos_right[i]],
                inp_win[pos_right[i + 1]],
                inp_win[pos_right[i + 2]],
                inp_win[pos_right[i + 3]],
            ];
            unsafe {
                let left = _mm256_loadu_pd(left_arr.as_ptr());
                let right = _mm256_loadu_pd(right_arr.as_ptr());
                let w = _mm256_loadu_pd(weights[i..i + 4].as_ptr());
                let base = i * 6;
                let (o1r, o1i) =
                    avx2_subband4_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 16);
                avx2_store_interleaved4_f64(frame, i * 2, o1r, o1i);
            }
            i += 4;
        }
        while i < size {
            let left = inp_win[pos_left[i]];
            let right = inp_win[pos_right[i]];
            let w = weights[i];
            let base = i * 6;
            let (r, m) =
                scalar_subband_step_f64(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 4);
            frame[i * 2] = r;
            frame[i * 2 + 1] = m;
            i += 1;
        }
    }
    *head = h;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rust_avx2_iqdft_block_f64(
    tw1_interleaved: &[f64],
    dfts: &[f64],
    samples: &mut [f64],
    size: usize,
) {
    use std::arch::x86_64::*;
    let frame_len = size * 2;
    assert_eq!(tw1_interleaved.len(), frame_len);
    assert_eq!(dfts.len(), samples.len() * frame_len);

    let n = samples.len();
    let mut t = 0;
    while t + 4 <= n {
        let f0 = &dfts[t * frame_len..(t + 1) * frame_len];
        let f1 = &dfts[(t + 1) * frame_len..(t + 2) * frame_len];
        let f2 = &dfts[(t + 2) * frame_len..(t + 3) * frame_len];
        let f3 = &dfts[(t + 3) * frame_len..(t + 4) * frame_len];

        let mut acc0 = 0.0_f64;
        let mut acc1 = 0.0_f64;
        let mut acc2 = 0.0_f64;
        let mut acc3 = 0.0_f64;
        let mut off = 0;

        while off + 4 <= frame_len {
            let mut p0 = [0.0_f64; 4];
            let mut p1 = [0.0_f64; 4];
            let mut p2 = [0.0_f64; 4];
            let mut p3 = [0.0_f64; 4];
            unsafe {
                let tw = _mm256_loadu_pd(tw1_interleaved[off..off + 4].as_ptr());
                _mm256_storeu_pd(
                    p0.as_mut_ptr(),
                    _mm256_mul_pd(_mm256_loadu_pd(f0[off..off + 4].as_ptr()), tw),
                );
                _mm256_storeu_pd(
                    p1.as_mut_ptr(),
                    _mm256_mul_pd(_mm256_loadu_pd(f1[off..off + 4].as_ptr()), tw),
                );
                _mm256_storeu_pd(
                    p2.as_mut_ptr(),
                    _mm256_mul_pd(_mm256_loadu_pd(f2[off..off + 4].as_ptr()), tw),
                );
                _mm256_storeu_pd(
                    p3.as_mut_ptr(),
                    _mm256_mul_pd(_mm256_loadu_pd(f3[off..off + 4].as_ptr()), tw),
                );
            }
            acc0 = (acc0 + (p0[0] - p0[1])) + (p0[2] - p0[3]);
            acc1 = (acc1 + (p1[0] - p1[1])) + (p1[2] - p1[3]);
            acc2 = (acc2 + (p2[0] - p2[1])) + (p2[2] - p2[3]);
            acc3 = (acc3 + (p3[0] - p3[1])) + (p3[2] - p3[3]);
            off += 4;
        }
        while off + 2 <= frame_len {
            let tr = tw1_interleaved[off];
            let ti = tw1_interleaved[off + 1];
            acc0 += f0[off] * tr - f0[off + 1] * ti;
            acc1 += f1[off] * tr - f1[off + 1] * ti;
            acc2 += f2[off] * tr - f2[off + 1] * ti;
            acc3 += f3[off] * tr - f3[off + 1] * ti;
            off += 2;
        }
        samples[t] = acc0;
        samples[t + 1] = acc1;
        samples[t + 2] = acc2;
        samples[t + 3] = acc3;
        t += 4;
    }
    while t < n {
        let f0 = &dfts[t * frame_len..(t + 1) * frame_len];
        let mut acc = 0.0_f64;
        let mut off = 0;
        while off + 4 <= frame_len {
            let mut p0 = [0.0_f64; 4];
            unsafe {
                let tw = _mm256_loadu_pd(tw1_interleaved[off..off + 4].as_ptr());
                _mm256_storeu_pd(
                    p0.as_mut_ptr(),
                    _mm256_mul_pd(_mm256_loadu_pd(f0[off..off + 4].as_ptr()), tw),
                );
            }
            acc = (acc + (p0[0] - p0[1])) + (p0[2] - p0[3]);
            off += 4;
        }
        while off + 2 <= frame_len {
            acc += f0[off] * tw1_interleaved[off] - f0[off + 1] * tw1_interleaved[off + 1];
            off += 2;
        }
        samples[t] = acc;
        t += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_subband8_f32(
    left: std::arch::x86_64::__m256,
    right: std::arch::x86_64::__m256,
    w: std::arch::x86_64::__m256,
    fid: &[f32],
    tw: &[f32],
    out: &mut [f32],
    off: usize,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    unsafe {
        let fr = _mm256_loadu_ps(fid[off..off + 8].as_ptr());
        let fi = _mm256_loadu_ps(fid[off + 8..off + 16].as_ptr());
        let dr = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(fr, left), right), w);
        let di = _mm256_mul_ps(_mm256_mul_ps(fi, left), w);
        let sr = _mm256_add_ps(_mm256_loadu_ps(out[off..off + 8].as_ptr()), dr);
        let si = _mm256_add_ps(_mm256_loadu_ps(out[off + 8..off + 16].as_ptr()), di);
        let tr = _mm256_loadu_ps(tw[off..off + 8].as_ptr());
        let ti = _mm256_loadu_ps(tw[off + 8..off + 16].as_ptr());
        let or = _mm256_sub_ps(_mm256_mul_ps(tr, sr), _mm256_mul_ps(ti, si));
        let oi = _mm256_add_ps(_mm256_mul_ps(tr, si), _mm256_mul_ps(ti, sr));
        _mm256_storeu_ps(out[off..off + 8].as_mut_ptr(), or);
        _mm256_storeu_ps(out[off + 8..off + 16].as_mut_ptr(), oi);
        (or, oi)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_store_interleaved8_f32(
    frame: &mut [f32],
    off: usize,
    re: std::arch::x86_64::__m256,
    im: std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    unsafe {
        let lo = _mm256_unpacklo_ps(re, im);
        let hi = _mm256_unpackhi_ps(re, im);
        let p0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
        let p1 = _mm256_permute2f128_ps::<0x31>(lo, hi);
        _mm256_storeu_ps(frame[off..off + 8].as_mut_ptr(), p0);
        _mm256_storeu_ps(frame[off + 8..off + 16].as_mut_ptr(), p1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn rust_avx2_qdft_windowed_block_f32(
    samples: &[f32],
    inputs_mirrored: &mut [f32],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f32],
    fid_aosoa: &[f32],
    tw_aosoa: &[f32],
    out_aosoa: &mut [f32],
    dfts: &mut [f32],
    size: usize,
    in_len: usize,
    a: f32,
    b: f32,
) {
    use std::arch::x86_64::*;
    assert_eq!(inputs_mirrored.len(), in_len * 2);
    assert_eq!(pos_left.len(), size);
    assert_eq!(pos_right.len(), size);
    assert_eq!(weights.len(), size);
    assert_eq!(fid_aosoa.len(), size * 6);
    assert_eq!(tw_aosoa.len(), size * 6);
    assert_eq!(out_aosoa.len(), size * 6);
    assert_eq!(dfts.len(), samples.len() * size * 2);

    let frame_len = size * 2;
    let va = _mm256_set1_ps(a);
    let vb = _mm256_set1_ps(b);
    let mut h = *head;

    for (t, &s_val) in samples.iter().enumerate() {
        inputs_mirrored[h] = s_val;
        inputs_mirrored[h + in_len] = s_val;
        h = if h + 1 == in_len { 0 } else { h + 1 };
        let inp_win = &inputs_mirrored[h..h + in_len];
        let frame = &mut dfts[t * frame_len..(t + 1) * frame_len];

        let mut i = 0;
        while i + 8 <= size {
            let left_arr = [
                inp_win[pos_left[i]],
                inp_win[pos_left[i + 1]],
                inp_win[pos_left[i + 2]],
                inp_win[pos_left[i + 3]],
                inp_win[pos_left[i + 4]],
                inp_win[pos_left[i + 5]],
                inp_win[pos_left[i + 6]],
                inp_win[pos_left[i + 7]],
            ];
            let right_arr = [
                inp_win[pos_right[i]],
                inp_win[pos_right[i + 1]],
                inp_win[pos_right[i + 2]],
                inp_win[pos_right[i + 3]],
                inp_win[pos_right[i + 4]],
                inp_win[pos_right[i + 5]],
                inp_win[pos_right[i + 6]],
                inp_win[pos_right[i + 7]],
            ];
            unsafe {
                let left = _mm256_loadu_ps(left_arr.as_ptr());
                let right = _mm256_loadu_ps(right_arr.as_ptr());
                let w = _mm256_loadu_ps(weights[i..i + 8].as_ptr());
                let base = i * 6;
                let (o0r, o0i) =
                    avx2_subband8_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base);
                let (o2r, o2i) =
                    avx2_subband8_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 16);
                let side_r = _mm256_mul_ps(_mm256_add_ps(o0r, o2r), vb);
                let side_i = _mm256_mul_ps(_mm256_add_ps(o0i, o2i), vb);
                let (o1r, o1i) =
                    avx2_subband8_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 32);
                let dr = _mm256_add_ps(_mm256_mul_ps(o1r, va), side_r);
                let di = _mm256_add_ps(_mm256_mul_ps(o1i, va), side_i);
                avx2_store_interleaved8_f32(frame, i * 2, dr, di);
            }
            i += 8;
        }
        while i < size {
            let left = inp_win[pos_left[i]];
            let right = inp_win[pos_right[i]];
            let w = weights[i];
            let base = i * 6;
            let (o0r, o0i) =
                scalar_subband_step_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base);
            let (o2r, o2i) =
                scalar_subband_step_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 2);
            let (o1r, o1i) =
                scalar_subband_step_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 4);
            frame[i * 2] = o1r * a + (o0r + o2r) * b;
            frame[i * 2 + 1] = o1i * a + (o0i + o2i) * b;
            i += 1;
        }
    }
    *head = h;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn rust_avx2_qdft_rect_block_f32(
    samples: &[f32],
    inputs_mirrored: &mut [f32],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f32],
    fid_aosoa: &[f32],
    tw_aosoa: &[f32],
    out_aosoa: &mut [f32],
    dfts: &mut [f32],
    size: usize,
    in_len: usize,
) {
    use std::arch::x86_64::*;
    assert_eq!(inputs_mirrored.len(), in_len * 2);
    assert_eq!(pos_left.len(), size);
    assert_eq!(pos_right.len(), size);
    assert_eq!(weights.len(), size);
    assert_eq!(fid_aosoa.len(), size * 6);
    assert_eq!(tw_aosoa.len(), size * 6);
    assert_eq!(out_aosoa.len(), size * 6);
    assert_eq!(dfts.len(), samples.len() * size * 2);

    let frame_len = size * 2;
    let mut h = *head;

    for (t, &s_val) in samples.iter().enumerate() {
        inputs_mirrored[h] = s_val;
        inputs_mirrored[h + in_len] = s_val;
        h = if h + 1 == in_len { 0 } else { h + 1 };
        let inp_win = &inputs_mirrored[h..h + in_len];
        let frame = &mut dfts[t * frame_len..(t + 1) * frame_len];

        let mut i = 0;
        while i + 8 <= size {
            let left_arr = [
                inp_win[pos_left[i]],
                inp_win[pos_left[i + 1]],
                inp_win[pos_left[i + 2]],
                inp_win[pos_left[i + 3]],
                inp_win[pos_left[i + 4]],
                inp_win[pos_left[i + 5]],
                inp_win[pos_left[i + 6]],
                inp_win[pos_left[i + 7]],
            ];
            let right_arr = [
                inp_win[pos_right[i]],
                inp_win[pos_right[i + 1]],
                inp_win[pos_right[i + 2]],
                inp_win[pos_right[i + 3]],
                inp_win[pos_right[i + 4]],
                inp_win[pos_right[i + 5]],
                inp_win[pos_right[i + 6]],
                inp_win[pos_right[i + 7]],
            ];
            unsafe {
                let left = _mm256_loadu_ps(left_arr.as_ptr());
                let right = _mm256_loadu_ps(right_arr.as_ptr());
                let w = _mm256_loadu_ps(weights[i..i + 8].as_ptr());
                let base = i * 6;
                let (o1r, o1i) =
                    avx2_subband8_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 32);
                avx2_store_interleaved8_f32(frame, i * 2, o1r, o1i);
            }
            i += 8;
        }
        while i < size {
            let left = inp_win[pos_left[i]];
            let right = inp_win[pos_right[i]];
            let w = weights[i];
            let base = i * 6;
            let (r, m) =
                scalar_subband_step_f32(left, right, w, fid_aosoa, tw_aosoa, out_aosoa, base + 4);
            frame[i * 2] = r;
            frame[i * 2 + 1] = m;
            i += 1;
        }
    }
    *head = h;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rust_avx2_iqdft_block_f32(
    tw1_interleaved: &[f32],
    dfts: &[f32],
    samples: &mut [f32],
    size: usize,
) {
    use std::arch::x86_64::*;
    let frame_len = size * 2;
    assert_eq!(tw1_interleaved.len(), frame_len);
    assert_eq!(dfts.len(), samples.len() * frame_len);

    let n = samples.len();
    let mut t = 0;
    while t + 4 <= n {
        let f0 = &dfts[t * frame_len..(t + 1) * frame_len];
        let f1 = &dfts[(t + 1) * frame_len..(t + 2) * frame_len];
        let f2 = &dfts[(t + 2) * frame_len..(t + 3) * frame_len];
        let f3 = &dfts[(t + 3) * frame_len..(t + 4) * frame_len];

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut off = 0;

        while off + 8 <= frame_len {
            let mut p0 = [0.0_f32; 8];
            let mut p1 = [0.0_f32; 8];
            let mut p2 = [0.0_f32; 8];
            let mut p3 = [0.0_f32; 8];
            unsafe {
                let tw = _mm256_loadu_ps(tw1_interleaved[off..off + 8].as_ptr());
                _mm256_storeu_ps(
                    p0.as_mut_ptr(),
                    _mm256_mul_ps(_mm256_loadu_ps(f0[off..off + 8].as_ptr()), tw),
                );
                _mm256_storeu_ps(
                    p1.as_mut_ptr(),
                    _mm256_mul_ps(_mm256_loadu_ps(f1[off..off + 8].as_ptr()), tw),
                );
                _mm256_storeu_ps(
                    p2.as_mut_ptr(),
                    _mm256_mul_ps(_mm256_loadu_ps(f2[off..off + 8].as_ptr()), tw),
                );
                _mm256_storeu_ps(
                    p3.as_mut_ptr(),
                    _mm256_mul_ps(_mm256_loadu_ps(f3[off..off + 8].as_ptr()), tw),
                );
            }
            acc0 =
                (((acc0 + (p0[0] - p0[1])) + (p0[2] - p0[3])) + (p0[4] - p0[5])) + (p0[6] - p0[7]);
            acc1 =
                (((acc1 + (p1[0] - p1[1])) + (p1[2] - p1[3])) + (p1[4] - p1[5])) + (p1[6] - p1[7]);
            acc2 =
                (((acc2 + (p2[0] - p2[1])) + (p2[2] - p2[3])) + (p2[4] - p2[5])) + (p2[6] - p2[7]);
            acc3 =
                (((acc3 + (p3[0] - p3[1])) + (p3[2] - p3[3])) + (p3[4] - p3[5])) + (p3[6] - p3[7]);
            off += 8;
        }
        while off + 2 <= frame_len {
            let tr = tw1_interleaved[off];
            let ti = tw1_interleaved[off + 1];
            acc0 += f0[off] * tr - f0[off + 1] * ti;
            acc1 += f1[off] * tr - f1[off + 1] * ti;
            acc2 += f2[off] * tr - f2[off + 1] * ti;
            acc3 += f3[off] * tr - f3[off + 1] * ti;
            off += 2;
        }
        samples[t] = acc0;
        samples[t + 1] = acc1;
        samples[t + 2] = acc2;
        samples[t + 3] = acc3;
        t += 4;
    }
    while t < n {
        let f0 = &dfts[t * frame_len..(t + 1) * frame_len];
        let mut acc = 0.0_f32;
        let mut off = 0;
        while off + 8 <= frame_len {
            let mut p0 = [0.0_f32; 8];
            unsafe {
                let tw = _mm256_loadu_ps(tw1_interleaved[off..off + 8].as_ptr());
                _mm256_storeu_ps(
                    p0.as_mut_ptr(),
                    _mm256_mul_ps(_mm256_loadu_ps(f0[off..off + 8].as_ptr()), tw),
                );
            }
            acc = (((acc + (p0[0] - p0[1])) + (p0[2] - p0[3])) + (p0[4] - p0[5])) + (p0[6] - p0[7]);
            off += 8;
        }
        while off + 2 <= frame_len {
            acc += f0[off] * tw1_interleaved[off] - f0[off + 1] * tw1_interleaved[off + 1];
            off += 2;
        }
        samples[t] = acc;
        t += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sanity_checks() {
        let qdft =
            QDFT::<f32, f64>::new(44100.0, (50.0, 22050.0), 24.0, 0.0, 0.0, Some(WINDOW_HANN));

        let mut i = 0;
        let mut j = 1_usize;
        while i < qdft.size {
            assert!(qdft.offsets[i] < qdft.inputs.len());
            assert!(qdft.offsets[i] + qdft.periods[i] < qdft.inputs.len());
            assert!(j + 1 < qdft.fiddles.len());
            assert!(j + 1 < qdft.twiddles.len());
            assert!(j + 1 < qdft.outputs.len());
            i += 1;
            j += 3;
        }
        assert_eq!(i, qdft.size);
        assert_eq!(j, qdft.size * 3 + 1);
    }
}
