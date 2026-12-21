//! Opt-in Rattle FFI dispatch (`--features rattle`) controlled by `QDFT_RATTLE`.
//! The default Cargo build omits this module and has zero Bazel/Rattle/cdylib dependency.
//!
//! Rattle C ABI passes every `&[T]` / `&mut [T]` as two separate scalar arguments
//! `(ptr, len)` — NEVER a 16-byte `#[repr(C)]` slice struct.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QdftSelector {
    Rust,
    Base,
    Opt,
    All,
}

impl QdftSelector {
    pub fn active() -> Self {
        static SELECTED: OnceLock<QdftSelector> = OnceLock::new();
        *SELECTED.get_or_init(|| match std::env::var("QDFT_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("all") => Self::All,
            Ok("rust") => Self::Rust,
            Ok("base") => Self::Base,
            Ok("opt") => Self::Opt,
            other => {
                panic!("QDFT_RATTLE must be rust, base, opt, or all (got {other:?})")
            }
        })
    }

    pub fn is_rust(self) -> bool {
        matches!(self, Self::Rust)
    }

    pub fn is_base(self) -> bool {
        matches!(self, Self::Base)
    }

    pub fn is_opt(self) -> bool {
        matches!(self, Self::Opt | Self::All)
    }
}

unsafe extern "C" {
    fn qdft_base_windowed_block_f64(
        samples_ptr: *const f64,
        samples_len: usize,
        inputs_ptr: *mut f64,
        inputs_len: usize,
        head: &mut usize,
        periods_ptr: *const usize,
        periods_len: usize,
        offsets_ptr: *const usize,
        offsets_len: usize,
        weights_ptr: *const f64,
        weights_len: usize,
        fiddles_ptr: *const f64,
        fiddles_len: usize,
        twiddles_ptr: *const f64,
        twiddles_len: usize,
        outputs_ptr: *mut f64,
        outputs_len: usize,
        dfts_ptr: *mut f64,
        dfts_len: usize,
        size: usize,
        a: f64,
        b: f64,
    );

    fn qdft_base_rect_block_f64(
        samples_ptr: *const f64,
        samples_len: usize,
        inputs_ptr: *mut f64,
        inputs_len: usize,
        head: &mut usize,
        periods_ptr: *const usize,
        periods_len: usize,
        offsets_ptr: *const usize,
        offsets_len: usize,
        weights_ptr: *const f64,
        weights_len: usize,
        fiddles_ptr: *const f64,
        fiddles_len: usize,
        twiddles_ptr: *const f64,
        twiddles_len: usize,
        outputs_ptr: *mut f64,
        outputs_len: usize,
        dfts_ptr: *mut f64,
        dfts_len: usize,
        size: usize,
    );

    fn qdft_base_iqdft_block_f64(
        twiddles_ptr: *const f64,
        twiddles_len: usize,
        dfts_ptr: *const f64,
        dfts_len: usize,
        samples_ptr: *mut f64,
        samples_len: usize,
        size: usize,
    );

    fn qdft_base_windowed_block_f32(
        samples_ptr: *const f32,
        samples_len: usize,
        inputs_ptr: *mut f32,
        inputs_len: usize,
        head: &mut usize,
        periods_ptr: *const usize,
        periods_len: usize,
        offsets_ptr: *const usize,
        offsets_len: usize,
        weights_ptr: *const f32,
        weights_len: usize,
        fiddles_ptr: *const f32,
        fiddles_len: usize,
        twiddles_ptr: *const f32,
        twiddles_len: usize,
        outputs_ptr: *mut f32,
        outputs_len: usize,
        dfts_ptr: *mut f32,
        dfts_len: usize,
        size: usize,
        a: f32,
        b: f32,
    );

    fn qdft_base_rect_block_f32(
        samples_ptr: *const f32,
        samples_len: usize,
        inputs_ptr: *mut f32,
        inputs_len: usize,
        head: &mut usize,
        periods_ptr: *const usize,
        periods_len: usize,
        offsets_ptr: *const usize,
        offsets_len: usize,
        weights_ptr: *const f32,
        weights_len: usize,
        fiddles_ptr: *const f32,
        fiddles_len: usize,
        twiddles_ptr: *const f32,
        twiddles_len: usize,
        outputs_ptr: *mut f32,
        outputs_len: usize,
        dfts_ptr: *mut f32,
        dfts_len: usize,
        size: usize,
    );

    fn qdft_base_iqdft_block_f32(
        twiddles_ptr: *const f32,
        twiddles_len: usize,
        dfts_ptr: *const f32,
        dfts_len: usize,
        samples_ptr: *mut f32,
        samples_len: usize,
        size: usize,
    );

    fn qdft_opt_windowed_block_f64(
        samples_ptr: *const f64,
        samples_len: usize,
        inputs_mirrored_ptr: *mut f64,
        inputs_mirrored_len: usize,
        head: &mut usize,
        pos_left_ptr: *const usize,
        pos_left_len: usize,
        pos_right_ptr: *const usize,
        pos_right_len: usize,
        weights_ptr: *const f64,
        weights_len: usize,
        fid_soa_ptr: *const f64,
        fid_soa_len: usize,
        tw_soa_ptr: *const f64,
        tw_soa_len: usize,
        out_soa_ptr: *mut f64,
        out_soa_len: usize,
        dfts_ptr: *mut f64,
        dfts_len: usize,
        size: usize,
        in_len: usize,
        a: f64,
        b: f64,
    );

    fn qdft_opt_rect_block_f64(
        samples_ptr: *const f64,
        samples_len: usize,
        inputs_mirrored_ptr: *mut f64,
        inputs_mirrored_len: usize,
        head: &mut usize,
        pos_left_ptr: *const usize,
        pos_left_len: usize,
        pos_right_ptr: *const usize,
        pos_right_len: usize,
        weights_ptr: *const f64,
        weights_len: usize,
        fid_soa_ptr: *const f64,
        fid_soa_len: usize,
        tw_soa_ptr: *const f64,
        tw_soa_len: usize,
        out_soa_ptr: *mut f64,
        out_soa_len: usize,
        dfts_ptr: *mut f64,
        dfts_len: usize,
        size: usize,
        in_len: usize,
    );

    fn qdft_opt_iqdft_block_f64(
        tw_soa_ptr: *const f64,
        tw_soa_len: usize,
        dfts_ptr: *const f64,
        dfts_len: usize,
        samples_ptr: *mut f64,
        samples_len: usize,
        size: usize,
    );

    fn qdft_opt_windowed_block_f32(
        samples_ptr: *const f32,
        samples_len: usize,
        inputs_mirrored_ptr: *mut f32,
        inputs_mirrored_len: usize,
        head: &mut usize,
        pos_left_ptr: *const usize,
        pos_left_len: usize,
        pos_right_ptr: *const usize,
        pos_right_len: usize,
        weights_ptr: *const f32,
        weights_len: usize,
        fid_soa_ptr: *const f32,
        fid_soa_len: usize,
        tw_soa_ptr: *const f32,
        tw_soa_len: usize,
        out_soa_ptr: *mut f32,
        out_soa_len: usize,
        dfts_ptr: *mut f32,
        dfts_len: usize,
        size: usize,
        in_len: usize,
        a: f32,
        b: f32,
    );

    fn qdft_opt_rect_block_f32(
        samples_ptr: *const f32,
        samples_len: usize,
        inputs_mirrored_ptr: *mut f32,
        inputs_mirrored_len: usize,
        head: &mut usize,
        pos_left_ptr: *const usize,
        pos_left_len: usize,
        pos_right_ptr: *const usize,
        pos_right_len: usize,
        weights_ptr: *const f32,
        weights_len: usize,
        fid_soa_ptr: *const f32,
        fid_soa_len: usize,
        tw_soa_ptr: *const f32,
        tw_soa_len: usize,
        out_soa_ptr: *mut f32,
        out_soa_len: usize,
        dfts_ptr: *mut f32,
        dfts_len: usize,
        size: usize,
        in_len: usize,
    );

    fn qdft_opt_iqdft_block_f32(
        tw_soa_ptr: *const f32,
        tw_soa_len: usize,
        dfts_ptr: *const f32,
        dfts_len: usize,
        samples_ptr: *mut f32,
        samples_len: usize,
        size: usize,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn base_windowed_block_f64(
    samples: &[f64],
    inputs: &mut [f64],
    head: &mut usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f64],
    fiddles: &[f64],
    twiddles: &[f64],
    outputs: &mut [f64],
    dfts: &mut [f64],
    size: usize,
    a: f64,
    b: f64,
) {
    unsafe {
        qdft_base_windowed_block_f64(
            samples.as_ptr(),
            samples.len(),
            inputs.as_mut_ptr(),
            inputs.len(),
            head,
            periods.as_ptr(),
            periods.len(),
            offsets.as_ptr(),
            offsets.len(),
            weights.as_ptr(),
            weights.len(),
            fiddles.as_ptr(),
            fiddles.len(),
            twiddles.as_ptr(),
            twiddles.len(),
            outputs.as_mut_ptr(),
            outputs.len(),
            dfts.as_mut_ptr(),
            dfts.len(),
            size,
            a,
            b,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn base_rect_block_f64(
    samples: &[f64],
    inputs: &mut [f64],
    head: &mut usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f64],
    fiddles: &[f64],
    twiddles: &[f64],
    outputs: &mut [f64],
    dfts: &mut [f64],
    size: usize,
) {
    unsafe {
        qdft_base_rect_block_f64(
            samples.as_ptr(),
            samples.len(),
            inputs.as_mut_ptr(),
            inputs.len(),
            head,
            periods.as_ptr(),
            periods.len(),
            offsets.as_ptr(),
            offsets.len(),
            weights.as_ptr(),
            weights.len(),
            fiddles.as_ptr(),
            fiddles.len(),
            twiddles.as_ptr(),
            twiddles.len(),
            outputs.as_mut_ptr(),
            outputs.len(),
            dfts.as_mut_ptr(),
            dfts.len(),
            size,
        );
    }
}

pub fn base_iqdft_block_f64(twiddles: &[f64], dfts: &[f64], samples: &mut [f64], size: usize) {
    unsafe {
        qdft_base_iqdft_block_f64(
            twiddles.as_ptr(),
            twiddles.len(),
            dfts.as_ptr(),
            dfts.len(),
            samples.as_mut_ptr(),
            samples.len(),
            size,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn base_windowed_block_f32(
    samples: &[f32],
    inputs: &mut [f32],
    head: &mut usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f32],
    fiddles: &[f32],
    twiddles: &[f32],
    outputs: &mut [f32],
    dfts: &mut [f32],
    size: usize,
    a: f32,
    b: f32,
) {
    unsafe {
        qdft_base_windowed_block_f32(
            samples.as_ptr(),
            samples.len(),
            inputs.as_mut_ptr(),
            inputs.len(),
            head,
            periods.as_ptr(),
            periods.len(),
            offsets.as_ptr(),
            offsets.len(),
            weights.as_ptr(),
            weights.len(),
            fiddles.as_ptr(),
            fiddles.len(),
            twiddles.as_ptr(),
            twiddles.len(),
            outputs.as_mut_ptr(),
            outputs.len(),
            dfts.as_mut_ptr(),
            dfts.len(),
            size,
            a,
            b,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn base_rect_block_f32(
    samples: &[f32],
    inputs: &mut [f32],
    head: &mut usize,
    periods: &[usize],
    offsets: &[usize],
    weights: &[f32],
    fiddles: &[f32],
    twiddles: &[f32],
    outputs: &mut [f32],
    dfts: &mut [f32],
    size: usize,
) {
    unsafe {
        qdft_base_rect_block_f32(
            samples.as_ptr(),
            samples.len(),
            inputs.as_mut_ptr(),
            inputs.len(),
            head,
            periods.as_ptr(),
            periods.len(),
            offsets.as_ptr(),
            offsets.len(),
            weights.as_ptr(),
            weights.len(),
            fiddles.as_ptr(),
            fiddles.len(),
            twiddles.as_ptr(),
            twiddles.len(),
            outputs.as_mut_ptr(),
            outputs.len(),
            dfts.as_mut_ptr(),
            dfts.len(),
            size,
        );
    }
}

pub fn base_iqdft_block_f32(twiddles: &[f32], dfts: &[f32], samples: &mut [f32], size: usize) {
    unsafe {
        qdft_base_iqdft_block_f32(
            twiddles.as_ptr(),
            twiddles.len(),
            dfts.as_ptr(),
            dfts.len(),
            samples.as_mut_ptr(),
            samples.len(),
            size,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn opt_windowed_block_f64(
    samples: &[f64],
    inputs_mirrored: &mut [f64],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f64],
    fid_soa: &[f64],
    tw_soa: &[f64],
    out_soa: &mut [f64],
    dfts: &mut [f64],
    size: usize,
    in_len: usize,
    a: f64,
    b: f64,
) {
    unsafe {
        qdft_opt_windowed_block_f64(
            samples.as_ptr(),
            samples.len(),
            inputs_mirrored.as_mut_ptr(),
            inputs_mirrored.len(),
            head,
            pos_left.as_ptr(),
            pos_left.len(),
            pos_right.as_ptr(),
            pos_right.len(),
            weights.as_ptr(),
            weights.len(),
            fid_soa.as_ptr(),
            fid_soa.len(),
            tw_soa.as_ptr(),
            tw_soa.len(),
            out_soa.as_mut_ptr(),
            out_soa.len(),
            dfts.as_mut_ptr(),
            dfts.len(),
            size,
            in_len,
            a,
            b,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn opt_rect_block_f64(
    samples: &[f64],
    inputs_mirrored: &mut [f64],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f64],
    fid_soa: &[f64],
    tw_soa: &[f64],
    out_soa: &mut [f64],
    dfts: &mut [f64],
    size: usize,
    in_len: usize,
) {
    unsafe {
        qdft_opt_rect_block_f64(
            samples.as_ptr(),
            samples.len(),
            inputs_mirrored.as_mut_ptr(),
            inputs_mirrored.len(),
            head,
            pos_left.as_ptr(),
            pos_left.len(),
            pos_right.as_ptr(),
            pos_right.len(),
            weights.as_ptr(),
            weights.len(),
            fid_soa.as_ptr(),
            fid_soa.len(),
            tw_soa.as_ptr(),
            tw_soa.len(),
            out_soa.as_mut_ptr(),
            out_soa.len(),
            dfts.as_mut_ptr(),
            dfts.len(),
            size,
            in_len,
        );
    }
}

pub fn opt_iqdft_block_f64(tw_soa: &[f64], dfts: &[f64], samples: &mut [f64], size: usize) {
    unsafe {
        qdft_opt_iqdft_block_f64(
            tw_soa.as_ptr(),
            tw_soa.len(),
            dfts.as_ptr(),
            dfts.len(),
            samples.as_mut_ptr(),
            samples.len(),
            size,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn opt_windowed_block_f32(
    samples: &[f32],
    inputs_mirrored: &mut [f32],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f32],
    fid_soa: &[f32],
    tw_soa: &[f32],
    out_soa: &mut [f32],
    dfts: &mut [f32],
    size: usize,
    in_len: usize,
    a: f32,
    b: f32,
) {
    unsafe {
        qdft_opt_windowed_block_f32(
            samples.as_ptr(),
            samples.len(),
            inputs_mirrored.as_mut_ptr(),
            inputs_mirrored.len(),
            head,
            pos_left.as_ptr(),
            pos_left.len(),
            pos_right.as_ptr(),
            pos_right.len(),
            weights.as_ptr(),
            weights.len(),
            fid_soa.as_ptr(),
            fid_soa.len(),
            tw_soa.as_ptr(),
            tw_soa.len(),
            out_soa.as_mut_ptr(),
            out_soa.len(),
            dfts.as_mut_ptr(),
            dfts.len(),
            size,
            in_len,
            a,
            b,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn opt_rect_block_f32(
    samples: &[f32],
    inputs_mirrored: &mut [f32],
    head: &mut usize,
    pos_left: &[usize],
    pos_right: &[usize],
    weights: &[f32],
    fid_soa: &[f32],
    tw_soa: &[f32],
    out_soa: &mut [f32],
    dfts: &mut [f32],
    size: usize,
    in_len: usize,
) {
    unsafe {
        qdft_opt_rect_block_f32(
            samples.as_ptr(),
            samples.len(),
            inputs_mirrored.as_mut_ptr(),
            inputs_mirrored.len(),
            head,
            pos_left.as_ptr(),
            pos_left.len(),
            pos_right.as_ptr(),
            pos_right.len(),
            weights.as_ptr(),
            weights.len(),
            fid_soa.as_ptr(),
            fid_soa.len(),
            tw_soa.as_ptr(),
            tw_soa.len(),
            out_soa.as_mut_ptr(),
            out_soa.len(),
            dfts.as_mut_ptr(),
            dfts.len(),
            size,
            in_len,
        );
    }
}

pub fn opt_iqdft_block_f32(tw_soa: &[f32], dfts: &[f32], samples: &mut [f32], size: usize) {
    unsafe {
        qdft_opt_iqdft_block_f32(
            tw_soa.as_ptr(),
            tw_soa.len(),
            dfts.as_ptr(),
            dfts.len(),
            samples.as_mut_ptr(),
            samples.len(),
            size,
        );
    }
}
