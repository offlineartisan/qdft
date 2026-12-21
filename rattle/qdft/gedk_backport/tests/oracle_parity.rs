use gedk::prelude::Render;
use qdft_gedk::{Complex, QDFT, QdftDashboard, WINDOW_HAMMING, WINDOW_HANN};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("gedk_app parent")
        .join("oracle")
}

fn read_f64_le(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 8, 0, "bad f64 byte len in {}", path.display());
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_f32_le(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "bad f32 byte len in {}", path.display());
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_u64_le(path: &Path) -> Vec<u64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 8, 0, "bad u64 byte len in {}", path.display());
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_c64_le(path: &Path) -> Vec<Complex<f64>> {
    let raw = read_f64_le(path);
    assert_eq!(raw.len() % 2, 0, "bad c64 len in {}", path.display());
    raw.chunks_exact(2)
        .map(|c| Complex::new(c[0], c[1]))
        .collect()
}

fn read_c32_le(path: &Path) -> Vec<Complex<f32>> {
    let raw = read_f32_le(path);
    assert_eq!(raw.len() % 2, 0, "bad c32 len in {}", path.display());
    raw.chunks_exact(2)
        .map(|c| Complex::new(c[0], c[1]))
        .collect()
}

#[derive(Clone, Copy)]
struct PlanSpec {
    name: &'static str,
    samplerate: f64,
    bw_low: f64,
    bw_high: f64,
    resolution: f64,
    quality: f64,
    latency: f64,
    window: Option<(f64, f64)>,
}

const PLANS: [PlanSpec; 5] = [
    PlanSpec {
        name: "default_44k1_hann",
        samplerate: 44100.0,
        bw_low: 50.0,
        bw_high: 22050.0,
        resolution: 24.0,
        quality: 0.0,
        latency: 0.0,
        window: Some(WINDOW_HANN),
    },
    PlanSpec {
        name: "default_44k1_rect",
        samplerate: 44100.0,
        bw_low: 50.0,
        bw_high: 22050.0,
        resolution: 24.0,
        quality: 0.0,
        latency: 0.0,
        window: None,
    },
    PlanSpec {
        name: "compact_8k_hann",
        samplerate: 8000.0,
        bw_low: 100.0,
        bw_high: 4000.0,
        resolution: 12.0,
        quality: 0.0,
        latency: 0.0,
        window: Some(WINDOW_HANN),
    },
    PlanSpec {
        name: "erb_8k_hamming_lat_pos",
        samplerate: 8000.0,
        bw_low: 100.0,
        bw_high: 4000.0,
        resolution: 12.0,
        quality: -1.0,
        latency: 1.0,
        window: Some(WINDOW_HAMMING),
    },
    PlanSpec {
        name: "compact_8k_rect_lat_neg",
        samplerate: 8000.0,
        bw_low: 100.0,
        bw_high: 4000.0,
        resolution: 12.0,
        quality: 0.0,
        latency: -1.0,
        window: None,
    },
];

fn plan_by_name(name: &str) -> PlanSpec {
    *PLANS
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("unknown plan {name}"))
}

fn assert_eq_f64_0ulp(label: &str, got: &[f64], exp: &[f64]) -> (f64, u64, usize) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f64;
    let mut max_ulp = 0_u64;
    let mut non_finite = 0_usize;
    for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if !g.is_finite() {
            non_finite += 1;
        }
        let d = (g - e).abs();
        if d > max_abs {
            max_abs = d;
        }
        let gb = g.to_bits();
        let eb = e.to_bits();
        let ulp = gb.abs_diff(eb);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        assert_eq!(
            gb, eb,
            "{label}[{idx}]: got={g:.17e} (0x{gb:016x}) != exp={e:.17e} (0x{eb:016x})"
        );
    }
    assert_eq!(non_finite, 0, "{label}: found NaN/Inf");
    (max_abs, max_ulp, non_finite)
}

fn assert_eq_f32_0ulp(label: &str, got: &[f32], exp: &[f32]) -> (f64, u32, usize) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f64;
    let mut max_ulp = 0_u32;
    let mut non_finite = 0_usize;
    for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if !g.is_finite() {
            non_finite += 1;
        }
        let d = ((g as f64) - (e as f64)).abs();
        if d > max_abs {
            max_abs = d;
        }
        let gb = g.to_bits();
        let eb = e.to_bits();
        let ulp = gb.abs_diff(eb);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        assert_eq!(
            gb, eb,
            "{label}[{idx}]: got={g:.9e} (0x{gb:08x}) != exp={e:.9e} (0x{eb:08x})"
        );
    }
    assert_eq!(non_finite, 0, "{label}: found NaN/Inf");
    (max_abs, max_ulp, non_finite)
}

fn assert_eq_c64_0ulp(
    label: &str,
    got: &[Complex<f64>],
    exp: &[Complex<f64>],
) -> (f64, u64, usize) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f64;
    let mut max_ulp = 0_u64;
    let mut non_finite = 0_usize;
    for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if !g.is_finite() {
            non_finite += 1;
        }
        let dr = (g.re - e.re).abs();
        let di = (g.im - e.im).abs();
        let d = dr.max(di);
        if d > max_abs {
            max_abs = d;
        }
        let ur = g.re.to_bits().abs_diff(e.re.to_bits());
        let ui = g.im.to_bits().abs_diff(e.im.to_bits());
        let ulp = ur.max(ui);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        assert_eq!(
            g.re.to_bits(),
            e.re.to_bits(),
            "{label}[{idx}].re: got={:.17e} != exp={:.17e}",
            g.re,
            e.re
        );
        assert_eq!(
            g.im.to_bits(),
            e.im.to_bits(),
            "{label}[{idx}].im: got={:.17e} != exp={:.17e}",
            g.im,
            e.im
        );
    }
    assert_eq!(non_finite, 0, "{label}: found NaN/Inf");
    (max_abs, max_ulp, non_finite)
}

fn assert_eq_c32_0ulp(
    label: &str,
    got: &[Complex<f32>],
    exp: &[Complex<f32>],
) -> (f64, u32, usize) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f64;
    let mut max_ulp = 0_u32;
    let mut non_finite = 0_usize;
    for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if !g.is_finite() {
            non_finite += 1;
        }
        let dr = ((g.re as f64) - (e.re as f64)).abs();
        let di = ((g.im as f64) - (e.im as f64)).abs();
        let d = dr.max(di);
        if d > max_abs {
            max_abs = d;
        }
        let ur = g.re.to_bits().abs_diff(e.re.to_bits());
        let ui = g.im.to_bits().abs_diff(e.im.to_bits());
        let ulp = ur.max(ui);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        assert_eq!(
            g.re.to_bits(),
            e.re.to_bits(),
            "{label}[{idx}].re: got={:.9e} != exp={:.9e}",
            g.re,
            e.re
        );
        assert_eq!(
            g.im.to_bits(),
            e.im.to_bits(),
            "{label}[{idx}].im: got={:.9e} != exp={:.9e}",
            g.im,
            e.im
        );
    }
    assert_eq!(non_finite, 0, "{label}: found NaN/Inf");
    (max_abs, max_ulp, non_finite)
}

fn assert_eq_u64(label: &str, got: &[u64], exp: &[u64]) {
    assert_eq!(got, exp, "{label}: u64 mismatch");
}

#[test]
fn oracle_all_plans_and_cases_0ulp() {
    let odir = oracle_dir();
    let gdir = odir.join("golden");
    let idir = odir.join("inputs");

    let mut checked = BTreeSet::new();

    println!("\n=== Plan parity (30 golden files) ===");
    for spec in PLANS {
        let q = QDFT::<f64, f64>::new(
            spec.samplerate,
            (spec.bw_low, spec.bw_high),
            spec.resolution,
            spec.quality,
            spec.latency,
            spec.window,
        );
        let f_freqs = format!("plan_{}_freqs_f64.bin", spec.name);
        let f_quals = format!("plan_{}_qualities_f64.bin", spec.name);
        let f_lats = format!("plan_{}_latencies_f64.bin", spec.name);
        let f_periods = format!("plan_{}_periods_u64.bin", spec.name);
        let f_offsets = format!("plan_{}_offsets_u64.bin", spec.name);
        let f_weights = format!("plan_{}_weights_f64.bin", spec.name);

        let (mf, uf, nf) = assert_eq_f64_0ulp(
            &f_freqs,
            q.frequencies(),
            &read_f64_le(&gdir.join(&f_freqs)),
        );
        let (mq, uq, nq) =
            assert_eq_f64_0ulp(&f_quals, q.qualities(), &read_f64_le(&gdir.join(&f_quals)));
        let (ml, ul, nl) =
            assert_eq_f64_0ulp(&f_lats, q.latencies(), &read_f64_le(&gdir.join(&f_lats)));
        let got_periods: Vec<u64> = q.periods().iter().map(|&v| v as u64).collect();
        let got_offsets: Vec<u64> = q.offsets().iter().map(|&v| v as u64).collect();
        assert_eq_u64(
            &f_periods,
            &got_periods,
            &read_u64_le(&gdir.join(&f_periods)),
        );
        assert_eq_u64(
            &f_offsets,
            &got_offsets,
            &read_u64_le(&gdir.join(&f_offsets)),
        );
        let (mw, uw, nw) = assert_eq_f64_0ulp(
            &f_weights,
            q.weights(),
            &read_f64_le(&gdir.join(&f_weights)),
        );

        let max_abs = mf.max(mq).max(ml).max(mw);
        let max_ulp = uf.max(uq).max(ul).max(uw);
        let nan_inf = nf + nq + nl + nw;
        println!(
            "  {:24} bins={:3} max_abs={max_abs:.3e} max_ulp={max_ulp} nan/inf={nan_inf}",
            spec.name,
            q.size()
        );
        for f in [f_freqs, f_quals, f_lats, f_periods, f_offsets, f_weights] {
            checked.insert(f);
        }
    }

    println!("\n=== Signal parity (22 golden files) ===");

    // Full f64/f64 vector cases
    let full_f64_cases = [
        ("multitone_default_f64", "default_44k1_hann"),
        ("impulse_default_f64", "default_44k1_hann"),
        ("silence_default_f64", "default_44k1_hann"),
        ("multitone_rect_f64", "default_44k1_rect"),
        ("multitone_compact_f64", "compact_8k_hann"),
        ("multitone_erb_f64", "erb_8k_hamming_lat_pos"),
        ("impulse_compact_rect_f64", "compact_8k_rect_lat_neg"),
    ];
    for (case, plan_name) in full_f64_cases {
        let spec = plan_by_name(plan_name);
        let x = read_f64_le(&idir.join(format!("{case}.bin")));
        let dft_file = format!("{case}_dft_c64.bin");
        let iqdft_file = format!("{case}_iqdft_f64.bin");
        let exp_dft = read_c64_le(&gdir.join(&dft_file));
        let exp_y = read_f64_le(&gdir.join(&iqdft_file));

        let mut q = QDFT::<f64, f64>::new(
            spec.samplerate,
            (spec.bw_low, spec.bw_high),
            spec.resolution,
            spec.quality,
            spec.latency,
            spec.window,
        );
        let mut dfts = vec![Complex::<f64>::zero(); x.len() * q.size()];
        let mut y = vec![0.0_f64; x.len()];
        q.qdft(&x, &mut dfts);
        q.iqdft(&dfts, &mut y);

        let (dm, du, dn) = assert_eq_c64_0ulp(&dft_file, &dfts, &exp_dft);
        let (ym, yu, yn) = assert_eq_f64_0ulp(&iqdft_file, &y, &exp_y);
        println!(
            "  {case:26} dft_max_abs={dm:.3e} dft_ulp={du} iqdft_max_abs={ym:.3e} iqdft_ulp={yu} nan/inf={}",
            dn + yn
        );
        checked.insert(dft_file);
        checked.insert(iqdft_file);
    }

    // Full f32/f64 vector case
    {
        let case = "multitone_default_f32";
        let spec = plan_by_name("default_44k1_hann");
        let x = read_f32_le(&idir.join(format!("{case}.bin")));
        let dft_file = format!("{case}_dft_c64.bin");
        let iqdft_file = format!("{case}_iqdft_f32.bin");
        let exp_dft = read_c64_le(&gdir.join(&dft_file));
        let exp_y = read_f32_le(&gdir.join(&iqdft_file));

        let mut q = QDFT::<f32, f64>::new(
            spec.samplerate,
            (spec.bw_low, spec.bw_high),
            spec.resolution,
            spec.quality,
            spec.latency,
            spec.window,
        );
        let mut dfts = vec![Complex::<f64>::zero(); x.len() * q.size()];
        let mut y = vec![0.0_f32; x.len()];
        q.qdft(&x, &mut dfts);
        q.iqdft(&dfts, &mut y);

        let (dm, du, dn) = assert_eq_c64_0ulp(&dft_file, &dfts, &exp_dft);
        let (ym, yu, yn) = assert_eq_f32_0ulp(&iqdft_file, &y, &exp_y);
        println!(
            "  {case:26} dft_max_abs={dm:.3e} dft_ulp={du} iqdft_max_abs={ym:.3e} iqdft_ulp={yu} nan/inf={}",
            dn + yn
        );
        checked.insert(dft_file);
        checked.insert(iqdft_file);
    }

    // Checkpoint drift f64/f64 cases
    let drift_f64_cases = [
        (
            "drift16k_default_f64",
            "default_44k1_hann",
            1024_usize,
            false,
        ),
        ("drift16k_compact_f64", "compact_8k_hann", 256_usize, true),
    ];
    for (case, plan_name, stride, check_tail) in drift_f64_cases {
        let spec = plan_by_name(plan_name);
        let x = read_f64_le(&idir.join(format!("{case}.bin")));
        let dft_file = format!("{case}_dft_ckpts_c64.bin");
        let iqdft_file = format!("{case}_iqdft_f64.bin");
        let exp_dft = read_c64_le(&gdir.join(&dft_file));
        let exp_y = read_f64_le(&gdir.join(&iqdft_file));

        let mut q = QDFT::<f64, f64>::new(
            spec.samplerate,
            (spec.bw_low, spec.bw_high),
            spec.resolution,
            spec.quality,
            spec.latency,
            spec.window,
        );
        let m = q.size();
        let mut frame = vec![Complex::<f64>::zero(); m];
        let mut ckpts = Vec::with_capacity((x.len() / stride) * m);
        let mut y = vec![0.0_f64; x.len()];
        for (t, &xt) in x.iter().enumerate() {
            q.qdft_scalar(&xt, &mut frame);
            q.iqdft_scalar(&frame, &mut y[t]);
            if (t + 1) % stride == 0 {
                ckpts.extend_from_slice(&frame);
            }
        }

        let (dm, du, dn) = assert_eq_c64_0ulp(&dft_file, &ckpts, &exp_dft);
        let (ym, yu, yn) = assert_eq_f64_0ulp(&iqdft_file, &y, &exp_y);
        println!(
            "  {case:26} dft_max_abs={dm:.3e} dft_ulp={du} iqdft_max_abs={ym:.3e} iqdft_ulp={yu} nan/inf={}",
            dn + yn
        );
        if check_tail {
            let tail_max = frame.iter().map(|c| c.norm()).fold(0.0_f64, f64::max);
            let tail_rms =
                (frame.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f64>() / (m as f64)).sqrt();
            println!("    -> f64 tail_silence_max={tail_max:.6e} tail_silence_rms={tail_rms:.6e}");
            assert!(tail_max < 1e-13, "unexpected f64 drift: {tail_max}");
            assert!(tail_rms < 1e-14, "unexpected f64 drift rms: {tail_rms}");
        }
        checked.insert(dft_file);
        checked.insert(iqdft_file);
    }

    // Checkpoint drift f32/f32 case (plus explicit drift observation check)
    {
        let case = "drift16k_compact_f32f32";
        let spec = plan_by_name("compact_8k_hann");
        let stride = 256_usize;
        let x = read_f32_le(&idir.join(format!("{case}.bin")));
        let dft_file = format!("{case}_dft_ckpts_c32.bin");
        let iqdft_file = format!("{case}_iqdft_f32.bin");
        let exp_dft = read_c32_le(&gdir.join(&dft_file));
        let exp_y = read_f32_le(&gdir.join(&iqdft_file));

        let mut q = QDFT::<f32, f32>::new(
            spec.samplerate,
            (spec.bw_low, spec.bw_high),
            spec.resolution,
            spec.quality,
            spec.latency,
            spec.window,
        );
        let m = q.size();
        let mut frame = vec![Complex::<f32>::zero(); m];
        let mut ckpts = Vec::with_capacity((x.len() / stride) * m);
        let mut y = vec![0.0_f32; x.len()];
        for (t, &xt) in x.iter().enumerate() {
            q.qdft_scalar(&xt, &mut frame);
            q.iqdft_scalar(&frame, &mut y[t]);
            if (t + 1) % stride == 0 {
                ckpts.extend_from_slice(&frame);
            }
        }

        let (dm, du, dn) = assert_eq_c32_0ulp(&dft_file, &ckpts, &exp_dft);
        let (ym, yu, yn) = assert_eq_f32_0ulp(&iqdft_file, &y, &exp_y);
        println!(
            "  {case:26} dft_max_abs={dm:.3e} dft_ulp={du} iqdft_max_abs={ym:.3e} iqdft_ulp={yu} nan/inf={}",
            dn + yn
        );

        let tail_max = frame
            .iter()
            .map(|c| (c.re as f64).hypot(c.im as f64))
            .fold(0.0_f64, f64::max);
        let tail_rms = (frame
            .iter()
            .map(|c| (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64))
            .sum::<f64>()
            / (m as f64))
            .sqrt();
        println!("    -> f32 tail_silence_max={tail_max:.6e} tail_silence_rms={tail_rms:.6e}");
        // Verify documented f32 pole/cancellation drift (manifest.json: 5.42598485044703276e-6 / 6.94156488030720597e-7)
        assert!(
            (tail_max - 5.425_984_850_447_033e-6).abs() < 1e-12,
            "unexpected f32 tail max drift: {tail_max:.17e}"
        );
        assert!(
            (tail_rms - 6.941_564_880_307_206e-7).abs() < 1e-12,
            "unexpected f32 tail rms drift: {tail_rms:.17e}"
        );

        checked.insert(dft_file);
        checked.insert(iqdft_file);
    }

    // Ensure EVERY single golden file on disk was verified.
    let on_disk: BTreeSet<String> = fs::read_dir(&gdir)
        .expect("read golden dir")
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(checked.len(), 52, "expected 52 golden files verified");
    assert_eq!(checked, on_disk, "unverified or missing golden files");
    println!(
        "\nVerified {}/{} golden files at 0 ULP.",
        checked.len(),
        on_disk.len()
    );
}

#[test]
fn monomorphic_slice_kernels_match_struct_api() {
    let mut q64 = QDFT::<f64, f64>::new(8000.0, (100.0, 4000.0), 12.0, 0.0, 0.0, Some(WINDOW_HANN));
    let mut dft_struct = vec![Complex::<f64>::zero(); q64.size()];
    let mut dft_kern = vec![Complex::<f64>::zero(); q64.size()];
    let mut out_kern = vec![Complex::<f64>::zero(); q64.size() * 3];
    let mut inputs = vec![0.0_f64; q64.periods()[0] + 1];
    let sample = 0.25_f64;
    q64.qdft_scalar(&sample, &mut dft_struct);

    inputs[0] = sample;
    let head = 1;
    qdft_gedk::qdft_windowed_step_f64(
        &inputs,
        head,
        q64.periods(),
        q64.offsets(),
        q64.weights(),
        q64.fiddles(),
        q64.twiddles(),
        &mut out_kern,
        &mut dft_kern,
        WINDOW_HANN.0,
        WINDOW_HANN.1 / 2.0,
    );
    assert_eq_c64_0ulp("kern_f64_windowed", &dft_kern, &dft_struct);
    let mut y_struct = 0.0_f64;
    q64.iqdft_scalar(&dft_struct, &mut y_struct);
    let y_kern = qdft_gedk::iqdft_step_f64(q64.twiddles(), &dft_kern);
    assert_eq!(y_kern.to_bits(), y_struct.to_bits());
}

#[test]
fn ui_dashboard_implements_render() {
    fn assert_render<T: Render>() {}
    assert_render::<QdftDashboard>();
    let d = QdftDashboard::default();
    assert_eq!(d.backend, "rust");
    assert_eq!(d.n_bins, 211);
}
