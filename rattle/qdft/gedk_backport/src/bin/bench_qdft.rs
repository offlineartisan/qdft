use qdft_gedk::{Complex, QDFT, WINDOW_HANN};
use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

const WARMUP_ROUNDS: usize = 5;
const MEASURE_ROUNDS: usize = 30;
const BLOCK_LEN: usize = 1024;

fn make_multitone_f64(n: usize, sr: f64, freqs: &[f64]) -> Vec<f64> {
    let amp = 1.0 / (freqs.len() as f64);
    (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            freqs
                .iter()
                .enumerate()
                .map(|(k, &f)| amp * (2.0 * PI * f * t + (k as f64) * 0.37).sin())
                .sum()
        })
        .collect()
}

fn summarize(samples_ns: &mut [f64], n_samples: usize, n_bins: usize) -> (f64, f64, f64, f64) {
    samples_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = samples_ns.len() / 2;
    let med_ns = if samples_ns.len().is_multiple_of(2) {
        0.5 * (samples_ns[mid - 1] + samples_ns[mid])
    } else {
        samples_ns[mid]
    };
    let p99_idx = ((samples_ns.len() as f64) * 0.99).ceil() as usize - 1;
    let p99_ns = samples_ns[p99_idx.min(samples_ns.len() - 1)];
    let ns_per_sample = med_ns / (n_samples as f64);
    let ns_per_bin = med_ns / ((n_samples * n_bins) as f64);
    (med_ns, p99_ns, ns_per_sample, ns_per_bin)
}

fn bench_kernel(
    label: &str,
    n_samples: usize,
    n_bins: usize,
    warmup: usize,
    rounds: usize,
    mut f: impl FnMut(),
) {
    for _ in 0..warmup {
        f();
    }
    let mut times_ns = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        let dt = t0.elapsed().as_secs_f64() * 1e9;
        times_ns.push(dt);
    }
    let (med_ns, p99_ns, ns_per_sample, ns_per_bin) = summarize(&mut times_ns, n_samples, n_bins);
    let msamp_s = 1000.0 / ns_per_sample;
    println!(
        "{label:32} med={:8.3} us  p99={:8.3} us  {:7.1} ns/samp  {:6.2} ns/bin  {:6.3} Msamp/s",
        med_ns / 1e3,
        p99_ns / 1e3,
        ns_per_sample,
        ns_per_bin,
        msamp_s,
    );
}

fn main() {
    let tones_44k1 = [110.0, 440.0, 1000.0, 3520.0, 10000.0];
    let tones_8k = [220.0, 440.0, 1000.0, 2500.0];

    let x_44k_f64 = make_multitone_f64(BLOCK_LEN, 44100.0, &tones_44k1);
    let x_8k_f64 = make_multitone_f64(BLOCK_LEN, 8000.0, &tones_8k);
    let x_8k_f32: Vec<f32> = x_8k_f64.iter().map(|&v| v as f32).collect();

    println!(
        "qdft_gedk pinned baseline benchmark (block={BLOCK_LEN}, warmup={WARMUP_ROUNDS}, rounds={MEASURE_ROUNDS})"
    );

    // 1. default_44k1_hann f64/f64 (m=211)
    let mut q_hann =
        QDFT::<f64, f64>::new(44100.0, (50.0, 22050.0), 24.0, 0.0, 0.0, Some(WINDOW_HANN));
    let m_hann = q_hann.size();
    let mut dft_hann = vec![Complex::<f64>::zero(); BLOCK_LEN * m_hann];
    let mut y_hann = vec![0.0_f64; BLOCK_LEN];

    bench_kernel(
        "44k1_hann_f64 qdft",
        BLOCK_LEN,
        m_hann,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_hann.qdft(black_box(&x_44k_f64), black_box(&mut dft_hann));
            black_box(dft_hann[0].re);
        },
    );
    bench_kernel(
        "44k1_hann_f64 iqdft",
        BLOCK_LEN,
        m_hann,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_hann.iqdft(black_box(&dft_hann), black_box(&mut y_hann));
            black_box(y_hann[0]);
        },
    );
    bench_kernel(
        "44k1_hann_f64 e2e",
        BLOCK_LEN,
        m_hann,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_hann.qdft(black_box(&x_44k_f64), black_box(&mut dft_hann));
            q_hann.iqdft(black_box(&dft_hann), black_box(&mut y_hann));
            black_box(y_hann[0]);
        },
    );

    // 2. default_44k1_rect f64/f64 (m=211)
    let mut q_rect = QDFT::<f64, f64>::new(44100.0, (50.0, 22050.0), 24.0, 0.0, 0.0, None);
    let m_rect = q_rect.size();
    let mut dft_rect = vec![Complex::<f64>::zero(); BLOCK_LEN * m_rect];
    let mut y_rect = vec![0.0_f64; BLOCK_LEN];

    bench_kernel(
        "44k1_rect_f64 qdft",
        BLOCK_LEN,
        m_rect,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_rect.qdft(black_box(&x_44k_f64), black_box(&mut dft_rect));
            black_box(dft_rect[0].re);
        },
    );
    bench_kernel(
        "44k1_rect_f64 iqdft",
        BLOCK_LEN,
        m_rect,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_rect.iqdft(black_box(&dft_rect), black_box(&mut y_rect));
            black_box(y_rect[0]);
        },
    );

    // 3. compact_8k_hann f64/f64 (m=64)
    let mut q_c64 =
        QDFT::<f64, f64>::new(8000.0, (100.0, 4000.0), 12.0, 0.0, 0.0, Some(WINDOW_HANN));
    let m_c64 = q_c64.size();
    let mut dft_c64 = vec![Complex::<f64>::zero(); BLOCK_LEN * m_c64];
    let mut y_c64 = vec![0.0_f64; BLOCK_LEN];

    bench_kernel(
        "8k_compact_hann_f64 qdft",
        BLOCK_LEN,
        m_c64,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_c64.qdft(black_box(&x_8k_f64), black_box(&mut dft_c64));
            black_box(dft_c64[0].re);
        },
    );
    bench_kernel(
        "8k_compact_hann_f64 iqdft",
        BLOCK_LEN,
        m_c64,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_c64.iqdft(black_box(&dft_c64), black_box(&mut y_c64));
            black_box(y_c64[0]);
        },
    );

    // 4. compact_8k_hann f32/f32 (m=64)
    let mut q_c32 =
        QDFT::<f32, f32>::new(8000.0, (100.0, 4000.0), 12.0, 0.0, 0.0, Some(WINDOW_HANN));
    let m_c32 = q_c32.size();
    let mut dft_c32 = vec![Complex::<f32>::zero(); BLOCK_LEN * m_c32];
    let mut y_c32 = vec![0.0_f32; BLOCK_LEN];

    bench_kernel(
        "8k_compact_hann_f32f32 qdft",
        BLOCK_LEN,
        m_c32,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_c32.qdft(black_box(&x_8k_f32), black_box(&mut dft_c32));
            black_box(dft_c32[0].re);
        },
    );
    bench_kernel(
        "8k_compact_hann_f32f32 iqdft",
        BLOCK_LEN,
        m_c32,
        WARMUP_ROUNDS,
        MEASURE_ROUNDS,
        || {
            q_c32.iqdft(black_box(&dft_c32), black_box(&mut y_c32));
            black_box(y_c32[0]);
        },
    );
}
