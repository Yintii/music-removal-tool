//! music-subtract — MVP reference-guided music suppressor for field recordings.
//!
//! Pipeline (mono, 16 kHz internal rate):
//!   1. read WAV (any rate) -> mono -> resample to 16 kHz
//!   2. coarse alignment (GCC-PHAT at 4 kHz) between mixture and reference
//!   3. segment the mixture; per segment refine lag (handles clock drift / speed
//!      differences), estimate a complex per-bin channel H = X*conj(A) / |A|^2
//!      by least squares over the segment, subtract M = H*A, then apply a
//!      Wiener-style mask to the residual: Y = G*(X - M),
//!      G = |Y|^2 / (|Y|^2 + alpha*|M|^2)
//!   4. overlap-add segments (periodic Hann, 50 % overlap)
//!
//! Verification (independent of the suppressor):
//!   - landmark fingerprint matcher (Shazam-style peak pairs, offset voting)
//!     to measure how much of the reference is still discoverable
//!   - optional SI-SDR against a known truth track (from `synth`)
//!
//! Subcommands: synth | process | score
//! License: GPL-3.0-or-later

use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;

pub const SR: u32 = 16_000;
const TAPS: usize = 8; //echo tail: TAPS * HOP = 4096 samples ~256ms 
const RIDGE: f32 = 1e-3; //keeps empty bins at h = 0




pub struct Audio {
    pub rate: u32,
    pub samples: Vec<f32>,
}

fn solve_complex(mut a: Vec<Vec<Complex32>>, mut b: Vec<Complex32>) -> Vec<Complex32> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        for r in i + 1..n {
            if a[r][i].norm() > a[piv][i].norm() { piv = r; }
        }
        a.swap(i, piv);
        b.swap(i, piv);
        let d = a[i][i];
        if d.norm() < 1e-12 { continue; }
        for r in i + 1..n {
            let factor = a[r][i] / d;
            for c in i..n {
                let piv_val = a[i][c];
                a[r][c] -= factor * piv_val;
            }
            let bi = b[i];
            b[r] -= factor * bi;
        }
    }
    let mut x = vec![Complex32::new(0.0, 0.0); n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in i + 1..n { s -= a[i][c] * x[c]; }
        let d = a[i][i];
        x[i] = if d.norm() > 1e-12 { s / d } else { Complex32::new(0.0, 0.0) };
    }
    x
}



pub fn read_mono(path: &Path) -> Result<Audio, String> {
    let mut reader =
        hound::WavReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let spec = reader.spec();
    let ch = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?,
        hound::SampleFormat::Int => {
            let scale = 1.0f32 / ((1u64 << (spec.bits_per_sample - 1)) as f32);
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| v as f32 * scale))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?
        }
    };
    let frames = raw.len() / ch.max(1);
    let mut out = Vec::with_capacity(frames);
    for i in 0..frames {
        let mut s = 0.0f32;
        for c in 0..ch {
            s += raw[i * ch + c];
        }
        out.push(s / ch as f32);
    }
    Ok(Audio { rate: spec.sample_rate, samples: out })
}

pub fn write_mono(path: &Path, rate: u32, samples: &[f32]) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| e.to_string())?;
    for &s in samples {
        w.write_sample(s).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Resampling (windowed-sinc, arbitrary ratio)
// ---------------------------------------------------------------------------

pub fn resample_ratio(input: &[f32], ratio: f64) -> Vec<f32> {
    if (ratio - 1.0).abs() < 1e-12 || input.is_empty() {
        return input.to_vec();
    }
    let cutoff = ratio.min(1.0);
    let half = 16i64;
    let n_out = ((input.len() as f64 * ratio).floor() as usize).max(1);
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let t = i as f64 / ratio;
        let center = t.floor() as i64;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in (center - half + 1)..=(center + half) {
            if k < 0 || k as usize >= input.len() {
                continue;
            }
            let x = t - k as f64;
            if x.abs() >= half as f64 {
                continue;
            }
            let y = PI as f64 * x * cutoff;
            let sinc = if y.abs() < 1e-12 { 1.0 } else { y.sin() / y };
            let w = 0.5 * (1.0 + (PI as f64 * x / half as f64).cos());
            let c = sinc * cutoff * w;
            acc += input[k as usize] as f64 * c;
            wsum += c;
        }
        out.push(if wsum.abs() > 1e-9 { (acc / wsum) as f32 } else { 0.0 });
    }
    out
}

pub fn to_sr(samples: &[f32], from: u32) -> Vec<f32> {
    resample_ratio(samples, SR as f64 / from as f64)
}

// ---------------------------------------------------------------------------
// STFT / ISTFT (Hann, arbitrary hop; synthesis normalised by sum of w^2)
// ---------------------------------------------------------------------------

fn hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos())
        .collect()
}

fn stft(x: &[f32], n: usize, hop: usize) -> Vec<Vec<Complex32>> {
    let window = hann(n);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let n_frames = if x.len() < n { 1 } else { (x.len() - n) / hop + 1 };
    let mut frames = Vec::with_capacity(n_frames);
    let mut buf = vec![Complex32::new(0.0, 0.0); n];
    for t in 0..n_frames {
        let start = t * hop;
        for i in 0..n {
            let v = if start + i < x.len() { x[start + i] * window[i] } else { 0.0 };
            buf[i] = Complex32::new(v, 0.0);
        }
        fft.process(&mut buf);
        frames.push(buf.clone());
    }
    frames
}

fn istft(frames: &[Vec<Complex32>], n: usize, hop: usize, out_len: usize) -> Vec<f32> {
    let window = hann(n);
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(n);
    let mut out = vec![0.0f32; out_len];
    let mut wsum = vec![0.0f32; out_len];
    let mut buf = vec![Complex32::new(0.0, 0.0); n];
    let scale = 1.0 / n as f32;
    for (t, frame) in frames.iter().enumerate() {
        buf.copy_from_slice(frame);
        ifft.process(&mut buf);
        let start = t * hop;
        for i in 0..n {
            let idx = start + i;
            if idx >= out_len {
                break;
            }
            out[idx] += buf[i].re * scale * window[i];
            wsum[idx] += window[i] * window[i];
        }
    }
    for i in 0..out_len {
        if wsum[i] > 1e-6 {
            out[i] /= wsum[i];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Alignment
// ---------------------------------------------------------------------------

/// GCC-PHAT cross-correlation. Returns lag d such that x[n] ~= r[n - d].
fn gcc_phat(x: &[f32], r: &[f32], max_lag: isize) -> isize {
    let n = (x.len() + r.len()).next_power_of_two();
    let mut fx = vec![Complex32::new(0.0, 0.0); n];
    let mut fr = vec![Complex32::new(0.0, 0.0); n];
    for (i, &v) in x.iter().enumerate() {
        fx[i].re = v;
    }
    for (i, &v) in r.iter().enumerate() {
        fr[i].re = v;
    }
    let mut planner = FftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(n);
    let inv = planner.plan_fft_inverse(n);
    fwd.process(&mut fx);
    fwd.process(&mut fr);
    for i in 0..n {
        let c = fx[i] * fr[i].conj();
        let mag = c.norm();
        fx[i] = if mag > 1e-12 { c / mag } else { Complex32::new(0.0, 0.0) };
    }
    inv.process(&mut fx);
    let mut best = 0isize;
    let mut best_val = f32::MIN;
    for l in -max_lag..=max_lag {
        let idx = if l >= 0 { l as usize } else { (n as isize + l) as usize };
        if idx >= n {
            continue;
        }
        let v = fx[idx].re;
        if v > best_val {
            best_val = v;
            best = l;
        }
    }
    best
}

/// Refine lag for one segment by maximising normalised correlation.
fn best_lag(
    x: &[f32],
    r: &[f32],
    start: usize,
    len: usize,
    center: isize,
    radius: isize,
) -> isize {
    let mut best = center;
    let mut best_score = f64::MIN;
    for lag in (center - radius)..=(center + radius) {
        let mut dot = 0.0f64;
        let mut ex = 0.0f64;
        let mut er = 0.0f64;
        for i in 0..len {
            let xi = match x.get(start + i) {
                Some(&v) => v,
                None => break,
            };
            let j = start as isize + i as isize - lag;
            if j < 0 || j as usize >= r.len() {
                continue;
            }
            let ri = r[j as usize];
            dot += xi as f64 * ri as f64;
            ex += (xi as f64) * (xi as f64);
            er += (ri as f64) * (ri as f64);
        }
        let score = dot / (ex * er).sqrt().max(1e-12);
        if score > best_score {
            best_score = score;
            best = lag;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Suppression core
// ---------------------------------------------------------------------------

const N_FFT: usize = 2048;
const HOP: usize = 512;


/// Per-frequency K-tap channel: music estimate m[t,f] = sum_k h[k][f] * ref[t-k][f].
fn process_segment(x: &[f32], a: &[f32], alpha: f32, gmin: f32) -> Vec<f32> {
    let pad = N_FFT;
    let len = x.len();
    let mut xp = vec![0.0f32; len + 2 * pad];
    let mut ap = vec![0.0f32; len + 2 * pad];
    xp[pad..pad + len].copy_from_slice(x);
    ap[pad..pad + len].copy_from_slice(a);

    let xf = stft(&xp, N_FFT, HOP);
    let af = stft(&ap, N_FFT, HOP);
    let nt = xf.len();

    let mut h = vec![vec![Complex32::new(0.0, 0.0); N_FFT]; TAPS];

    for f in 0..N_FFT {
        let mut r = vec![vec![Complex32::new(0.0, 0.0); TAPS]; TAPS];
        let mut p = vec![Complex32::new(0.0, 0.0); TAPS];
        let mut energy = 0.0f32;
        for t in 0..nt {
            energy += af[t][f].norm_sqr();
            for k in 0..TAPS {
                if t < k { continue; }
                let ak = af[t - k][f];
                p[k] += ak.conj() * xf[t][f];
                for l in 0..TAPS {
                    if t < l { continue; }
                    r[k][l] += ak.conj() * af[t - l][f];
                }
            }
        }
        if energy <= 0.0 { continue; }
        for k in 0..TAPS { r[k][k] += Complex32::new(RIDGE * energy, 0.0); }
        let sol = solve_complex(r, p);
        for k in 0..TAPS { h[k][f] = sol[k]; }
    }

    let mut out_frames = Vec::with_capacity(nt);
    for t in 0..nt {
        let mut fr = vec![Complex32::new(0.0, 0.0); N_FFT];
        for f in 0..N_FFT {
            let mut m = Complex32::new(0.0, 0.0);
            for k in 0..TAPS {
                if t >= k { m += h[k][f] * af[t - k][f]; }
            }
            let y = xf[t][f] - m;
            let py = y.norm_sqr();
            let pm = m.norm_sqr();
            let g = (py / (py + alpha * pm + 1e-12)).clamp(gmin, 1.0);
            fr[f] = y * g;
        }
        out_frames.push(fr);
    }

    let y = istft(&out_frames, N_FFT, HOP, len + 2 * pad);
    y[pad..pad + len].to_vec()
}

pub struct SubtractResult {
    pub output: Vec<f32>,
    pub coarse_lag_sec: f32,
    pub lags: Vec<isize>,
}

/// mixture and reference must both be mono at 16 kHz.
pub fn subtract(mixture: &[f32], reference: &[f32], seg_secs: f32, max_shift: isize, alpha: f32, gmin: f32) -> SubtractResult {
    // Coarse alignment at 4 kHz over the full signals.
    let mix4 = resample_ratio(mixture, 0.25);
    let ref4 = resample_ratio(reference, 0.25);
    let lag4 = gcc_phat(&mix4, &ref4, ref4.len() as isize);
    let coarse = lag4 * 4;

    let seg_len = ((seg_secs * SR as f32) as usize).max(N_FFT * 4);
    let hop = seg_len / 2;
    let ola = hann(seg_len);
    let len = mixture.len();
    let mut out = vec![0.0f32; len];
    let mut wsum = vec![0.0f32; len];
    let mut lags = Vec::new();

    let mut s = 0usize;
    while s < len {
        let avail = (len - s).min(seg_len);
        let mut xseg = vec![0.0f32; seg_len];
        xseg[..avail].copy_from_slice(&mixture[s..s + avail]);

        let lag = best_lag(mixture, reference, s, avail, coarse, max_shift);
        lags.push(lag);

        let mut aseg = vec![0.0f32; seg_len];
        for i in 0..seg_len {
            let j = s as isize + i as isize - lag;
            if j >= 0 && (j as usize) < reference.len() {
                aseg[i] = reference[j as usize];
            }
        }

        let y = process_segment(&xseg, &aseg, alpha, gmin);
        for i in 0..avail {
            out[s + i] += y[i] * ola[i];
            wsum[s + i] += ola[i];
        }
        s += hop;
    }
    for i in 0..len {
        if wsum[i] > 1e-3 {
            out[i] /= wsum[i];
        }
    }
    SubtractResult { output: out, coarse_lag_sec: coarse as f32 / SR as f32, lags }
}

// ---------------------------------------------------------------------------
// Landmark fingerprint matcher (verification proxy)
// ---------------------------------------------------------------------------

fn fingerprint(x: &[f32]) -> Vec<(u64, u32)> {
    let n = 1024usize;
    let hop = 256usize;
    let frames = stft(x, n, hop);
    let nf = n / 2 + 1;
    let nt = frames.len();
    let mut mag = vec![0.0f32; nt * nf];
    for t in 0..nt {
        for f in 0..nf {
            mag[t * nf + f] = frames[t][f].norm();
        }
    }

    let mut peaks: Vec<(usize, usize, f32)> = Vec::new();
    if nt < 3 {
        return Vec::new();
    }
    for t in 1..nt - 1 {
        let row_sum: f32 = mag[t * nf..(t + 1) * nf].iter().sum();
        let thr = (row_sum / nf as f32) * 2.0;
        let mut cand: Vec<(usize, f32)> = Vec::new();
        for f in 2..nf - 2 {
            let m = mag[t * nf + f];
            if m < thr {
                continue;
            }
            let row = &mag[t * nf..(t + 1) * nf];
            if !(m >= row[f - 1] && m >= row[f + 1] && m >= row[f - 2] && m >= row[f + 2]) {
                continue;
            }
            if m <= mag[(t - 1) * nf + f] || m <= mag[(t + 1) * nf + f] {
                continue;
            }
            cand.push((f, m));
        }
        cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for &(f, m) in cand.iter().take(4) {
            peaks.push((t, f, m));
        }
    }

    let mut hashes = Vec::new();
    for (i, &(t1, f1, _)) in peaks.iter().enumerate() {
        let mut count = 0;
        for &(t2, f2, _) in peaks.iter().skip(i + 1) {
            if t2 <= t1 {
                continue;
            }
            let dt = t2 - t1;
            if dt > 40 {
                break;
            }
            if f1 == f2 {
                continue;
            }
            let key = ((f1 as u64) << 32) | ((f2 as u64) << 8) | (dt as u64 & 0xff);
            hashes.push((key, t1 as u32));
            count += 1;
            if count >= 6 {
                break;
            }
        }
    }
    hashes
}

pub struct MatchStats {
    pub best_offset_votes: u32,
    pub matched_hashes: u32,
    pub ref_hashes: usize,
    pub cand_hashes: usize,
}

pub fn match_score(reference: &[f32], candidate: &[f32]) -> MatchStats {
    let rfp = fingerprint(reference);
    let cfp = fingerprint(candidate);
    let mut map: HashMap<u64, Vec<u32>> = HashMap::new();
    for &(k, t) in &rfp {
        map.entry(k).or_default().push(t);
    }
    let mut votes: HashMap<i64, u32> = HashMap::new();
    let mut matched = 0u32;
    for &(k, tc) in &cfp {
        if let Some(ts) = map.get(&k) {
            matched += 1;
            for &tr in ts {
                *votes.entry(tc as i64 - tr as i64).or_default() += 1;
            }
        }
    }
    MatchStats {
        best_offset_votes: votes.values().cloned().max().unwrap_or(0),
        matched_hashes: matched,
        ref_hashes: rfp.len(),
        cand_hashes: cfp.len(),
    }
}

pub fn si_sdr(est: &[f32], truth: &[f32]) -> f32 {
    let n = est.len().min(truth.len());
    let mut dot = 0.0f64;
    let mut e_t = 0.0f64;
    for i in 0..n {
        dot += est[i] as f64 * truth[i] as f64;
        e_t += (truth[i] as f64) * (truth[i] as f64);
    }
    let s = if e_t > 0.0 { dot / e_t } else { 0.0 };
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n {
        let st = s * truth[i] as f64;
        num += st * st;
        let e = est[i] as f64 - st;
        den += e * e;
    }
    10.0 * (num / den.max(1e-12)).log10() as f32
}

// ---------------------------------------------------------------------------
// Synthetic test case
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 11) as f32) / ((1u64 << 53) as f32) * 2.0 - 1.0
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next_f32() * 0.5 + 0.5) * (hi - lo)
    }
}

/// A crude chord organ piece: 4-chord loop, 2.5 s per chord, plus a noise beat.
fn make_music(secs: f32) -> Vec<f32> {
    let n = (secs * SR as f32) as usize;
    let mut out = vec![0.0f32; n];
    let chords: [[f32; 4]; 4] = [
        [220.00, 277.18, 329.63, 440.00],
        [196.00, 246.94, 293.66, 392.00],
        [174.61, 220.00, 261.63, 349.23],
        [164.81, 207.65, 246.94, 329.63],
    ];
    let chord_len = (2.5 * SR as f32) as usize;
    let mut rng = Rng::new(0xC0FFEE);
    for i in 0..n {
        let ci = (i / chord_len) % chords.len();
        let frac = (i % chord_len) as f32 / chord_len as f32;
        let env = (frac * 8.0).min(1.0).min((1.0 - frac) * 8.0).max(0.0);
        let t = i as f32 / SR as f32;
        let mut s = 0.0f32;
        for &f0 in chords[ci].iter() {
            for k in 1..=4 {
                let amp = 0.30 / k as f32;
                s += amp * (2.0 * PI * f0 * k as f32 * t).sin();
            }
        }
        out[i] = s * env * 0.35;
    }
    // beat: short noise bursts every 0.5 s
    let beat_len = (0.5 * SR as f32) as usize;
    for b in 0..(n / beat_len) {
        let start = b * beat_len;
        for i in 0..(beat_len / 3).min(n - start) {
            let e = (-(i as f32) / (beat_len as f32 / 14.0)).exp();
            out[start + i] += rng.next_f32() * e * 0.22;
        }
    }
    out
}

/// Simulated PA + phone-mic path: early echoes, low-pass, saturation, gain.
fn sim_channel(x: &[f32]) -> Vec<f32> {
    let echoes: [(usize, f32); 5] = [(0, 1.0), (37, 0.45), (113, 0.30), (251, 0.22), (600, 0.12)];
    let mut y = vec![0.0f32; x.len() + 2000];
    for (i, &v) in x.iter().enumerate() {
        for &(d, g) in echoes.iter() {
            y[i + d] += v * g;
        }
    }
    let a = 0.25f32;
    let mut lp = 0.0f32;
    for v in y.iter_mut() {
        lp += a * (*v - lp);
        *v = lp;
    }
    let drive = 2.5f32;
    let norm = drive.tanh();
    for v in y.iter_mut() {
        *v = (*v * drive).tanh() / norm * 0.55;
    }
    y
}

/// Speech-like signal: voiced syllables (harmonic stacks) with gaps.
fn sim_speech(n: usize, seed: u64) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    let mut rng = Rng::new(seed);
    let mut pos = 0usize;
    let mut phase = 0.0f32;
    while pos < n {
        let sil = (rng.range(0.03, 0.25) * SR as f32) as usize;
        pos += sil;
        if pos >= n {
            break;
        }
        let syl_len = (rng.range(0.11, 0.26) * SR as f32) as usize;
        let f0 = rng.range(95.0, 240.0);
        // consonant-ish noise burst at the start
        let burst = (0.03 * SR as f32) as usize;
        for i in 0..burst.min(n - pos) {
            let e = 1.0 - i as f32 / burst as f32;
            out[pos + i] += rng.next_f32() * e * 0.10;
        }
        for i in 0..syl_len.min(n - pos) {
            let frac = i as f32 / syl_len as f32;
            let env = (PI * frac).sin().powf(0.6);
            phase += 2.0 * PI * f0 / SR as f32;
            let mut s = 0.0f32;
            for k in 1..=8 {
                s += (phase * k as f32).sin() / k as f32;
            }
            out[pos + i] += s * env * 0.22;
        }
        pos += syl_len;
    }
    out
}

pub fn synth(out_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let reference = make_music(20.0);
    // The PA plays the track; phone clock differs slightly -> tiny speed drift.
    let played = resample_ratio(&reference, 0.99997);
    let played = sim_channel(&played);

    let mix_len = 30 * SR as usize;
    let music_off = 6 * SR as usize;
    let mut truth_music = vec![0.0f32; mix_len];
    let copy_n = played.len().min(mix_len - music_off);
    truth_music[music_off..music_off + copy_n].copy_from_slice(&played[..copy_n]);

    let mut truth_speech = sim_speech(mix_len, 0x5EED);
    let mut rng = Rng::new(12345);
    for v in truth_speech.iter_mut() {
        *v += rng.next_f32() * 0.012; // street noise floor
    }

    let mut peak = 0.0f32;
    for i in 0..mix_len {
        peak = peak.max((truth_music[i] + truth_speech[i]).abs());
    }
    let scale = if peak > 0.9 { 0.9 / peak } else { 1.0 };
    for i in 0..mix_len {
        truth_music[i] *= scale;
        truth_speech[i] *= scale;
    }
    let mixture: Vec<f32> = (0..mix_len).map(|i| truth_music[i] + truth_speech[i]).collect();

    write_mono(&out_dir.join("reference.wav"), SR, &reference)?;
    write_mono(&out_dir.join("mixture.wav"), SR, &mixture)?;
    write_mono(&out_dir.join("truth_music.wav"), SR, &truth_music)?;
    write_mono(&out_dir.join("truth_speech.wav"), SR, &truth_speech)?;

    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    println!("wrote {}/:", out_dir.display());
    println!("  reference.wav      20 s clean track (the 'song')");
    println!("  mixture.wav        30 s field recording; music from t=6 s, with channel, drift, speech, noise");
    println!("  truth_music.wav    true music contribution in the mixture");
    println!("  truth_speech.wav   everything else (speech + noise)");
    println!(
        "  levels: music RMS {:.4}, speech/noise RMS {:.4}  (~{:.1} dB SNR)",
        rms(&truth_music),
        rms(&truth_speech),
        20.0 * (rms(&truth_music) / rms(&truth_speech)).log10()
    );
    println!("\ntry:");
    println!(
        "  music-subtract process --mixture {0}/mixture.wav --reference {0}/reference.wav --out {0}/cleaned.wav",
        out_dir.display()
    );
    println!(
        "  music-subtract score --reference {0}/reference.wav --candidates {0}/mixture.wav {0}/cleaned.wav --truth {0}/truth_speech.wav",
        out_dir.display()
    );
    Ok(())
}

pub fn decode_audio(input: &Path, out_wav: &Path) -> Result<(), String> {
    let status = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .arg("-i").args(input)
        .args(["-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_f321e"])
        .arg(out_wav)
        .status()
        .map_err(|e| format!("could not run ffmpeg: {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg could not read audio from {}", input.display()));
    }
    Ok(())
}

pub fn mux_audio(video: &Path, wav: &Path, out: &Path) -> Result<(), String>{
    let status = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .arg("-i").arg(video)
        .arg("-i").arg(wav)
        .args(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest"])
        .arg(out)
        .status()
        .map_err(|e| format!("could not run ffmpeg: {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg could not write {}", out.display()));
    }
    Ok(())
}

