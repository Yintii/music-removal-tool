//! CLI for crmrt. Accepts WAV or any format ffmpeg can read (MP4, MOV, MKV,
//! WebM, M4A, MP3, ...). If --out ends in a video extension, the cleaned
//! audio is muxed back into the original video with the picture copied.

use clap::{Parser, Subcommand};
use crmrt::{match_score, read_mono, si_sdr, subtract, synth, to_sr, write_mono, SR};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "music-subtract", version, about = "Reference-guided music removal for field recordings (MVP)")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate a synthetic test case (music + simulated PA/mic channel + speech/noise)
    Synth {
        #[arg(long, default_value = "sim")]
        out_dir: PathBuf,
    },
    /// Subtract a user-supplied reference track from a field recording (WAV or video)
    Process {
        /// Field recording: WAV, MP4, MOV, MKV, WebM, M4A, ...
        #[arg(long)]
        mixture: PathBuf,
        /// Clean reference of the music played (any format ffmpeg reads)
        #[arg(long)]
        reference: PathBuf,
        /// Output: .wav for audio, or .mp4/.mov/.mkv/.webm to keep the video
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 1.0)]
        alpha: f32,
        #[arg(long, default_value_t = 0.0)]
        gmin: f32,
        #[arg(long, default_value_t = 4.0)]
        seg_secs: f32,
        #[arg(long, default_value_t = 48)]
        max_shift: isize,
    },
    /// Measure how strongly the reference is still identifiable in candidate files
    Score {
        #[arg(long)]
        reference: PathBuf,
        #[arg(long, num_args = 1.., required = true)]
        candidates: Vec<PathBuf>,
        /// Optional truth speech track (WAV) for SI-SDR
        #[arg(long)]
        truth: Option<PathBuf>,
    },
}

// ---------------------------------------------------------------------------
// Media handling: WAV straight through, everything else via ffmpeg
// ---------------------------------------------------------------------------

fn ext_of(p: &Path) -> String {
    p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

fn is_wav(p: &Path) -> bool {
    ext_of(p) == "wav"
}

fn is_video(p: &Path) -> bool {
    matches!(ext_of(p).as_str(), "mp4" | "mov" | "mkv" | "webm" | "m4v" | "avi")
}

/// Return a path to a WAV (16 kHz mono float) version of `input`.
/// If `input` is already WAV it is returned unchanged.
fn decode_to_wav(input: &Path) -> Result<PathBuf, String> {

    if is_wav(input) {
        return Ok(input.to_path_buf());
    }
    if !input.exists() {
        return Err(format!("{}: no such file", input.display()));
    }
    let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
    let tmp = std::env::temp_dir().join(format!("crmrt-{}-{}.wav", std::process::id(), stem));
    let status = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .arg("-i").arg(input)
        .args(["-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_f32le"])
        .arg(&tmp)
        .status()
        .map_err(|e| format!("could not run ffmpeg (is it installed?): {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg could not read audio from {}", input.display()));
    }
    Ok(tmp)
}

/// Replace the audio of `video` with the WAV at `wav`, copying the picture stream.
fn mux_audio(video: &Path, wav: &Path, out: &Path) -> Result<(), String> {
    let status =  std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .arg("-i").arg(video)
        .arg("-i").arg(wav)
        .args([
             "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "copy",
             "-af", "aformat=channel_layouts=mono",
             "-ac", "1", "-ar", "48000",
             "-c:a", "aac", "-b:a", "128k",
             "-shortest",
        ])
        .arg(out)
        .status()
        .map_err(|e| format!("could not run ffmpeg: {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg could not write {}", out.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

fn cmd_process(
    mixture: &Path,
    reference: &Path,
    out: &Path,
    alpha: f32,
    gmin: f32,
    seg_secs: f32,
    max_shift: isize,
) -> Result<(), String> {
    let mix_path = decode_to_wav(mixture)?;
    let ref_path = decode_to_wav(reference)?;

    let m = read_mono(&mix_path)?;
    let r = read_mono(&ref_path)?;
    let mix = to_sr(&m.samples, m.rate);
    let rf = to_sr(&r.samples, r.rate);

    let res = subtract(&mix, &rf, seg_secs, max_shift, alpha, gmin);

    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt();
    let peak = res.output.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let (lmin, lmax) = res
        .lags
        .iter()
        .fold((isize::MAX, isize::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));

    // Write the result: back into the video if the output name is a video.
    let wrote_video = is_video(out);
    if wrote_video {
        if !is_video(mixture) {
            return Err(format!(
                "--out {} is a video, but --mixture {} is audio-only; use a .wav output",
                out.display(),
                mixture.display()
            ));
        }
        let tmp_wav = std::env::temp_dir().join(format!("crmrt-{}-cleaned.wav", std::process::id()));
        write_mono(&tmp_wav, SR, &res.output)?;
        mux_audio(mixture, &tmp_wav, out)?;
        let _ = std::fs::remove_file(&tmp_wav);
    } else {
        write_mono(out, SR, &res.output)?;
    }

    println!(
        "mixture   {:.2} s @ {} Hz (source: {})",
        mix.len() as f32 / SR as f32,
        m.rate,
        mixture.display()
    );
    println!(
        "reference {:.2} s @ {} Hz (source: {})",
        rf.len() as f32 / SR as f32,
        r.rate,
        reference.display()
    );
    println!("coarse lag (GCC-PHAT): {:.3} s", res.coarse_lag_sec);
    println!(
        "segment lags: {} segments, span {} samples ({:.2} ms) -> {}",
        res.lags.len(),
        lmax - lmin,
        1000.0 * (lmax - lmin) as f32 / SR as f32,
        if lmax > lmin { "drift tracked per segment" } else { "constant" }
    );
    println!("input RMS {:.4} -> output RMS {:.4} (peak {:.3})", rms(&mix), rms(&res.output), peak);
    if wrote_video {
        println!("wrote {} (video copied, audio replaced with the cleaned 16 kHz track)", out.display());
    } else {
        println!("wrote {}", out.display());
    }
    println!("note: output audio is 16 kHz mono; content above 8 kHz is not modelled in this MVP.");
    Ok(())
}

fn cmd_score(reference: &Path, candidates: &[PathBuf], truth: Option<&Path>) -> Result<(), String> {
    let r = read_mono(&decode_to_wav(reference)?)?;
    let rf = to_sr(&r.samples, r.rate);
    let t = match truth {
        Some(p) => {
            let a = read_mono(&decode_to_wav(p)?)?;
            Some(to_sr(&a.samples, a.rate))
        }
        None => None,
    };

    println!(
        "{:<28} {:>10} {:>10} {:>13} {:>10}",
        "candidate", "ref hashes", "hashes", "match votes", "SI-SDR dB"
    );
    for c in candidates {
        let a = read_mono(&decode_to_wav(c)?)?;
        let s = to_sr(&a.samples, a.rate);
        let st = match_score(&rf, &s);
        let sdr = match &t {
            Some(tr) => format!("{:>10.2}", si_sdr(&s, tr)),
            None => format!("{:>10}", "-"),
        };
        println!(
            "{:<28} {:>10} {:>10} {:>13} {:>10}",
            c.file_name().and_then(|v| v.to_str()).unwrap_or("?"),
            st.ref_hashes,
            st.cand_hashes,
            st.best_offset_votes,
            sdr
        );
    }
    println!("match votes = reference hashes found at one consistent time offset (the identification signal).");
    println!("A successful cleaning reduces it to near zero while SI-SDR of speech stays as high as possible.");
    Ok(())
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.cmd {
        Command::Synth { out_dir } => synth(&out_dir),
        Command::Process { mixture, reference, out, alpha, gmin, seg_secs, max_shift } => {
            cmd_process(&mixture, &reference, &out, alpha, gmin, seg_secs, max_shift)
        }
        Command::Score { reference, candidates, truth } => {
            cmd_score(&reference, &candidates, truth.as_deref())
        }
    }
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

