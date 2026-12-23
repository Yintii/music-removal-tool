//! Minimal desktop GUI for crmrt.
//! Build:  cargo build --release --bin gui
//! Run:    ./target/release/gui
//!
//! Everything happens locally on this machine; no audio is uploaded.

use crmrt::{match_score, read_mono, subtract, synth, to_sr, write_mono, SR};
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};

struct Outcome {
    votes_before: u32,
    votes_after: u32,
    output: PathBuf,
}

struct App {
    mixture: String,
    reference: String,
    output: String,
    alpha: f32,
    gmin: f32,
    running: bool,
    status: String,
    outcome: Option<Outcome>,
    rx: Option<Receiver<Result<Outcome, String>>>,
}

impl Default for App {
    fn default() -> Self {
        App {
            mixture: String::new(),
            reference: String::new(),
            output: String::new(),
            alpha: 1.0,
            gmin: 0.0,
            running: false,
            status: String::new(),
            outcome: None,
            rx: None,
        }
    }
}

impl App {
    fn suggest_output(&mut self) {
        if !self.mixture.is_empty() && self.output.is_empty() {
            let p = PathBuf::from(self.mixture.trim());
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("recording");
            let mut o = p.clone();
            o.set_file_name(format!("{stem}.cleaned.wav"));
            self.output = o.to_string_lossy().into_owned();
        }
    }

    fn start(&mut self) {
        let mixture = PathBuf::from(self.mixture.trim());
        let reference = PathBuf::from(self.reference.trim());
        let out = PathBuf::from(self.output.trim());
        if self.mixture.trim().is_empty() || self.reference.trim().is_empty() || self.output.trim().is_empty() {
            self.status = "Pick the recording, the song, and where to save the result.".into();
            return;
        }
        let (tx, rx) = channel();
        self.rx = Some(rx);
        self.running = true;
        self.outcome = None;
        self.status = "Working… (a 30 s recording takes a few seconds)".into();
        let alpha = self.alpha;
        let gmin = self.gmin;
        std::thread::spawn(move || {
            let _ = tx.send(run_pipeline(&mixture, &reference, &out, alpha, gmin));
        });
    }

    fn make_test(&mut self) {
        match synth(Path::new("sim")) {
            Ok(()) => {
                self.mixture = "sim/mixture.wav".into();
                self.reference = "sim/reference.wav".into();
                self.output = "sim/cleaned.wav".into();
                self.status = "Test recording created in sim/ — press “Clean the recording”.".into();
            }
            Err(e) => self.status = format!("Could not create test recording: {e}"),
        }
    }
}

fn run_pipeline(
    mixture: &Path,
    reference: &Path,
    out: &Path,
    alpha: f32,
    gmin: f32,
) -> Result<Outcome, String> {
    let is_wav = mixture.extension().and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("wav")).unwrap_or(false);
    let tmp_wav;
    let mix_path = if is_wav {
        mixture
    } else {
        tmp_wav = std::env::temp_dir().join("crmrt-mixture.wav");
        crmrt::decode_audio(mixture, &tmp_wav)?;
        &tmp_wav
    };

    let m = read_mono(mixture)?;
    let r = read_mono(reference)?;
    let mix = to_sr(&m.samples, m.rate);
    let rf = to_sr(&r.samples, r.rate);

    let res = subtract(&mix, &rf, 4.0, 48, alpha, gmin);

    let is_video = matches!(
        mixture.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(), Some("mp4" | "mov" | "mkv" | "webm" | "m4v" | "avi")
        );

    if is_video {
        let wav_tmp = std::env::temp_dir().join("crmrt_cleaned.wav");
        write_mono(&wav_tmp, SR, &res.output)?;
        crmrt::mux_audio(mixture, &wav_tmp, out)?;
    } else {
        write_mono(out, SR, &res.output)?;
    }

    // How strongly the song is still findable, before and after.
    let before = match_score(&rf, &mix).best_offset_votes;
    let after = match_score(&rf, &res.output).best_offset_votes;

    Ok(Outcome { votes_before: before, votes_after: after, output: out.to_path_buf() })
}

fn open_with_system(path: &Path) -> String {
    match std::process::Command::new("xdg-open").arg(path).spawn() {
        Ok(_) => String::new(),
        Err(e) => format!("Could not open {}: {e}", path.display()),
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Drag and drop: first empty box gets the file.
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            if let Some(p) = f.path {
                let s = p.to_string_lossy().into_owned();
                if self.mixture.is_empty() {
                    self.mixture = s;
                } else if self.reference.is_empty() {
                    self.reference = s;
                } else {
                    self.output = s;
                }
                self.suggest_output();
            }
        }

        // Pick up the worker result.
        if let Some(rx) = &self.rx {
            match rx.try_recv() {
                Ok(Ok(o)) => {
                    self.running = false;
                    self.rx = None;
                    self.status = "Done.".into();
                    self.outcome = Some(o);
                }
                Ok(Err(e)) => {
                    self.running = false;
                    self.rx = None;
                    self.status = format!("Something went wrong: {e}");
                }
                Err(_) => ctx.request_repaint(),
            }
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Remove background music from a recording");
            ui.label(
                "Pick a field recording and the song that was playing. The song is removed \
                 locally on this computer; nothing is uploaded.",
            );
            ui.add_space(8.0);

            ui.label("1. The recording (WAV)");
            ui.horizontal(|ui| {
                if ui.button("Choose…").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Recording (video or audio)", &["wav", "mp4", "mov", "mkv", "webm", "m4a", "aac"])
                        .pick_file()
                    {
                        self.mixture = p.to_string_lossy().into_owned();
                        self.suggest_output();
                    }
                }
                ui.add(egui::TextEdit::singleline(&mut self.mixture).desired_width(f32::INFINITY));
            });
            ui.add_space(6.0);

            ui.label("2. The song (the clean track, WAV)");
            ui.horizontal(|ui| {
                if ui.button("Choose…").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("WAV audio", &["wav"])
                        .pick_file()
                    {
                        self.reference = p.to_string_lossy().into_owned();
                    }
                }
                ui.add(egui::TextEdit::singleline(&mut self.reference).desired_width(f32::INFINITY));
            });
            ui.add_space(12.0);

            ui.horizontal(|ui| {
                let btn = egui::Button::new("Clean the recording");
                if ui.add_enabled(!self.running, btn).clicked() {
                    self.start();
                }
                if ui.add_enabled(!self.running, egui::Button::new("Make a test recording")).clicked() {
                    self.make_test();
                }
                if ui.add_enabled(self.running, egui::Button::new("Cancel")).clicked() {
                    self.running = false;
                    self.rx = None;
                    self.status = "Cancelled.".into();
                }
            });

            if !self.status.is_empty() {
                ui.add_space(6.0);
                ui.label(self.status.as_str());
            }

            if let Some(o) = &self.outcome {
                ui.add_space(12.0);
                ui.separator();
                ui.heading("Result");
                let identifiable = o.votes_after > 20;
                if identifiable {
                    ui.colored_label(
                        egui::Color32::from_rgb(200, 120, 0),
                        "The song is still findable in the cleaned recording. Try a stronger setting (Advanced).",
                    );
                } else {
                    ui.colored_label(
                        egui::Color32::from_rgb(40, 150, 80),
                        "The song is no longer recognisable by the built-in checker.",
                    );
                }
                ui.label(format!(
                    "Song strength before cleaning: {}  ·  after cleaning: {}",
                    o.votes_before, o.votes_after
                ));
                ui.label(
                    "The checker is a stand-in for the filters video sites use. Passing it is \
                     good evidence, not a guarantee.",
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Play the original").clicked() {
                        let msg = open_with_system(Path::new(self.mixture.trim()));
                        if !msg.is_empty() {
                            self.status = msg;
                        }
                    }
                    if ui.button("Play the cleaned version").clicked() {
                        let msg = open_with_system(&o.output);
                        if !msg.is_empty() {
                            self.status = msg;
                        }
                    }
                    if ui.button("Show the folder").clicked() {
                        if let Some(dir) = o.output.parent() {
                            let msg = open_with_system(dir);
                            if !msg.is_empty() {
                                self.status = msg;
                            }
                        }
                    }
                });
                ui.label(format!("Saved to {}", o.output.display()));
            }

            ui.add_space(12.0);
            egui::CollapsingHeader::new("Advanced").show(ui, |ui| {
                ui.label("Save the cleaned file as:");
                ui.add(egui::TextEdit::singleline(&mut self.output).desired_width(f32::INFINITY));

                ui.add_space(6.0);
                ui.label("How aggressively leftover music is suppressed:");
                ui.add(egui::Slider::new(&mut self.alpha, 0.5..=4.0).text("alpha"));
                ui.small("Higher = less music, thinner voice. Default 1.0.");

                ui.label("Lowest volume allowed for any frequency:");
                ui.add(egui::Slider::new(&mut self.gmin, 0.0..=0.2).text("gmin"));
                ui.small("Raise slightly if the output sounds choppy. Default 0.0.");

                if ui.button("Suggest output name").clicked() {
                    self.output.clear();
                    self.suggest_output();
                }
            });
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions::default();
    eframe::run_native(
        "Remove background music",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}

