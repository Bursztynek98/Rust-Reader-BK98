//! Wilga TTS engine wrapper using `wasmi` (for `wilga_pl.wasm` text normalization & phonemization)
//! and `ort` (ONNX Runtime) for `pl/model.onnx` speech synthesis at 24 kHz.

use anyhow::{anyhow, Context, Result};
use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::value::Tensor;
use regex::Regex;
use reqwest::blocking::Client;
use serde::Deserialize;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::Instant;
use tauri::{AppHandle, Emitter};
use wasmi::{Engine, Linker, Memory, Module, Store, TypedFunc};

use crate::tts_engine::{GeneratedAudio, TtsDownloadProgressPayload, VoiceDefinition};

const WILGA_BASE_URL: &str = "https://huggingface.co/lion-ai/wilga/resolve/main";
const PEAK_LIMIT: f32 = 0.99;

#[derive(Debug, Clone, Deserialize)]
pub struct WilgaConfig {
    pub sample_rate: u32,
    pub voices: Vec<String>,
    pub max_tokens: usize,
    pub max_frames: i64,
    #[serde(default)]
    pub inputs: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct NormalizeResult {
    text: String,
}

#[derive(Debug, Deserialize)]
struct PhonemizeResult {
    #[serde(default)]
    ids: Vec<i64>,
    #[serde(default)]
    stress: Vec<i64>,
    error: Option<String>,
}

struct WilgaFrontend {
    store: Store<()>,
    memory: Memory,
    alloc: TypedFunc<i32, i32>,
    free_string: TypedFunc<i32, ()>,
    normalize_fn: Option<TypedFunc<(i32, i32), i32>>,
    phonemize_fn: TypedFunc<(i32, i32), i32>,
}

impl WilgaFrontend {
    fn from_wasm_bytes(wasm_bytes: &[u8]) -> Result<Self> {
        let engine = Engine::default();
        let module = Module::new(&engine, wasm_bytes)
            .map_err(|e| anyhow!("Failed to parse wilga_pl.wasm: {e}"))?;
        let mut store = Store::new(&engine, ());
        let linker = Linker::<()>::new(&engine);
        let instance = linker
            .instantiate_and_start(&mut store, &module)
            .map_err(|e| anyhow!("Failed to instantiate wilga_pl.wasm: {e}"))?;

        let memory = instance
            .get_memory(&store, "memory")
            .ok_or_else(|| anyhow!("wilga_pl.wasm missing 'memory' export"))?;
        let alloc = instance
            .get_typed_func::<i32, i32>(&store, "alloc")
            .map_err(|e| anyhow!("wilga_pl.wasm missing 'alloc': {e}"))?;
        let free_string = instance
            .get_typed_func::<i32, ()>(&store, "free_string")
            .map_err(|e| anyhow!("wilga_pl.wasm missing 'free_string': {e}"))?;
        let normalize_fn = instance
            .get_typed_func::<(i32, i32), i32>(&store, "normalize")
            .ok();
        let phonemize_fn = instance
            .get_typed_func::<(i32, i32), i32>(&store, "phonemize")
            .map_err(|e| anyhow!("wilga_pl.wasm missing 'phonemize': {e}"))?;

        Ok(Self {
            store,
            memory,
            alloc,
            free_string,
            normalize_fn,
            phonemize_fn,
        })
    }

    fn call_json(&mut self, func: &TypedFunc<(i32, i32), i32>, text: &str) -> Result<String> {
        let bytes = text.as_bytes();
        let len = i32::try_from(bytes.len()).context("Input text too large for WASM")?;
        let ptr = self
            .alloc
            .call(&mut self.store, len)
            .map_err(|e| anyhow!("WASM alloc failed: {e}"))?;

        self.memory
            .write(&mut self.store, ptr as usize, bytes)
            .map_err(|e| anyhow!("WASM memory write failed: {e}"))?;

        let out_ptr = func
            .call(&mut self.store, (ptr, len))
            .map_err(|e| anyhow!("WASM call failed: {e}"))?;

        let json_str = {
            let data = self.memory.data(&self.store);
            let start = out_ptr as usize;
            if start >= data.len() {
                return Err(anyhow!("WASM output pointer out of bounds"));
            }
            let nul_pos = data[start..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| anyhow!("WASM output string is not null-terminated"))?;
            String::from_utf8(data[start..start + nul_pos].to_vec())
                .context("WASM output is not valid UTF-8")?
        };

        let _ = self.free_string.call(&mut self.store, out_ptr);
        Ok(json_str)
    }

    fn normalize(&mut self, text: &str) -> Result<String> {
        if let Some(func) = self.normalize_fn.clone() {
            let json = self.call_json(&func, text)?;
            let parsed: NormalizeResult =
                serde_json::from_str(&json).context("Failed to parse Wilga normalize JSON")?;
            Ok(parsed.text)
        } else {
            Ok(text.to_string())
        }
    }

    fn phonemize(&mut self, text: &str) -> Result<Option<(Vec<i64>, Vec<i64>)>> {
        let func = self.phonemize_fn.clone();
        let json = self.call_json(&func, text)?;
        let parsed: PhonemizeResult =
            serde_json::from_str(&json).context("Failed to parse Wilga phonemize JSON")?;
        if let Some(err) = parsed.error {
            if err.contains("nothing to pronounce") {
                return Ok(None);
            }
            return Err(anyhow!("Wilga phonemize error: {}", err));
        }
        if parsed.ids.is_empty() {
            return Ok(None);
        }
        Ok(Some((parsed.ids, parsed.stress)))
    }
}

pub struct WilgaTts {
    frontend: WilgaFrontend,
    session: Session,
    config: WilgaConfig,
    active_voice_index: usize,
}

impl WilgaTts {
    pub fn load(
        model_dir: &Path,
        voice_name: &str,
        voice_def: &VoiceDefinition,
        app_handle: Option<&AppHandle>,
    ) -> Result<Self> {
        ensure_wilga_files_downloaded(model_dir, voice_def, app_handle)?;

        if let Some(app) = app_handle {
            let _ = app.emit(
                "tts_download_progress",
                TtsDownloadProgressPayload {
                    voice_key: voice_def.key.to_string(),
                    voice_name: voice_def.name.to_string(),
                    downloaded_bytes: 0,
                    total_bytes: 0,
                    pct: 100.0,
                    status: "loading_into_memory".to_string(),
                    error_msg: None,
                },
            );
        }

        let config_path = model_dir.join("config.json");
        let config_str = fs::read_to_string(&config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?;
        let config: WilgaConfig =
            serde_json::from_str(&config_str).context("Failed to parse Wilga config.json")?;

        let wasm_path = model_dir.join("wilga_pl.wasm");
        let wasm_bytes = fs::read(&wasm_path)
            .with_context(|| format!("Failed to read {}", wasm_path.display()))?;
        let frontend = WilgaFrontend::from_wasm_bytes(&wasm_bytes)?;

        let onnx_path = model_dir.join("model.onnx");
        let session = Session::builder()
            .map_err(|e| anyhow!("Failed to create ORT session builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow!("Failed to set ORT intra threads: {e}"))?
            .commit_from_file(&onnx_path)
            .map_err(|e| anyhow!("Failed to load Wilga model.onnx: {e}"))?;

        let mut tts = Self {
            frontend,
            session,
            config,
            active_voice_index: 0,
        };
        tts.set_voice(voice_name)?;
        Ok(tts)
    }

    pub fn set_voice(&mut self, voice_name: &str) -> Result<()> {
        let idx = self
            .config
            .voices
            .iter()
            .position(|v| v == voice_name)
            .ok_or_else(|| {
                anyhow!(
                    "Unknown Wilga voice '{}'. Available: {:?}",
                    voice_name,
                    self.config.voices
                )
            })?;
        self.active_voice_index = idx;
        Ok(())
    }

    pub fn generate(&mut self, text: &str, speed: f32) -> Result<GeneratedAudio> {
        let start = Instant::now();
        let limit = self.config.max_tokens.saturating_sub(12);
        let mut waves: Vec<Vec<f32>> = Vec::new();

        let sentence_list = split_sentences_pl(&ensure_finished(text));
        for sentence in sentence_list {
            let normalized = self.frontend.normalize(&sentence.to_lowercase())?;
            self.synthesize_piece(&normalized, speed, limit, &mut waves)?;
        }

        if waves.is_empty() {
            return Err(anyhow!("Wilga: nothing in the text could be read"));
        }

        let total_len: usize = waves.iter().map(|w| w.len()).sum();
        let mut audio = Vec::with_capacity(total_len);
        for w in waves {
            audio.extend_from_slice(&w);
        }
        limit_peak(&mut audio);

        let duration_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(GeneratedAudio {
            samples: audio,
            sample_rate: self.config.sample_rate,
            duration_ms,
        })
    }

    fn synthesize_piece(
        &mut self,
        piece: &str,
        speed: f32,
        token_limit: usize,
        waves: &mut Vec<Vec<f32>>,
    ) -> Result<()> {
        let Some((ids, stress)) = self.frontend.phonemize(piece)? else {
            return Ok(());
        };

        if ids.len() <= token_limit {
            if let Some(samples) = self.run_utterance(&ids, &stress, speed)? {
                waves.push(samples);
                return Ok(());
            }
        }

        let sub_pieces = split_shorter(piece);
        if sub_pieces.is_empty() {
            return Err(anyhow!(
                "Wilga: one word is too long to speak: {}",
                piece.chars().take(40).collect::<String>()
            ));
        }
        for sub in sub_pieces {
            self.synthesize_piece(&sub, speed, token_limit, waves)?;
        }
        Ok(())
    }

    fn run_utterance(
        &mut self,
        ids: &[i64],
        stress: &[i64],
        speed: f32,
    ) -> Result<Option<Vec<f32>>> {
        let n = ids.len();
        let tokens_arr = Array2::from_shape_vec((1, n), ids.to_vec())
            .context("Failed to build tokens array")?;
        let stress_arr = Array2::from_shape_vec((1, n), stress.to_vec())
            .context("Failed to build stress array")?;
        let voice_arr = Array1::from_vec(vec![self.active_voice_index as i64]);
        let speed_arr = Array1::from_vec(vec![speed]);
        let pitch_shift_arr = Array1::from_vec(vec![0.0_f32]);
        let pitch_range_arr = Array1::from_vec(vec![1.0_f32]);

        let has_express = self.config.inputs.iter().any(|i| i == "express")
            || self.session.inputs().iter().any(|i| i.name() == "express");

        let tokens_t = Tensor::from_array(tokens_arr)
            .map_err(|e| anyhow!("Failed to create tokens tensor: {e}"))?;
        let stress_t = Tensor::from_array(stress_arr)
            .map_err(|e| anyhow!("Failed to create stress tensor: {e}"))?;
        let voice_t = Tensor::from_array(voice_arr)
            .map_err(|e| anyhow!("Failed to create voice tensor: {e}"))?;
        let speed_t = Tensor::from_array(speed_arr)
            .map_err(|e| anyhow!("Failed to create speed tensor: {e}"))?;
        let pitch_shift_t = Tensor::from_array(pitch_shift_arr)
            .map_err(|e| anyhow!("Failed to create pitch_shift tensor: {e}"))?;
        let pitch_range_t = Tensor::from_array(pitch_range_arr)
            .map_err(|e| anyhow!("Failed to create pitch_range tensor: {e}"))?;

        let outputs = if has_express {
            let express_arr = Array2::<f32>::zeros((1, 2));
            let express_t = Tensor::from_array(express_arr)
                .map_err(|e| anyhow!("Failed to create express tensor: {e}"))?;
            self.session
                .run(ort::inputs![
                    "tokens" => tokens_t,
                    "stress" => stress_t,
                    "voice" => voice_t,
                    "speed" => speed_t,
                    "pitch_shift" => pitch_shift_t,
                    "pitch_range" => pitch_range_t,
                    "express" => express_t,
                ])
                .map_err(|e| anyhow!("Wilga ONNX inference failed: {e}"))?
        } else {
            self.session
                .run(ort::inputs![
                    "tokens" => tokens_t,
                    "stress" => stress_t,
                    "voice" => voice_t,
                    "speed" => speed_t,
                    "pitch_shift" => pitch_shift_t,
                    "pitch_range" => pitch_range_t,
                ])
                .map_err(|e| anyhow!("Wilga ONNX inference failed: {e}"))?
        };

        let (_, durations) = outputs["durations"]
            .try_extract_tensor::<i64>()
            .map_err(|e| anyhow!("Failed to extract Wilga durations: {e}"))?;
        let total_frames: i64 = durations.iter().sum();
        if total_frames > self.config.max_frames {
            return Ok(None);
        }

        let (_, audio) = outputs["audio"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to extract Wilga audio: {e}"))?;

        Ok(Some(audio.to_vec()))
    }
}

pub fn is_wilga_downloaded(model_dir: &Path) -> bool {
    model_dir.join("model.onnx").is_file()
        && model_dir.join("config.json").is_file()
        && model_dir.join("wilga_pl.wasm").is_file()
}

fn ensure_wilga_files_downloaded(
    model_dir: &Path,
    voice_def: &VoiceDefinition,
    app_handle: Option<&AppHandle>,
) -> Result<()> {
    if is_wilga_downloaded(model_dir) {
        return Ok(());
    }

    fs::create_dir_all(model_dir)?;
    let client = Client::builder()
        .user_agent("Wilga-ONNX-Rust-Downloader")
        .build()?;

    let files = [
        ("pl/config.json", "config.json"),
        ("web/wilga_pl.wasm", "wilga_pl.wasm"),
        ("pl/model.onnx", "model.onnx"),
    ];

    for (remote_rel, local_name) in files {
        let dest_path = model_dir.join(local_name);
        if dest_path.is_file() {
            continue;
        }
        let url = format!("{WILGA_BASE_URL}/{remote_rel}");
        println!("Downloading Wilga asset: {} ...", url);

        let mut response = client.get(&url).send().context("Wilga HTTP download failed")?;
        if !response.status().is_success() {
            let err_msg = format!("HTTP error status: {} for {}", response.status(), url);
            if let Some(app) = app_handle {
                let _ = app.emit(
                    "tts_download_progress",
                    TtsDownloadProgressPayload {
                        voice_key: voice_def.key.to_string(),
                        voice_name: voice_def.name.to_string(),
                        downloaded_bytes: 0,
                        total_bytes: 0,
                        pct: 0.0,
                        status: "error".to_string(),
                        error_msg: Some(err_msg.clone()),
                    },
                );
            }
            return Err(anyhow!(err_msg));
        }

        let total_bytes = response.content_length().unwrap_or(0);
        let mut downloaded_bytes: Vec<u8> = Vec::new();
        let mut buffer = [0u8; 16384];
        let mut last_emit = Instant::now();

        loop {
            let bytes_read = response.read(&mut buffer)?;
            if bytes_read == 0 {
                break;
            }
            downloaded_bytes.extend_from_slice(&buffer[..bytes_read]);

            if local_name == "model.onnx" {
                if let Some(app) = app_handle {
                    if last_emit.elapsed().as_millis() > 100
                        || downloaded_bytes.len() as u64 == total_bytes
                    {
                        last_emit = Instant::now();
                        let downloaded_len = downloaded_bytes.len() as u64;
                        let pct = if total_bytes > 0 {
                            (downloaded_len as f32 / total_bytes as f32) * 100.0
                        } else {
                            0.0
                        };
                        let _ = app.emit(
                            "tts_download_progress",
                            TtsDownloadProgressPayload {
                                voice_key: voice_def.key.to_string(),
                                voice_name: voice_def.name.to_string(),
                                downloaded_bytes: downloaded_len,
                                total_bytes,
                                pct,
                                status: "downloading".to_string(),
                                error_msg: None,
                            },
                        );
                    }
                }
            }
        }

        let tmp_path = model_dir.join(format!("{local_name}.tmp"));
        fs::write(&tmp_path, &downloaded_bytes)?;
        fs::rename(&tmp_path, &dest_path)?;
    }

    Ok(())
}

fn limit_peak(samples: &mut [f32]) {
    let loudest = samples
        .iter()
        .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if loudest > PEAK_LIMIT {
        let scale = PEAK_LIMIT / loudest;
        for s in samples {
            *s *= scale;
        }
    }
}

fn ensure_finished(text: &str) -> String {
    let body = text.trim_end_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
    if body.is_empty() {
        return text.to_string();
    }
    let last = body
        .split(|c: char| c.is_whitespace() || c == '\u{feff}')
        .last()
        .unwrap_or("");
    let marked = if last.chars().any(char::is_alphanumeric) {
        let stripped = last.trim_end_matches(['"', '\'', '”', '’', ')', ']', '»']);
        stripped
            .chars()
            .last()
            .is_some_and(|c| ".!?…,;:".contains(c))
    } else {
        last.chars().any(|c| ".!?…".contains(c)) || matches!(last, "," | ";" | ":")
    };
    if marked {
        text.to_string()
    } else {
        format!("{body}.")
    }
}

fn split_sentences_pl(text: &str) -> Vec<String> {
    let normalized = text
        .replace('\u{feff}', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if normalized.is_empty() {
        return Vec::new();
    }

    let not_an_end = Regex::new(
        r"(?iu)(?:^|[^\p{L}\p{N}_])(?:np|itd|itp|tzn|tj|dr|prof|mgr|inż|ul|al|św|ks|gen|płk|nr|godz|tel|ok|wg|zob|por|jw|ww|pt|tys|mln|mld|zł|gr|ur|zm|ang|łac|\p{Lu})\.$"
    )
    .expect("valid regex");

    let chars: Vec<(usize, char)> = normalized.char_indices().collect();
    let mut raw_pieces = Vec::new();
    let mut start_byte = 0usize;
    let mut i = 0usize;

    while i < chars.len() {
        let (_, ch) = chars[i];
        if ".!?…".contains(ch) {
            let mut end_idx = i;
            if i + 1 < chars.len() && "\"')]".contains(chars[i + 1].1) {
                end_idx = i + 1;
            }
            if end_idx + 1 < chars.len() && chars[end_idx + 1].1.is_whitespace() {
                let mut next_idx = end_idx + 1;
                while next_idx < chars.len() && chars[next_idx].1.is_whitespace() {
                    next_idx += 1;
                }
                if next_idx < chars.len() {
                    let mut check_idx = next_idx;
                    if "\"'([".contains(chars[check_idx].1) && check_idx + 1 < chars.len() {
                        check_idx += 1;
                    }
                    let c = chars[check_idx].1;
                    if c.is_uppercase() || c.is_ascii_digit() {
                        let piece_end = chars[end_idx].0 + chars[end_idx].1.len_utf8();
                        raw_pieces.push(normalized[start_byte..piece_end].to_string());
                        start_byte = chars[next_idx].0;
                        i = next_idx;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    if start_byte < normalized.len() {
        raw_pieces.push(normalized[start_byte..].to_string());
    }

    let mut parts = Vec::new();
    let mut current = String::new();
    for piece in raw_pieces {
        if current.is_empty() {
            current = piece;
        } else {
            current.push(' ');
            current.push_str(&piece);
        }
        if !not_an_end.is_match(&current) {
            parts.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }

    parts
        .into_iter()
        .filter(|p| p.chars().any(char::is_alphanumeric))
        .collect()
}

fn split_shorter(text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for i in 0..chars.len() {
        let (byte_idx, ch) = chars[i];
        if ",;:—".contains(ch) && i + 1 < chars.len() && chars[i + 1].1.is_whitespace() {
            let end = byte_idx + ch.len_utf8();
            let seg = text[start..end].trim();
            if !seg.is_empty() {
                pieces.push(seg.to_string());
            }
            let mut next = i + 1;
            while next < chars.len() && chars[next].1.is_whitespace() {
                next += 1;
            }
            if next < chars.len() {
                start = chars[next].0;
            } else {
                start = text.len();
            }
        }
    }
    if start < text.len() {
        let seg = text[start..].trim();
        if !seg.is_empty() {
            pieces.push(seg.to_string());
        }
    }
    if pieces.len() > 1 {
        return pieces;
    }

    let words: Vec<&str> = text.split(' ').collect();
    if words.len() < 2 {
        return Vec::new();
    }
    let half = words.len().div_ceil(2);
    vec![words[..half].join(" "), words[half..].join(" ")]
}
