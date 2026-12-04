//! TTS Engine wrapper using sherpa-onnx for Polish speech synthesis.

use crate::wilga_tts::{is_wilga_downloaded, WilgaTts};
use anyhow::{anyhow, Context, Result};
use bzip2::read::BzDecoder;
use reqwest::blocking::Client;
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsModelConfig,
    OfflineTtsSupertonicModelConfig, OfflineTtsVitsModelConfig,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;
use tar::Archive;
use tauri::{AppHandle, Emitter};

pub struct VoiceDefinition {
    pub key: &'static str,
    pub name: &'static str,
    pub url: &'static str,
    pub is_supertonic: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceInfo {
    pub key: String,
    pub name: String,
    pub is_downloaded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsDownloadProgressPayload {
    pub voice_key: String,
    pub voice_name: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub pct: f32,
    pub status: String,
    pub error_msg: Option<String>,
}

pub const VOICES: &[VoiceDefinition] = &[
    VoiceDefinition {
        key: "piper_jarvis",
        name: "Polski Jarvis (Piper VITS)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-pl_PL-jarvis_wg_glos-medium.tar.bz2",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "piper_zenski",
        name: "Polski żeński (Piper VITS)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-pl_PL-zenski_wg_glos-medium.tar.bz2",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "piper_meski",
        name: "Polski męski (Piper VITS)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-pl_PL-meski_wg_glos-medium.tar.bz2",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "piper_gosia",
        name: "Polski Gosia (Piper VITS)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-pl_PL-gosia-medium.tar.bz2",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "piper_justyna",
        name: "Polski Justyna (Piper VITS)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-pl_PL-justyna_wg_glos-medium.tar.bz2",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "piper_darkman",
        name: "Polski Darkman (Piper VITS)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-pl_PL-darkman-medium.tar.bz2",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "piper_bass",
        name: "Polski Bass (Piper VITS High)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-pl_PL-bass-high.tar.bz2",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "piper_mc_speech",
        name: "Polski MC Speech (Piper VITS)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-pl_PL-mc_speech-medium.tar.bz2",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "supertonic",
        name: "Supertonic 3 (Multilingual)",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2",
        is_supertonic: true,
    },
    VoiceDefinition {
        key: "wilga_dorota",
        name: "Polski Dorota (Wilga)",
        url: "https://huggingface.co/lion-ai/wilga/resolve/main/pl/model.onnx",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "wilga_marta",
        name: "Polski Marta (Wilga)",
        url: "https://huggingface.co/lion-ai/wilga/resolve/main/pl/model.onnx",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "wilga_zosia",
        name: "Polski Zosia (Wilga)",
        url: "https://huggingface.co/lion-ai/wilga/resolve/main/pl/model.onnx",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "wilga_nela",
        name: "Polski Nela (Wilga)",
        url: "https://huggingface.co/lion-ai/wilga/resolve/main/pl/model.onnx",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "wilga_tomasz",
        name: "Polski Tomasz (Wilga)",
        url: "https://huggingface.co/lion-ai/wilga/resolve/main/pl/model.onnx",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "wilga_kuba",
        name: "Polski Kuba (Wilga)",
        url: "https://huggingface.co/lion-ai/wilga/resolve/main/pl/model.onnx",
        is_supertonic: false,
    },
    VoiceDefinition {
        key: "wilga_jerzy",
        name: "Polski Jerzy (Wilga)",
        url: "https://huggingface.co/lion-ai/wilga/resolve/main/pl/model.onnx",
        is_supertonic: false,
    },
];

pub fn get_models_base_dir() -> PathBuf {
    if Path::new("src-tauri/models").exists() {
        PathBuf::from("src-tauri/models")
    } else if Path::new("models").exists() {
        PathBuf::from("models")
    } else {
        PathBuf::from("src-tauri/models")
    }
}

pub fn wilga_voice_name(voice_key: &str) -> Option<&str> {
    voice_key.strip_prefix("wilga_")
}

pub fn is_voice_key_downloaded(voice_key: &str) -> bool {
    let base_dir = get_models_base_dir();
    if wilga_voice_name(voice_key).is_some() {
        is_wilga_downloaded(&base_dir.join("wilga_pl"))
    } else {
        is_voice_downloaded(&base_dir.join(voice_key))
    }
}

pub fn get_voices_info() -> Vec<VoiceInfo> {
    VOICES
        .iter()
        .map(|v| VoiceInfo {
            key: v.key.to_string(),
            name: v.name.to_string(),
            is_downloaded: is_voice_key_downloaded(v.key),
        })
        .collect()
}

pub fn is_voice_downloaded(model_dir: &Path) -> bool {
    if !model_dir.exists() {
        return false;
    }
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    if search_dir_recursive(model_dir, &mut files, &mut dirs).is_ok() {
        for path in files {
            let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if file_name.ends_with(".onnx") || file_name == "tts.json" {
                return true;
            }
        }
    }
    false
}

pub struct GeneratedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub duration_ms: f32,
}

enum ActiveTts {
    Sherpa(OfflineTts),
    Wilga(WilgaTts),
}

pub struct TtsEngine {
    active_voice_key: Mutex<String>,
    tts_instance: Mutex<Option<ActiveTts>>,
}

impl TtsEngine {
    pub fn new(default_voice: &str) -> Result<Self> {
        let voice_key = if VOICES.iter().any(|v| v.key == default_voice) {
            default_voice.to_string()
        } else {
            "piper_jarvis".to_string()
        };

        let engine = Self {
            active_voice_key: Mutex::new(voice_key.clone()),
            tts_instance: Mutex::new(None),
        };

        // Try loading initial voice without app_handle
        let _ = engine.load_voice(&voice_key, None);
        Ok(engine)
    }

    pub fn load_voice(&self, voice_key: &str, app_handle: Option<&AppHandle>) -> Result<()> {
        let voice_def = VOICES
            .iter()
            .find(|v| v.key == voice_key)
            .ok_or_else(|| anyhow!("Unknown voice key: {}", voice_key))?;

        if let Some(wilga_name) = wilga_voice_name(voice_key) {
            {
                let mut lock = self.tts_instance.lock().unwrap();
                if let Some(ActiveTts::Wilga(ref mut wilga)) = *lock {
                    wilga.set_voice(wilga_name)?;
                    *self.active_voice_key.lock().unwrap() = voice_key.to_string();
                    if let Some(app) = app_handle {
                        let _ = app.emit(
                            "tts_download_progress",
                            TtsDownloadProgressPayload {
                                voice_key: voice_def.key.to_string(),
                                voice_name: voice_def.name.to_string(),
                                downloaded_bytes: 0,
                                total_bytes: 0,
                                pct: 100.0,
                                status: "ready".to_string(),
                                error_msg: None,
                            },
                        );
                    }
                    return Ok(());
                }
            }

            let wilga_dir = get_models_base_dir().join("wilga_pl");
            let wilga = WilgaTts::load(&wilga_dir, wilga_name, voice_def, app_handle)?;
            let mut lock = self.tts_instance.lock().unwrap();
            *lock = Some(ActiveTts::Wilga(wilga));
            *self.active_voice_key.lock().unwrap() = voice_key.to_string();

            if let Some(app) = app_handle {
                let _ = app.emit(
                    "tts_download_progress",
                    TtsDownloadProgressPayload {
                        voice_key: voice_def.key.to_string(),
                        voice_name: voice_def.name.to_string(),
                        downloaded_bytes: 0,
                        total_bytes: 0,
                        pct: 100.0,
                        status: "ready".to_string(),
                        error_msg: None,
                    },
                );
            }
            return Ok(());
        }

        let models_root = get_models_base_dir().join(voice_def.key);
        ensure_voice_model_downloaded(voice_def, &models_root, app_handle)?;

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

        let mut model_config = OfflineTtsModelConfig {
            num_threads: 4,
            debug: false,
            ..Default::default()
        };

        if voice_def.is_supertonic {
            model_config.supertonic = find_supertonic_files(&models_root)?;
        } else {
            model_config.vits = find_vits_piper_files(&models_root)?;
        }

        // Try CUDA first, then CPU fallback
        let mut gpu_config = model_config.clone();
        gpu_config.provider = Some("cuda".to_string());
        let tts = if let Some(t) = OfflineTts::create(&OfflineTtsConfig {
            model: gpu_config,
            ..Default::default()
        }) {
            t
        } else {
            model_config.provider = Some("cpu".to_string());
            OfflineTts::create(&OfflineTtsConfig {
                model: model_config,
                ..Default::default()
            })
            .ok_or_else(|| anyhow!("Failed to create OfflineTts engine on CPU"))?
        };

        let mut lock = self.tts_instance.lock().unwrap();
        *lock = Some(ActiveTts::Sherpa(tts));
        *self.active_voice_key.lock().unwrap() = voice_key.to_string();

        if let Some(app) = app_handle {
            let _ = app.emit(
                "tts_download_progress",
                TtsDownloadProgressPayload {
                    voice_key: voice_def.key.to_string(),
                    voice_name: voice_def.name.to_string(),
                    downloaded_bytes: 0,
                    total_bytes: 0,
                    pct: 100.0,
                    status: "ready".to_string(),
                    error_msg: None,
                },
            );
        }

        Ok(())
    }

    pub fn generate_speech(&self, text: &str, speed: f32) -> Result<GeneratedAudio> {
        let mut lock = self.tts_instance.lock().unwrap();
        let active = lock
            .as_mut()
            .ok_or_else(|| anyhow!("TTS engine is not initialized"))?;

        match active {
            ActiveTts::Wilga(wilga) => wilga.generate(text, speed),
            ActiveTts::Sherpa(tts) => {
                let current_voice = self.active_voice_key.lock().unwrap().clone();
                let is_supertonic = current_voice == "supertonic";
                let mut extra_map = HashMap::new();
                if is_supertonic {
                    extra_map.insert("lang".to_string(), serde_json::Value::String("pl".to_string()));
                    extra_map.insert("language".to_string(), serde_json::Value::String("pl".to_string()));
                }

                let gen_config = GenerationConfig {
                    speed,
                    silence_scale: 0.2,
                    extra: if is_supertonic { Some(extra_map) } else { None },
                    ..Default::default()
                };

                let start = Instant::now();
                let audio = tts
                    .generate_with_config(text, &gen_config, None::<fn(&[f32], f32) -> bool>)
                    .ok_or_else(|| anyhow!("TTS audio synthesis failed"))?;
                let duration_ms = start.elapsed().as_secs_f32() * 1000.0;

                Ok(GeneratedAudio {
                    samples: audio.samples().to_vec(),
                    sample_rate: audio.sample_rate() as u32,
                    duration_ms,
                })
            }
        }
    }
}

fn ensure_voice_model_downloaded(
    voice_def: &VoiceDefinition,
    model_dir: &Path,
    app_handle: Option<&AppHandle>,
) -> Result<()> {
    if is_voice_downloaded(model_dir) {
        return Ok(());
    }

    println!("Downloading voice model: {} ...", voice_def.name);
    let client = Client::builder()
        .user_agent("Sherpa-ONNX-Rust-Downloader")
        .build()?;

    let mut response = client.get(voice_def.url).send().context("HTTP download failed")?;
    if !response.status().is_success() {
        let err_msg = format!("HTTP error status: {}", response.status());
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

        if let Some(app) = app_handle {
            if last_emit.elapsed().as_millis() > 100 || downloaded_bytes.len() as u64 == total_bytes {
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

    if let Some(app) = app_handle {
        let _ = app.emit(
            "tts_download_progress",
            TtsDownloadProgressPayload {
                voice_key: voice_def.key.to_string(),
                voice_name: voice_def.name.to_string(),
                downloaded_bytes: downloaded_bytes.len() as u64,
                total_bytes,
                pct: 100.0,
                status: "extracting".to_string(),
                error_msg: None,
            },
        );
    }

    println!("Extracting tar.bz2 for {} ...", voice_def.name);
    fs::create_dir_all(model_dir)?;
    let tar_bz2 = Cursor::new(&downloaded_bytes);
    let decompressor = BzDecoder::new(tar_bz2);
    let mut archive = Archive::new(decompressor);
    archive.unpack(model_dir).context("Unpacking archive failed")?;

    Ok(())
}

fn find_supertonic_files(base_dir: &Path) -> Result<OfflineTtsSupertonicModelConfig> {
    let mut duration_predictor = None;
    let mut text_encoder = None;
    let mut vector_estimator = None;
    let mut vocoder = None;
    let mut tts_json = None;
    let mut unicode_indexer = None;
    let mut voice_style = None;

    let mut files = Vec::new();
    search_dir_recursive(base_dir, &mut files, &mut Vec::new())?;

    for path in files {
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        match file_name {
            name if name.contains("duration_predictor") => duration_predictor = Some(path.to_string_lossy().to_string()),
            name if name.contains("text_encoder") => text_encoder = Some(path.to_string_lossy().to_string()),
            name if name.contains("vector_estimator") => vector_estimator = Some(path.to_string_lossy().to_string()),
            name if name.contains("vocoder") => vocoder = Some(path.to_string_lossy().to_string()),
            "tts.json" => tts_json = Some(path.to_string_lossy().to_string()),
            name if name.contains("unicode_indexer") => unicode_indexer = Some(path.to_string_lossy().to_string()),
            "voice.bin" => voice_style = Some(path.to_string_lossy().to_string()),
            _ => {}
        }
    }

    Ok(OfflineTtsSupertonicModelConfig {
        duration_predictor,
        text_encoder,
        vector_estimator,
        vocoder,
        tts_json,
        unicode_indexer,
        voice_style,
    })
}

fn find_vits_piper_files(base_dir: &Path) -> Result<OfflineTtsVitsModelConfig> {
    let mut model_path = None;
    let mut tokens_path = None;
    let mut data_dir_path = None;

    let mut files = Vec::new();
    let mut dirs = Vec::new();
    search_dir_recursive(base_dir, &mut files, &mut dirs)?;

    for path in files {
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if file_name.ends_with(".onnx") && !file_name.contains("json") {
            model_path = Some(path.to_string_lossy().to_string());
        } else if file_name == "tokens.txt" {
            tokens_path = Some(path.to_string_lossy().to_string());
        }
    }

    for dir in dirs {
        let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if dir_name == "espeak-ng-data" {
            data_dir_path = Some(dir.to_string_lossy().to_string());
        }
    }

    Ok(OfflineTtsVitsModelConfig {
        model: model_path,
        tokens: tokens_path,
        data_dir: data_dir_path,
        noise_scale: 0.667,
        noise_scale_w: 0.8,
        length_scale: 1.0,
        dict_dir: None,
        lexicon: None,
    })
}

fn search_dir_recursive(dir: &Path, files: &mut Vec<PathBuf>, dirs: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if dir.is_dir() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path.clone());
                search_dir_recursive(&path, files, dirs)?;
            } else {
                files.push(path);
            }
        }
    }
    Ok(())
}
