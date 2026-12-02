import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

interface CaptureTargetInfo {
  id: string;
  title: string;
  is_window: boolean;
}

interface VoiceInfo {
  key: string;
  name: string;
  is_downloaded: boolean;
}

interface AudioDeviceInfo {
  name: string;
  is_default: boolean;
}

interface TtsDownloadProgressPayload {
  voice_key: string;
  voice_name: string;
  downloaded_bytes: number;
  total_bytes: number;
  pct: number;
  status: string;
  error_msg?: string;
}

interface OcrModelInfo {
  id: string;
  name: string;
  filename: string;
  is_downloaded: boolean;
  file_size_mb: number;
}

interface OcrDownloadProgressPayload {
  model_key: string;
  model_name: string;
  downloaded_bytes: number;
  total_bytes: number;
  pct: number;
  status: string;
  error_msg?: string;
}

interface WordInfo {
  raw: string;
  corrected: string;
  confidence: number;
  is_corrected: boolean;
}

interface SubtitleHistoryEntry {
  id: number;
  timestamp: string;
  raw_text: string;
  corrected_text: string;
  confidence: number;
  words: WordInfo[];
  capture_time_ms: number;
  filter_time_ms: number;
  ocr_time_ms: number;
  tts_time_ms: number;
}

interface DiscordStreamStatus {
  is_enabled: boolean;
  mute_local: boolean;
  connected_clients: number;
  port: number;
  url: string;
}

interface TelemetryData {
  scan_interval_ms: number;
  is_paused: boolean;
  audio_queue_len: number;
  audio_queue_text_len: number;
  current_voice: string;
  base_speed: number;
  effective_speed: number;
  volume: number;
  ocr_loaded: boolean;
  tts_loaded: boolean;
  capture_time_ms: number;
  filter_time_ms: number;
  ocr_time_ms: number;
  tts_time_ms: number;
  discord_stream_clients: number;
  discord_stream_enabled: boolean;
  discord_stream_mute_local: boolean;
  discord_stream_port: number;
}

document.addEventListener("DOMContentLoaded", async () => {
  // Elements
  const targetSelect = document.getElementById("target-select") as HTMLSelectElement;
  const btnRefreshTargets = document.getElementById("btn-refresh-targets") as HTMLButtonElement;
  const btnPause = document.getElementById("btn-pause") as HTMLButtonElement;
  const pauseText = document.getElementById("pause-text") as HTMLSpanElement;

  const audioDeviceSelect = document.getElementById("audio-device-select") as HTMLSelectElement;
  const btnRefreshAudioDevices = document.getElementById("btn-refresh-audio-devices") as HTMLButtonElement;

  const btnSkip = document.getElementById("btn-skip") as HTMLButtonElement;
  const btnSkipActive = document.getElementById("btn-skip-active") as HTMLButtonElement;

  const badgeOcr = document.getElementById("badge-ocr") as HTMLSpanElement;
  const badgeTts = document.getElementById("badge-tts") as HTMLSpanElement;

  const sliderInterval = document.getElementById("slider-interval") as HTMLInputElement;
  const valInterval = document.getElementById("val-interval") as HTMLSpanElement;

  const sliderFrameDiffThreshold = document.getElementById("slider-frame-diff-threshold") as HTMLInputElement;
  const valFrameDiffThreshold = document.getElementById("val-frame-diff-threshold") as HTMLSpanElement;

  const chkOcrFilters = document.querySelectorAll<HTMLInputElement>(".chk-ocr-filter");

  const sliderCropCutTop = document.getElementById("slider-crop-cut-top") as HTMLInputElement;
  const valCropCutTop = document.getElementById("val-crop-cut-top") as HTMLSpanElement;

  const sliderCropCutBottom = document.getElementById("slider-crop-cut-bottom") as HTMLInputElement;
  const valCropCutBottom = document.getElementById("val-crop-cut-bottom") as HTMLSpanElement;

  const sliderCropCutLeft = document.getElementById("slider-crop-cut-left") as HTMLInputElement;
  const valCropCutLeft = document.getElementById("val-crop-cut-left") as HTMLSpanElement;

  const sliderCropCutRight = document.getElementById("slider-crop-cut-right") as HTMLInputElement;
  const valCropCutRight = document.getElementById("val-crop-cut-right") as HTMLSpanElement;

  const boxOverlayTop = document.getElementById("box-overlay-top") as HTMLDivElement;
  const boxValTop = document.getElementById("box-val-top") as HTMLElement;
  const boxOverlayBottom = document.getElementById("box-overlay-bottom") as HTMLDivElement;
  const boxValBottom = document.getElementById("box-val-bottom") as HTMLElement;
  const boxOverlayLeft = document.getElementById("box-overlay-left") as HTMLDivElement;
  const boxValLeft = document.getElementById("box-val-left") as HTMLElement;
  const boxOverlayRight = document.getElementById("box-overlay-right") as HTMLDivElement;
  const boxValRight = document.getElementById("box-val-right") as HTMLElement;
  const boxActiveKadr = document.getElementById("box-active-kadr") as HTMLDivElement;
  const boxActiveDims = document.getElementById("box-active-dims") as HTMLSpanElement;
  const boxActiveTitle = document.getElementById("box-active-title") as HTMLElement;
  const boxActiveKadr2 = document.getElementById("box-active-kadr-2") as HTMLDivElement;
  const boxActiveDims2 = document.getElementById("box-active-dims-2") as HTMLSpanElement;
  const tabZone1 = document.getElementById("tab-zone-1") as HTMLButtonElement;
  const tabZone2 = document.getElementById("tab-zone-2") as HTMLButtonElement;
  const chkEnableZone2 = document.getElementById("chk-enable-zone-2") as HTMLInputElement;
  const cropPresetsContainer = document.getElementById("crop-presets-container") as HTMLDivElement;

  const selectVoice = document.getElementById("select-voice") as HTMLSelectElement;
  const ttsDownloadStatus = document.getElementById("tts-download-status") as HTMLDivElement;
  const ttsStatusText = document.getElementById("tts-status-text") as HTMLSpanElement;
  const ttsStatusPct = document.getElementById("tts-status-pct") as HTMLSpanElement;
  const ttsProgressBarFill = document.getElementById("tts-progress-bar-fill") as HTMLDivElement;

  const selectOcrDet = document.getElementById("select-ocr-det") as HTMLSelectElement;
  const selectOcrRec = document.getElementById("select-ocr-rec") as HTMLSelectElement;
  const ocrDownloadStatus = document.getElementById("ocr-download-status") as HTMLDivElement;
  const ocrStatusText = document.getElementById("ocr-status-text") as HTMLSpanElement;
  const ocrStatusPct = document.getElementById("ocr-status-pct") as HTMLSpanElement;
  const ocrProgressBarFill = document.getElementById("ocr-progress-bar-fill") as HTMLDivElement;
  const sliderSpeed = document.getElementById("slider-speed") as HTMLInputElement;
  const valSpeed = document.getElementById("val-speed") as HTMLSpanElement;

  const sliderVolume = document.getElementById("slider-volume") as HTMLInputElement;
  const valVolume = document.getElementById("val-volume") as HTMLSpanElement;

  const sliderAutocorrectThreshold = document.getElementById("slider-autocorrect-threshold") as HTMLInputElement;
  const valAutocorrectThreshold = document.getElementById("val-autocorrect-threshold") as HTMLSpanElement;

  const sliderWordRejectThreshold = document.getElementById("slider-word-reject-threshold") as HTMLInputElement;
  const valWordRejectThreshold = document.getElementById("val-word-reject-threshold") as HTMLSpanElement;

  const imgScanPreview = document.getElementById("img-scan-preview") as HTMLImageElement;
  const previewCropInfo = document.getElementById("preview-crop-info") as HTMLSpanElement;
  const activeTimestamp = document.getElementById("active-timestamp") as HTMLSpanElement;
  const activeConfidence = document.getElementById("active-confidence") as HTMLSpanElement;
  const textCorrected = document.getElementById("text-corrected") as HTMLDivElement;
  const textRaw = document.getElementById("text-raw") as HTMLSpanElement;

  const metricCapTime = document.getElementById("metric-cap-time") as HTMLSpanElement;
  const metricFilterTime = document.getElementById("metric-filter-time") as HTMLSpanElement;
  const metricOcrTime = document.getElementById("metric-ocr-time") as HTMLSpanElement;
  const metricTtsTime = document.getElementById("metric-tts-time") as HTMLSpanElement;
  const metricQueue = document.getElementById("metric-queue") as HTMLSpanElement;
  const metricSpeed = document.getElementById("metric-speed") as HTMLSpanElement;

  const historyTbody = document.getElementById("history-tbody") as HTMLTableSectionElement;
  const historyCount = document.getElementById("history-count") as HTMLSpanElement;

  const chkTogglePreview = document.getElementById("chk-toggle-preview") as HTMLInputElement;
  const previewDisabledPlaceholder = document.getElementById("preview-disabled-placeholder") as HTMLDivElement;
  const liveTag = document.getElementById("live-tag") as HTMLSpanElement;

  const btnOpenDiscordStream = document.getElementById("btn-open-discord-stream") as HTMLButtonElement;
  const discordStreamBadge = document.getElementById("discord-stream-badge") as HTMLSpanElement;
  const discordStreamPortInfo = document.getElementById("discord-stream-port-info") as HTMLSpanElement;
  const chkDiscordMuteLocal = document.getElementById("chk-discord-mute-local") as HTMLInputElement;
  const chkDiscordEnabled = document.getElementById("chk-discord-enabled") as HTMLInputElement;

  if (btnOpenDiscordStream) {
    btnOpenDiscordStream.addEventListener("click", async () => {
      try {
        await invoke("open_discord_stream_browser");
      } catch (e) {
        console.error("Failed to open Discord stream companion in browser:", e);
      }
    });
  }

  if (chkDiscordEnabled) {
    chkDiscordEnabled.addEventListener("change", async () => {
      try {
        await invoke("set_discord_stream_enabled", { enabled: chkDiscordEnabled.checked });
      } catch (e) {
        console.error("Failed to set discord stream enabled:", e);
      }
    });
  }

  if (chkDiscordMuteLocal) {
    chkDiscordMuteLocal.addEventListener("change", async () => {
      try {
        await invoke("set_discord_stream_mute_local", { mute: chkDiscordMuteLocal.checked });
      } catch (e) {
        console.error("Failed to set discord stream mute local:", e);
      }
    });
  }

  // Initial Discord Stream status
  try {
    invoke<DiscordStreamStatus>("get_discord_stream_status").then((status) => {
      if (chkDiscordEnabled) chkDiscordEnabled.checked = status.is_enabled;
      if (chkDiscordMuteLocal) chkDiscordMuteLocal.checked = status.mute_local;
      if (discordStreamPortInfo) discordStreamPortInfo.textContent = `Port: ${status.port}`;
    });
  } catch (e) {}

  let isWindowFocused = true;

  function updatePreviewState() {
    const isEnabled = isWindowFocused && (chkTogglePreview ? chkTogglePreview.checked : true);
    invoke("set_preview_enabled", { enabled: isEnabled });

    if (previewDisabledPlaceholder) {
      if (isEnabled) {
        previewDisabledPlaceholder.style.display = "none";
        if (imgScanPreview) imgScanPreview.style.opacity = "1";
        if (liveTag) liveTag.style.display = "inline-block";
      } else {
        previewDisabledPlaceholder.style.display = "flex";
        if (imgScanPreview) imgScanPreview.style.opacity = "0.15";
        if (liveTag) liveTag.style.display = "none";
      }
    }
  }

  if (chkTogglePreview) {
    chkTogglePreview.addEventListener("change", updatePreviewState);
  }

  if (sliderAutocorrectThreshold && valAutocorrectThreshold) {
    sliderAutocorrectThreshold.addEventListener("input", () => {
      const val = parseInt(sliderAutocorrectThreshold.value, 10);
      valAutocorrectThreshold.textContent = `${val} %`;
      invoke("set_autocorrect_threshold", { thresholdPct: val });
    });
  }

  if (sliderWordRejectThreshold && valWordRejectThreshold) {
    sliderWordRejectThreshold.addEventListener("input", () => {
      const val = parseInt(sliderWordRejectThreshold.value, 10);
      valWordRejectThreshold.textContent = `${val} %`;
      invoke("set_word_reject_threshold", { thresholdPct: val });
    });
  }

  window.addEventListener("focus", () => {
    isWindowFocused = true;
    updatePreviewState();
  });

  window.addEventListener("blur", () => {
    isWindowFocused = false;
    updatePreviewState();
  });

  let historyItemsCount = 0;

  // 1. Fetch available capture targets
  async function refreshTargets() {
    try {
      const targets = await invoke<CaptureTargetInfo[]>("get_targets");
      targetSelect.innerHTML = "";

      if (targets.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Brak dostępnych okien/ekranów";
        targetSelect.appendChild(opt);
        return;
      }

      targets.forEach((target) => {
        const opt = document.createElement("option");
        opt.value = target.id;
        opt.textContent = target.title;
        targetSelect.appendChild(opt);
      });

      if (targets.length > 0) {
        await invoke("set_target", { targetId: targets[0].id });
      }
    } catch (e) {
      console.error("Failed to load targets:", e);
    }
  }

  btnRefreshTargets.addEventListener("click", refreshTargets);
  await refreshTargets();

  targetSelect.addEventListener("change", async () => {
    await invoke("set_target", { targetId: targetSelect.value });
  });

  // 1b. Fetch available audio output devices
  async function refreshAudioDevices() {
    if (!audioDeviceSelect) return;
    try {
      const devices = await invoke<AudioDeviceInfo[]>("get_audio_output_devices");
      const savedDevice = localStorage.getItem("rust_reader_audio_device") || "";
      const currentVal = audioDeviceSelect.value || savedDevice;

      audioDeviceSelect.innerHTML = "";

      const defaultOpt = document.createElement("option");
      defaultOpt.value = "";
      defaultOpt.textContent = "🔊 Domyślne systemowe";
      audioDeviceSelect.appendChild(defaultOpt);

      devices.forEach((dev) => {
        const opt = document.createElement("option");
        opt.value = dev.name;
        opt.textContent = `${dev.name}${dev.is_default ? " (Domyślne)" : ""}`;
        audioDeviceSelect.appendChild(opt);
      });

      const hasMatch = Array.from(audioDeviceSelect.options).some((o) => o.value === currentVal);
      if (hasMatch) {
        audioDeviceSelect.value = currentVal;
      } else {
        audioDeviceSelect.value = "";
      }

      await invoke("set_audio_output_device", { deviceName: audioDeviceSelect.value || null });
    } catch (e) {
      console.error("Failed to load audio devices:", e);
    }
  }

  if (btnRefreshAudioDevices) {
    btnRefreshAudioDevices.addEventListener("click", refreshAudioDevices);
  }

  if (audioDeviceSelect) {
    audioDeviceSelect.addEventListener("change", async () => {
      const selected = audioDeviceSelect.value;
      localStorage.setItem("rust_reader_audio_device", selected);
      await invoke("set_audio_output_device", { deviceName: selected || null });
    });
  }

  await refreshAudioDevices();

  // 2. Crop Sliders & Dual-Zone Box Model Handling
  interface CropZone {
    cutTop: number;
    cutBottom: number;
    cutLeft: number;
    cutRight: number;
  }

  const zone1: CropZone = {
    cutTop: 80,
    cutBottom: 0,
    cutLeft: 0,
    cutRight: 0,
  };

  const zone2: CropZone = {
    cutTop: 0,
    cutBottom: 80,
    cutLeft: 0,
    cutRight: 0,
  };

  let activeZone = 1; // 1 = Obszar 1 (Dół), 2 = Obszar 2 (Góra)
  let zone2Enabled = false;

  // Restore saved zones from localStorage if present
  try {
    const sZ1 = localStorage.getItem("rust_reader_crop_zone1");
    if (sZ1) Object.assign(zone1, JSON.parse(sZ1));
    const sZ2 = localStorage.getItem("rust_reader_crop_zone2");
    if (sZ2) Object.assign(zone2, JSON.parse(sZ2));
    const sEn2 = localStorage.getItem("rust_reader_crop_zone2_enabled");
    if (sEn2 !== null) {
      zone2Enabled = sEn2 === "true";
      if (chkEnableZone2) chkEnableZone2.checked = zone2Enabled;
    }
  } catch (err) {
    console.error("Błąd odczytu zapisanych stref kadrowania:", err);
  }

  interface CropPresetDef {
    name: string;
    top: number;
    bottom: number;
    left: number;
    right: number;
  }

  const bottomPresets: CropPresetDef[] = [
    { name: "🎬 Napisy dół", top: 80, bottom: 0, left: 0, right: 0 },
    { name: "💬 Preset 1", top: 80, bottom: 10, left: 20, right: 20 },
    { name: "📺 Preset 2", top: 80, bottom: 0, left: 20, right: 20 },
    { name: "🎯 Dół wąski", top: 85, bottom: 0, left: 25, right: 25 },
    { name: "🎯 Środek", top: 25, bottom: 25, left: 20, right: 20 },
    { name: "🖼️ Całość", top: 0, bottom: 0, left: 0, right: 0 },
  ];

  const topPresets: CropPresetDef[] = [
    { name: "🔝 Napisy góra", top: 0, bottom: 80, left: 0, right: 0 },
    { name: "💬 Góra Preset 1", top: 10, bottom: 80, left: 20, right: 20 },
    { name: "📺 Góra Preset 2", top: 0, bottom: 80, left: 20, right: 20 },
    { name: "🎯 Góra wąska", top: 0, bottom: 85, left: 25, right: 25 },
    { name: "🎯 Środek", top: 25, bottom: 25, left: 20, right: 20 },
    { name: "🖼️ Całość", top: 0, bottom: 0, left: 0, right: 0 },
  ];

  function renderPresetsForZone(zone: number) {
    if (!cropPresetsContainer) return;
    cropPresetsContainer.innerHTML = "";
    const list = zone === 1 ? bottomPresets : topPresets;
    list.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.title = `${p.name} (Góra: ${p.top}%, Dół: ${p.bottom}%, Lewo: ${p.left}%, Prawo: ${p.right}%)`;
      btn.dataset.top = p.top.toString();
      btn.dataset.bottom = p.bottom.toString();
      btn.dataset.left = p.left.toString();
      btn.dataset.right = p.right.toString();

      const nameSpan = document.createElement("span");
      nameSpan.className = "preset-name";
      nameSpan.textContent = p.name;

      const coordsSpan = document.createElement("span");
      coordsSpan.className = "preset-coords";
      coordsSpan.textContent = `${p.top}/${p.bottom}/${p.left}/${p.right}`;

      btn.appendChild(nameSpan);
      btn.appendChild(coordsSpan);

      btn.addEventListener("click", () => {
        sliderCropCutTop.value = p.top.toString();
        sliderCropCutBottom.value = p.bottom.toString();
        sliderCropCutLeft.value = p.left.toString();
        sliderCropCutRight.value = p.right.toString();
        updateCropParams(true);
      });
      cropPresetsContainer.appendChild(btn);
    });
  }

  function switchZoneTab(targetZone: number) {
    activeZone = targetZone;
    if (activeZone === 1) {
      if (tabZone1) {
        tabZone1.classList.add("active");
        tabZone1.classList.remove("zone-2-active");
      }
      if (tabZone2) tabZone2.classList.remove("active", "zone-2-active");

      sliderCropCutTop.value = zone1.cutTop.toString();
      sliderCropCutBottom.value = zone1.cutBottom.toString();
      sliderCropCutLeft.value = zone1.cutLeft.toString();
      sliderCropCutRight.value = zone1.cutRight.toString();

      if (boxActiveKadr) boxActiveKadr.classList.add("is-editing");
      if (boxActiveKadr2) boxActiveKadr2.classList.remove("is-editing");
    } else {
      if (tabZone2) {
        tabZone2.classList.add("active", "zone-2-active");
      }
      if (tabZone1) tabZone1.classList.remove("active", "zone-2-active");

      sliderCropCutTop.value = zone2.cutTop.toString();
      sliderCropCutBottom.value = zone2.cutBottom.toString();
      sliderCropCutLeft.value = zone2.cutLeft.toString();
      sliderCropCutRight.value = zone2.cutRight.toString();

      if (boxActiveKadr2) boxActiveKadr2.classList.add("is-editing");
      if (boxActiveKadr) boxActiveKadr.classList.remove("is-editing");
    }
    renderPresetsForZone(activeZone);
    updateCropParams(false);
  }

  if (tabZone1) {
    tabZone1.addEventListener("click", () => switchZoneTab(1));
  }

  if (tabZone2) {
    tabZone2.addEventListener("click", () => switchZoneTab(2));
  }

  if (chkEnableZone2) {
    chkEnableZone2.addEventListener("change", () => {
      zone2Enabled = chkEnableZone2.checked;
      localStorage.setItem("rust_reader_crop_zone2_enabled", zone2Enabled ? "true" : "false");
      if (zone2Enabled && activeZone !== 2) {
        switchZoneTab(2);
      } else {
        updateCropParams(false);
      }
    });
  }

  function updateCropParams(saveFromSliders: boolean = true) {
    const curZone = activeZone === 1 ? zone1 : zone2;

    if (saveFromSliders) {
      let cutTop = parseInt(sliderCropCutTop.value, 10) || 0;
      let cutBottom = parseInt(sliderCropCutBottom.value, 10) || 0;
      let cutLeft = parseInt(sliderCropCutLeft.value, 10) || 0;
      let cutRight = parseInt(sliderCropCutRight.value, 10) || 0;

      // Enforce max 95% total vertical / horizontal cuts so at least 5% active area remains
      if (cutTop + cutBottom > 95) {
        cutBottom = Math.max(0, 95 - cutTop);
        if (cutBottom === 0) cutTop = 95;
        sliderCropCutBottom.value = cutBottom.toString();
        sliderCropCutTop.value = cutTop.toString();
      }

      if (cutLeft + cutRight > 95) {
        cutRight = Math.max(0, 95 - cutLeft);
        if (cutRight === 0) cutLeft = 95;
        sliderCropCutRight.value = cutRight.toString();
        sliderCropCutLeft.value = cutLeft.toString();
      }

      curZone.cutTop = cutTop;
      curZone.cutBottom = cutBottom;
      curZone.cutLeft = cutLeft;
      curZone.cutRight = cutRight;

      if (activeZone === 1) {
        localStorage.setItem("rust_reader_crop_zone1", JSON.stringify(zone1));
      } else {
        localStorage.setItem("rust_reader_crop_zone2", JSON.stringify(zone2));
      }
    }

    // Update slider badges according to currently edited zone
    if (valCropCutTop) valCropCutTop.textContent = `${curZone.cutTop} %`;
    if (valCropCutBottom) valCropCutBottom.textContent = `${curZone.cutBottom} %`;
    if (valCropCutLeft) valCropCutLeft.textContent = `${curZone.cutLeft} %`;
    if (valCropCutRight) valCropCutRight.textContent = `${curZone.cutRight} %`;

    // Red shading overlays represent the margins of the currently active tab
    if (boxOverlayTop) boxOverlayTop.style.height = `${curZone.cutTop}%`;
    if (boxValTop) boxValTop.textContent = `${curZone.cutTop}%`;

    if (boxOverlayBottom) boxOverlayBottom.style.height = `${curZone.cutBottom}%`;
    if (boxValBottom) boxValBottom.textContent = `${curZone.cutBottom}%`;

    if (boxOverlayLeft) boxOverlayLeft.style.width = `${curZone.cutLeft}%`;
    if (boxValLeft) boxValLeft.textContent = `${curZone.cutLeft}%`;

    if (boxOverlayRight) boxOverlayRight.style.width = `${curZone.cutRight}%`;
    if (boxValRight) boxValRight.textContent = `${curZone.cutRight}%`;

    // Update Zone 1 visual box
    const z1WidthPct = Math.max(5, 100 - zone1.cutLeft - zone1.cutRight);
    const z1HeightPct = Math.max(5, 100 - zone1.cutTop - zone1.cutBottom);
    if (boxActiveKadr) {
      boxActiveKadr.style.top = `${zone1.cutTop}%`;
      boxActiveKadr.style.bottom = `${zone1.cutBottom}%`;
      boxActiveKadr.style.left = `${zone1.cutLeft}%`;
      boxActiveKadr.style.right = `${zone1.cutRight}%`;
    }
    if (boxActiveDims) {
      boxActiveDims.textContent = `${z1WidthPct}% × ${z1HeightPct}%`;
    }

    // Update Zone 2 visual box & toggle state
    const z2WidthPct = Math.max(5, 100 - zone2.cutLeft - zone2.cutRight);
    const z2HeightPct = Math.max(5, 100 - zone2.cutTop - zone2.cutBottom);
    if (boxActiveKadr2) {
      if (zone2Enabled) {
        boxActiveKadr2.style.display = "flex";
        boxActiveKadr2.style.top = `${zone2.cutTop}%`;
        boxActiveKadr2.style.bottom = `${zone2.cutBottom}%`;
        boxActiveKadr2.style.left = `${zone2.cutLeft}%`;
        boxActiveKadr2.style.right = `${zone2.cutRight}%`;
      } else {
        boxActiveKadr2.style.display = "none";
      }
    }
    if (boxActiveDims2) {
      boxActiveDims2.textContent = `${z2WidthPct}% × ${z2HeightPct}%`;
    }

    // Update Live Preview badge info
    if (previewCropInfo) {
      if (zone2Enabled) {
        previewCropInfo.textContent = `Obszary: 1 [${z1WidthPct}×${z1HeightPct}%] + 2 [${z2WidthPct}×${z2HeightPct}%]`;
      } else {
        previewCropInfo.textContent = `Obszar: ${z1WidthPct}% × ${z1HeightPct}% (G:${zone1.cutTop}% D:${zone1.cutBottom}%)`;
      }
    }

    // Convert cut margins to Rust crop params (top_pct, height_pct, left_pct, width_pct)
    const topPct = zone1.cutTop / 100.0;
    const heightPct = z1HeightPct / 100.0;
    const leftPct = zone1.cutLeft / 100.0;
    const widthPct = z1WidthPct / 100.0;

    const secTopPct = zone2.cutTop / 100.0;
    const secHeightPct = z2HeightPct / 100.0;
    const secLeftPct = zone2.cutLeft / 100.0;
    const secWidthPct = z2WidthPct / 100.0;

    invoke("set_crop", {
      topPct,
      heightPct,
      leftPct,
      widthPct,
      secondaryEnabled: zone2Enabled,
      secTopPct,
      secHeightPct,
      secLeftPct,
      secWidthPct,
    });
  }

  if (sliderCropCutTop) sliderCropCutTop.addEventListener("input", () => updateCropParams(true));
  if (sliderCropCutBottom) sliderCropCutBottom.addEventListener("input", () => updateCropParams(true));
  if (sliderCropCutLeft) sliderCropCutLeft.addEventListener("input", () => updateCropParams(true));
  if (sliderCropCutRight) sliderCropCutRight.addEventListener("input", () => updateCropParams(true));

  // Initial update of crop Box Model visual state and presets
  switchZoneTab(1);

  // 3. Scan Interval & Frame Diff Threshold & OCR Multi-Filter Checkboxes
  sliderInterval.addEventListener("input", () => {
    const val = parseInt(sliderInterval.value, 10);
    valInterval.textContent = `${val} ms`;
    invoke("set_scan_interval", { intervalMs: val });
  });

  if (sliderFrameDiffThreshold) {
    sliderFrameDiffThreshold.addEventListener("input", () => {
      const val = parseInt(sliderFrameDiffThreshold.value, 10);
      let label = `${val} bit`;
      if (val === 0) label = "0 (Skanuj każdą)";
      else if (val === 1) label = "1 (Czarny ekran)";
      else if (val === 2) label = "2 (Domyślnie)";
      else if (val >= 5) label = `${val} (Niska czułość)`;

      if (valFrameDiffThreshold) valFrameDiffThreshold.textContent = label;
      invoke("set_frame_diff_threshold", { threshold: val });
    });
  }

  function updateActiveFilters() {
    const activeFilters: string[] = [];
    chkOcrFilters.forEach((chk) => {
      if (chk.checked) {
        activeFilters.push(chk.value);
      }
    });
    invoke("set_ocr_filters", { filters: activeFilters });
  }

  chkOcrFilters.forEach((chk) => {
    chk.addEventListener("change", updateActiveFilters);
  });

  // 4. TTS Controls & Voice Downloading Status
  async function refreshVoicesList() {
    try {
      const voices = await invoke<VoiceInfo[]>("get_tts_voices");
      const currentSelected = selectVoice ? selectVoice.value : "piper_jarvis";
      if (selectVoice) {
        selectVoice.innerHTML = "";
        voices.forEach((v) => {
          const opt = document.createElement("option");
          opt.value = v.key;
          opt.textContent = v.is_downloaded
            ? `✅ ${v.name}`
            : `☁️ ${v.name} (Do pobrania)`;
          if (v.key === currentSelected) {
            opt.selected = true;
          }
          selectVoice.appendChild(opt);
        });
      }
    } catch (e) {
      console.error("Failed to load TTS voices info:", e);
    }
  }

  await refreshVoicesList();

  selectVoice.addEventListener("change", () => {
    invoke("set_tts_voice", { voiceKey: selectVoice.value });
  });

  await listen<TtsDownloadProgressPayload>("tts_download_progress", (event) => {
    const payload = event.payload;
    if (!ttsDownloadStatus) return;

    if (payload.status === "downloading") {
      ttsDownloadStatus.style.display = "flex";
      const downloadedMB = (payload.downloaded_bytes / (1024 * 1024)).toFixed(1);
      const totalMB = payload.total_bytes > 0 ? (payload.total_bytes / (1024 * 1024)).toFixed(1) : "?";
      if (ttsStatusText) ttsStatusText.textContent = `☁️ Pobieranie: ${downloadedMB} / ${totalMB} MB`;
      if (ttsStatusPct) ttsStatusPct.textContent = `${Math.round(payload.pct)} %`;
      if (ttsProgressBarFill) ttsProgressBarFill.style.width = `${payload.pct}%`;
    } else if (payload.status === "extracting") {
      ttsDownloadStatus.style.display = "flex";
      if (ttsStatusText) ttsStatusText.textContent = "📦 Rozpakowywanie archiwum modelu...";
      if (ttsStatusPct) ttsStatusPct.textContent = "99 %";
      if (ttsProgressBarFill) ttsProgressBarFill.style.width = "99%";
    } else if (payload.status === "loading_into_memory") {
      ttsDownloadStatus.style.display = "flex";
      if (ttsStatusText) ttsStatusText.textContent = "⚡ Inicjalizacja w pamięci GPU/CPU...";
      if (ttsStatusPct) ttsStatusPct.textContent = "100 %";
      if (ttsProgressBarFill) ttsProgressBarFill.style.width = "100%";
    } else if (payload.status === "ready") {
      ttsDownloadStatus.style.display = "flex";
      if (ttsStatusText) ttsStatusText.textContent = "✅ Głos gotowy do użycia!";
      if (ttsStatusPct) ttsStatusPct.textContent = "100 %";
      if (ttsProgressBarFill) ttsProgressBarFill.style.width = "100%";
      setTimeout(() => {
        if (ttsDownloadStatus) ttsDownloadStatus.style.display = "none";
      }, 2500);
      refreshVoicesList();
    } else if (payload.status === "error") {
      ttsDownloadStatus.style.display = "flex";
      if (ttsStatusText) ttsStatusText.textContent = `❌ Błąd: ${payload.error_msg || "Nieudane pobieranie"}`;
      if (ttsStatusPct) ttsStatusPct.textContent = "ERR";
    }
  });

  // 4b. OCR Model Controls & Download Status
  async function refreshOcrModelsList() {
    try {
      const detModels = await invoke<OcrModelInfo[]>("get_ocr_detection_models");
      const recModels = await invoke<OcrModelInfo[]>("get_ocr_recognition_models");

      if (selectOcrDet) {
        const curDet = selectOcrDet.value || "pp-ocrv6_tiny_det";
        selectOcrDet.innerHTML = "";
        detModels.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.is_downloaded
            ? `✅ ${m.name}`
            : `☁️ ${m.name} (${m.file_size_mb} MB)`;
          if (m.id === curDet) opt.selected = true;
          selectOcrDet.appendChild(opt);
        });
      }

      if (selectOcrRec) {
        const curRec = selectOcrRec.value || "small";
        selectOcrRec.innerHTML = "";
        recModels.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.is_downloaded
            ? `✅ ${m.name}`
            : `☁️ ${m.name} (${m.file_size_mb} MB)`;
          if (m.id === curRec) opt.selected = true;
          selectOcrRec.appendChild(opt);
        });
      }
    } catch (e) {
      console.error("Failed to load OCR models info:", e);
    }
  }

  await refreshOcrModelsList();

  function triggerOcrModelChange() {
    if (!selectOcrDet || !selectOcrRec) return;
    invoke("set_ocr_models", {
      detId: selectOcrDet.value,
      recId: selectOcrRec.value,
    });
  }

  if (selectOcrDet) selectOcrDet.addEventListener("change", triggerOcrModelChange);
  if (selectOcrRec) selectOcrRec.addEventListener("change", triggerOcrModelChange);

  await listen<OcrDownloadProgressPayload>("ocr_download_progress", (event) => {
    const payload = event.payload;
    if (!ocrDownloadStatus) return;

    if (payload.status === "downloading") {
      ocrDownloadStatus.style.display = "flex";
      const downloadedMB = (payload.downloaded_bytes / (1024 * 1024)).toFixed(1);
      const totalMB = payload.total_bytes > 0 ? (payload.total_bytes / (1024 * 1024)).toFixed(1) : "?";
      if (ocrStatusText) ocrStatusText.textContent = `☁️ Pobieranie: ${downloadedMB} / ${totalMB} MB (${payload.model_name})`;
      if (ocrStatusPct) ocrStatusPct.textContent = `${Math.round(payload.pct)} %`;
      if (ocrProgressBarFill) ocrProgressBarFill.style.width = `${payload.pct}%`;
    } else if (payload.status === "loading_into_memory") {
      ocrDownloadStatus.style.display = "flex";
      if (ocrStatusText) ocrStatusText.textContent = "⚡ Inicjalizacja modelu OCR w GPU/CPU...";
      if (ocrStatusPct) ocrStatusPct.textContent = "100 %";
      if (ocrProgressBarFill) ocrProgressBarFill.style.width = "100%";
    } else if (payload.status === "ready") {
      ocrDownloadStatus.style.display = "flex";
      if (ocrStatusText) ocrStatusText.textContent = "✅ Model OCR gotowy do użycia!";
      if (ocrStatusPct) ocrStatusPct.textContent = "100 %";
      if (ocrProgressBarFill) ocrProgressBarFill.style.width = "100%";
      setTimeout(() => {
        if (ocrDownloadStatus) ocrDownloadStatus.style.display = "none";
      }, 2500);
      refreshOcrModelsList();
    } else if (payload.status === "error") {
      ocrDownloadStatus.style.display = "flex";
      if (ocrStatusText) ocrStatusText.textContent = `❌ Błąd OCR: ${payload.error_msg || "Nieudane pobieranie"}`;
      if (ocrStatusPct) ocrStatusPct.textContent = "ERR";
    }
  });

  sliderSpeed.addEventListener("input", () => {
    const speed = parseFloat(sliderSpeed.value);
    valSpeed.textContent = `${speed.toFixed(1)} x`;
    invoke("set_tts_speed", { speed });
  });

  // Load saved volume if present
  const savedVol = localStorage.getItem("rust_reader_tts_volume");
  if (savedVol && sliderVolume && valVolume) {
    const volPct = parseInt(savedVol, 10);
    if (!isNaN(volPct) && volPct >= 0 && volPct <= 250) {
      sliderVolume.value = volPct.toString();
      if (volPct > 100) {
        valVolume.textContent = `${volPct}% (🔊 Wzmocnienie ${(volPct / 100).toFixed(1)}x)`;
      } else {
        valVolume.textContent = `${volPct} %`;
      }
      invoke("set_tts_volume", { volume: volPct / 100.0 });
    }
  }

  sliderVolume.addEventListener("input", () => {
    const volPct = parseInt(sliderVolume.value, 10);
    localStorage.setItem("rust_reader_tts_volume", volPct.toString());
    if (volPct > 100) {
      valVolume.textContent = `${volPct}% (🔊 Wzmocnienie ${(volPct / 100).toFixed(1)}x)`;
    } else {
      valVolume.textContent = `${volPct} %`;
    }
    invoke("set_tts_volume", { volume: volPct / 100.0 });
  });

  // 5. Pause / Start Button
  btnPause.addEventListener("click", async () => {
    const isNowPaused = await invoke<boolean>("toggle_pause");
    if (isNowPaused) {
      btnPause.classList.add("paused");
      pauseText.textContent = "▶️ START SKANOWANIA";
    } else {
      btnPause.classList.remove("paused");
      pauseText.textContent = "⏸️ PAUZA SKANOWANIA";
    }
  });

  // 5b. Skip TTS Button
  async function handleSkip() {
    try {
      await invoke("skip_tts");
      if (textCorrected) {
        textCorrected.style.opacity = "0.4";
        setTimeout(() => {
          if (textCorrected) textCorrected.style.opacity = "1";
        }, 250);
      }
    } catch (e) {
      console.error("Failed to skip TTS:", e);
    }
  }

  if (btnSkip) btnSkip.addEventListener("click", handleSkip);
  if (btnSkipActive) btnSkipActive.addEventListener("click", handleSkip);

  // 6. Tauri Event Listeners
  await listen<{ preview_base64: string }>("scan_preview", (event) => {
    if (event.payload && event.payload.preview_base64) {
      imgScanPreview.src = event.payload.preview_base64;
    }
  });

  await listen<TelemetryData>("telemetry_update", (event) => {
    const data = event.payload;

    if (metricCapTime) metricCapTime.textContent = `${data.capture_time_ms.toFixed(1)} ms`;
    if (metricFilterTime) metricFilterTime.textContent = `${data.filter_time_ms.toFixed(1)} ms`;
    if (metricOcrTime) metricOcrTime.textContent = `${data.ocr_time_ms.toFixed(1)} ms`;
    if (metricTtsTime) metricTtsTime.textContent = `${data.tts_time_ms.toFixed(1)} ms`;

    if (metricQueue) {
      if (data.audio_queue_text_len > 0) {
        metricQueue.textContent = `${data.audio_queue_len} (${data.audio_queue_text_len} zn.)`;
      } else {
        metricQueue.textContent = `${data.audio_queue_len}`;
      }
    }

    if (metricSpeed) {
      if (data.effective_speed > data.base_speed + 0.05) {
        metricSpeed.textContent = `⚡ ${data.effective_speed.toFixed(1)}x`;
        metricSpeed.style.color = "#f43f5e";
      } else {
        metricSpeed.textContent = `${data.effective_speed.toFixed(1)}x`;
        metricSpeed.style.color = "#06b6d4";
      }
    }

    if (data.ocr_loaded) {
      badgeOcr.textContent = "OCR: GOTOWY";
      badgeOcr.classList.remove("loading");
      badgeOcr.classList.add("ready");
    } else {
      badgeOcr.textContent = "OCR: Ładowanie...";
      badgeOcr.classList.remove("ready");
      badgeOcr.classList.add("loading");
    }

    if (data.tts_loaded) {
      badgeTts.textContent = "TTS: GOTOWY";
      badgeTts.classList.remove("loading");
      badgeTts.classList.add("ready");
    } else {
      badgeTts.textContent = "TTS: Ładowanie...";
      badgeTts.classList.remove("ready");
      badgeTts.classList.add("loading");
    }

    if (discordStreamBadge) {
      if (data.discord_stream_clients > 0) {
        discordStreamBadge.className = "val-badge badge-connected";
        discordStreamBadge.textContent = `🟢 Aktywne (${data.discord_stream_clients})`;
      } else {
        discordStreamBadge.className = "val-badge";
        discordStreamBadge.textContent = "⚪ Brak karty";
      }
    }
  });

  await listen<SubtitleHistoryEntry>("ocr_result", (event) => {
    const entry = event.payload;

    const confPct = Math.round(entry.confidence * 1000) / 10;

    activeTimestamp.textContent = entry.timestamp;
    textRaw.textContent = entry.raw_text;

    // Render word chips with confidence sub-label in active subtitle box
    if (entry.words && entry.words.length > 0) {
      textCorrected.innerHTML = `
        <div class="active-word-chips">
          ${entry.words
            .map((w) => {
              const wConfPct = Math.round(w.confidence * 100);
              const statusClass = w.is_corrected
                ? "corrected"
                : w.confidence >= 0.95
                ? "high-conf"
                : "low-conf";
              return `
                <span class="word-chip ${statusClass}">
                  <span class="word-text">${escapeHtml(w.corrected)}</span>
                  <sub class="word-sub-conf">${wConfPct}%</sub>
                </span>
              `;
            })
            .join("")}
        </div>
      `;
    } else {
      textCorrected.textContent = entry.corrected_text;
    }

    if (activeConfidence) {
      activeConfidence.textContent = `Pewność: ${confPct}%`;
      if (confPct >= 95) {
        activeConfidence.style.background = "rgba(16, 185, 129, 0.15)";
        activeConfidence.style.color = "#6ee7b7";
        activeConfidence.style.borderColor = "rgba(16, 185, 129, 0.3)";
      } else {
        activeConfidence.style.background = "rgba(245, 158, 11, 0.15)";
        activeConfidence.style.color = "#fcd34d";
        activeConfidence.style.borderColor = "rgba(245, 158, 11, 0.3)";
      }
    }

    if (metricCapTime) metricCapTime.textContent = `${entry.capture_time_ms.toFixed(1)} ms`;
    if (metricFilterTime) metricFilterTime.textContent = `${entry.filter_time_ms.toFixed(1)} ms`;
    if (metricOcrTime) metricOcrTime.textContent = `${entry.ocr_time_ms.toFixed(1)} ms`;
    if (metricTtsTime) metricTtsTime.textContent = `${entry.tts_time_ms.toFixed(1)} ms`;

    const emptyRow = historyTbody.querySelector(".empty-row");
    if (emptyRow) {
      emptyRow.remove();
    }

    // Format subtitle text for history row (showing strikethrough for low-confidence corrected words)
    let formattedSubtitleHtml = "";
    if (entry.words && entry.words.length > 0) {
      formattedSubtitleHtml = entry.words
        .map((w) => {
          const wConfPct = Math.round(w.confidence * 100);
          if (w.is_corrected) {
            return `<del class="strikethrough-raw">${escapeHtml(w.raw)}</del><ins class="corrected-val">${escapeHtml(w.corrected)}</ins> <small class="word-conf-tag">(${wConfPct}%)</small>`;
          } else {
            return escapeHtml(w.corrected);
          }
        })
        .join(" ");
    } else {
      formattedSubtitleHtml = escapeHtml(entry.corrected_text);
    }

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="time-cell">${entry.timestamp}</td>
      <td class="corr-text">${formattedSubtitleHtml}</td>
      <td class="stats-tag">${Math.round(entry.capture_time_ms)}m/${Math.round(entry.ocr_time_ms)}m</td>
    `;

    historyTbody.insertBefore(tr, historyTbody.firstChild);
    historyItemsCount += 1;
    historyCount.textContent = `${historyItemsCount} wpisów`;

    // Cap DOM nodes at 100 elements to prevent UI lag and memory bloat over long sessions
    if (historyTbody.children.length > 100) {
      historyTbody.lastElementChild?.remove();
    }
  });
});

function escapeHtml(text: string): string {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}
