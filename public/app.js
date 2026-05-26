const STABLE_MODEL = "studioludens/birefnet-lite-512";
const INSPYRENET_MODEL = "OS-Software/InSPyReNet-SwinB-Plus-Ultra-ONNX";
const KN4666_MODEL = "kn4666/bria-rmbg-2.0-web";
const MODEL_PRESET = STABLE_MODEL;
const TASK_PRIMARY = "image-segmentation";
const TASK_FALLBACK = "background-removal";
const TRANSFORMERS_CDN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0";
const GATED_BROWSER_MODELS = new Set(["briaai/rmbg-2.0", "webnn/rmbg-2.0"]);
const MODEL_PROFILES = {
  [STABLE_MODEL]: { device: "auto", dtype: "auto" },
  [INSPYRENET_MODEL]: { device: "auto", dtype: "auto" },
  [KN4666_MODEL]: { device: "wasm", dtype: "q8" }
};

let transformers = null;

const $ = (id) => document.getElementById(id);

const els = {
  fileInput: $("fileInput"),
  dropZone: $("dropZone"),
  maxSide: $("maxSide"),
  modelPreset: $("modelPreset"),
  customModel: $("customModel"),
  deviceSelect: $("deviceSelect"),
  dtypeSelect: $("dtypeSelect"),
  loadModelButton: $("loadModelButton"),
  removeButton: $("removeButton"),
  clearButton: $("clearButton"),
  downloadButton: $("downloadButton"),
  copyButton: $("copyButton"),
  maskButton: $("maskButton"),
  originalCanvas: $("originalCanvas"),
  resultCanvas: $("resultCanvas"),
  resultFrame: $("resultFrame"),
  originalEmpty: $("originalEmpty"),
  resultEmpty: $("resultEmpty"),
  fileName: $("fileName"),
  imageMeta: $("imageMeta"),
  statusText: $("statusText"),
  statusPercent: $("statusPercent"),
  progressBar: $("progressBar"),
  swatches: $("swatches"),
  cleanupSlider: $("cleanupSlider"),
  alphaSlider: $("alphaSlider"),
  cleanupValue: $("cleanupValue"),
  alphaValue: $("alphaValue"),
  metricModel: $("metricModel"),
  metricRuntime: $("metricRuntime"),
  metricTime: $("metricTime")
};

const state = {
  model: null,
  modelKey: "",
  modelTask: TASK_PRIMARY,
  fileName: "",
  sourceCanvas: document.createElement("canvas"),
  sourceImageData: null,
  baseResultImageData: null,
  finalImageData: null,
  busy: false
};

const originalCtx = els.originalCanvas.getContext("2d", { willReadFrequently: true });
const resultCtx = els.resultCanvas.getContext("2d", { willReadFrequently: true });

function getModelId() {
  if (els.modelPreset.value === "custom") {
    return els.customModel.value.trim() || MODEL_PRESET;
  }
  return els.modelPreset.value;
}

function isLocalModelPath(modelId) {
  return modelId.startsWith("/") || modelId.startsWith("./") || modelId.startsWith("../");
}

function isGatedBrowserModel(modelId) {
  return GATED_BROWSER_MODELS.has(modelId.trim().toLowerCase());
}

function isKn4666Model(modelId) {
  return modelId.trim().toLowerCase() === KN4666_MODEL;
}

function getDeviceValue() {
  if (els.deviceSelect.value === "webgpu") return "webgpu";
  if (els.deviceSelect.value === "auto" && "gpu" in navigator) return "webgpu";
  return "wasm";
}

function getRuntimeLabel() {
  const device = getDeviceValue();
  const dtype = els.dtypeSelect.value === "auto" ? "auto dtype" : els.dtypeSelect.value;
  return `${device.toUpperCase()} / ${dtype}`;
}

function setStatus(text, percent = null) {
  els.statusText.textContent = text;
  els.statusPercent.textContent = percent === null ? "" : `${Math.round(percent)}%`;
  els.progressBar.style.width = percent === null ? "0%" : `${Math.max(0, Math.min(100, percent))}%`;
}

function setBusy(isBusy) {
  state.busy = isBusy;
  els.loadModelButton.disabled = isBusy;
  els.removeButton.disabled = isBusy || !state.sourceImageData;
  els.fileInput.disabled = isBusy;
}

function setResultActions(enabled) {
  els.downloadButton.disabled = !enabled;
  els.copyButton.disabled = !enabled;
  els.maskButton.disabled = !enabled;
}

function updateModelControls() {
  const custom = els.modelPreset.value === "custom";
  els.customModel.classList.toggle("is-visible", custom);
}

function applyModelProfile() {
  const profile = MODEL_PROFILES[els.modelPreset.value];
  if (!profile) return;
  els.deviceSelect.value = profile.device;
  els.dtypeSelect.value = profile.dtype;
}

function updateMetrics(time = "-") {
  els.metricModel.textContent = getModelId();
  els.metricRuntime.textContent = getRuntimeLabel();
  els.metricTime.textContent = time;
}

async function ensureTransformers(modelId = "") {
  if (!transformers) {
    setStatus("Đang tải Transformers.js", 4);
    transformers = await import(TRANSFORMERS_CDN);
  }

  const { env } = transformers;

  env.allowLocalModels = isLocalModelPath(modelId);
  env.allowRemoteModels = true;
  env.useBrowserCache = true;
  env.backends.onnx.wasm.numThreads = crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 4)
    : 1;

  return transformers;
}

function resetResult() {
  state.baseResultImageData = null;
  state.finalImageData = null;
  els.resultCanvas.width = 0;
  els.resultCanvas.height = 0;
  els.resultEmpty.classList.remove("is-hidden");
  setResultActions(false);
  updateMetrics("-");
}

function clearAll() {
  state.fileName = "";
  state.sourceImageData = null;
  state.sourceCanvas.width = 0;
  state.sourceCanvas.height = 0;
  els.originalCanvas.width = 0;
  els.originalCanvas.height = 0;
  els.fileInput.value = "";
  els.fileName.textContent = "Không có file";
  els.imageMeta.textContent = "-";
  els.originalEmpty.classList.remove("is-hidden");
  resetResult();
  els.clearButton.disabled = true;
  els.removeButton.disabled = true;
  setStatus("Chưa có ảnh");
}

async function loadImageToCanvas(file) {
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.decoding = "async";

  try {
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = reject;
      image.src = url;
    });

    const maxSide = Number(els.maxSide.value);
    const naturalWidth = image.naturalWidth;
    const naturalHeight = image.naturalHeight;
    const scale = Math.min(1, maxSide / Math.max(naturalWidth, naturalHeight));
    const width = Math.max(1, Math.round(naturalWidth * scale));
    const height = Math.max(1, Math.round(naturalHeight * scale));

    state.sourceCanvas.width = width;
    state.sourceCanvas.height = height;
    const sourceCtx = state.sourceCanvas.getContext("2d", { willReadFrequently: true });
    sourceCtx.clearRect(0, 0, width, height);
    sourceCtx.drawImage(image, 0, 0, width, height);
    state.sourceImageData = sourceCtx.getImageData(0, 0, width, height);

    els.originalCanvas.width = width;
    els.originalCanvas.height = height;
    originalCtx.clearRect(0, 0, width, height);
    originalCtx.drawImage(state.sourceCanvas, 0, 0);

    state.fileName = file.name;
    els.fileName.textContent = file.name;
    els.imageMeta.textContent = `${width} x ${height}px`;
    els.originalEmpty.classList.add("is-hidden");
    els.clearButton.disabled = false;
    els.removeButton.disabled = false;
    resetResult();
    setStatus("Ảnh sẵn sàng");
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  setBusy(true);
  setStatus("Đang đọc ảnh", 10);
  try {
    await loadImageToCanvas(file);
  } catch (error) {
    console.error(error);
    setStatus("Không đọc được ảnh");
  } finally {
    setBusy(false);
  }
}

function makePipelineOptions({ compatMode = false } = {}) {
  const device = getDeviceValue();
  const options = {
    progress_callback: (progress) => {
      const name = progress.file || progress.name || "model";
      if (progress.status === "progress" && Number.isFinite(progress.progress)) {
        setStatus(`Đang tải ${name}`, progress.progress);
      } else if (progress.status === "done") {
        setStatus(`Đã tải ${name}`, 100);
      } else if (progress.status) {
        setStatus(progress.status);
      }
    }
  };

  if (els.dtypeSelect.value !== "auto") {
    options.dtype = els.dtypeSelect.value;
  }

  if (device === "webgpu") {
    options.device = "webgpu";
  }

  if (compatMode) {
    options.session_options = {
      graphOptimizationLevel: "disabled",
      enableMemPattern: false,
      enableCpuMemArena: false
    };
  }

  return options;
}

async function loadSegmentationPipeline(pipeline, modelId) {
  try {
    return await pipeline(TASK_PRIMARY, modelId, makePipelineOptions());
  } catch (error) {
    if (!isKn4666Model(modelId) || !isShapeError(error)) {
      throw error;
    }

    console.warn("kn4666 ONNX session failed, retrying with compatibility options.", error);
    setStatus("Thử ONNX compat mode", 62);
    return pipeline(TASK_PRIMARY, modelId, makePipelineOptions({ compatMode: true }));
  }
}

async function ensureModel() {
  const modelId = getModelId();
  const key = `${modelId}|${getRuntimeLabel()}`;
  if (state.model && state.modelKey === key) return state.model;
  if (isGatedBrowserModel(modelId)) {
    throw new Error("official_rmbg_gated_browser_model");
  }

  setBusy(true);
  setStatus("Đang khởi tạo model", 0);
  els.loadModelButton.textContent = "Đang tải...";
  updateMetrics("-");
  let loaded = false;

  try {
    const { pipeline } = await ensureTransformers(modelId);
    setStatus("Đang tải ONNX", 8);
    state.modelTask = TASK_PRIMARY;
    state.model = await loadSegmentationPipeline(pipeline, modelId);
    loaded = true;
  } catch (primaryError) {
    if (isAccessError(primaryError) || isShapeError(primaryError)) {
      throw primaryError;
    }
    console.warn("Primary segmentation pipeline failed, trying fallback.", primaryError);
    state.modelTask = TASK_FALLBACK;
    const { pipeline } = await ensureTransformers(modelId);
    state.model = await pipeline(TASK_FALLBACK, modelId, makePipelineOptions());
    loaded = true;
  } finally {
    setBusy(false);
    if (!loaded) {
      els.loadModelButton.textContent = "Tải model";
    }
  }

  state.modelKey = key;
  els.loadModelButton.textContent = "Model sẵn sàng";
  setStatus("Model sẵn sàng", 100);
  updateMetrics("-");
  return state.model;
}

function rawToImageData(raw) {
  const channels = raw.channels || 4;
  if (channels !== 4) {
    throw new Error(`Expected RGBA output, received ${channels} channels.`);
  }
  const data = raw.data instanceof Uint8ClampedArray
    ? new Uint8ClampedArray(raw.data)
    : new Uint8ClampedArray(raw.data.buffer || raw.data);
  return new ImageData(data, raw.width, raw.height);
}

function maskToImageData(maskRaw) {
  const source = state.sourceImageData;
  const output = new ImageData(new Uint8ClampedArray(source.data), source.width, source.height);
  const mask = maskRaw.data;
  const channels = maskRaw.channels || 1;
  for (let i = 0, p = 0; i < output.data.length; i += 4, p += channels) {
    output.data[i + 3] = mask[p];
  }
  return output;
}

function normalizeSegmentationOutput(output) {
  const first = Array.isArray(output) ? output[0] : output;
  if (!first) throw new Error("Model returned no output.");
  if (first.data && first.width && first.height) return rawToImageData(first);
  if (first.mask?.data) return maskToImageData(first.mask);
  if (first.mask && first.mask.width && first.mask.height) return maskToImageData(first.mask);
  throw new Error("Unsupported segmentation output shape.");
}

function fitCanvasToImageData(canvas, ctx, imageData) {
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  ctx.clearRect(0, 0, imageData.width, imageData.height);
  ctx.putImageData(imageData, 0, 0);
}

function refineAlpha() {
  if (!state.baseResultImageData) return;
  const cleanup = Number(els.cleanupSlider.value) / 100;
  const alphaPower = Number(els.alphaSlider.value) / 100;
  const src = state.baseResultImageData.data;
  const next = new Uint8ClampedArray(src);

  for (let i = 3; i < next.length; i += 4) {
    let alpha = src[i] / 255;
    if (cleanup > 0) {
      alpha = alpha <= cleanup ? 0 : (alpha - cleanup) / (1 - cleanup);
    }
    alpha = Math.pow(alpha, alphaPower);
    next[i] = Math.round(Math.max(0, Math.min(1, alpha)) * 255);
  }

  state.finalImageData = new ImageData(next, state.baseResultImageData.width, state.baseResultImageData.height);
  fitCanvasToImageData(els.resultCanvas, resultCtx, state.finalImageData);
  els.resultEmpty.classList.add("is-hidden");
  setResultActions(true);
}

async function removeBackground() {
  if (!state.sourceImageData) return;
  const started = performance.now();
  setBusy(true);
  setResultActions(false);
  setStatus("Đang tách nền", null);

  try {
    const model = await ensureModel();
    setBusy(true);
    setStatus("Đang chạy ONNX", null);
    const output = await model(state.sourceCanvas);
    state.baseResultImageData = normalizeSegmentationOutput(output);
    refineAlpha();
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    setStatus("Hoàn tất", 100);
    updateMetrics(`${seconds}s`);
  } catch (error) {
    console.error(error);
    setStatus(readableError(error));
    setResultActions(false);
  } finally {
    setBusy(false);
  }
}

function readableError(error) {
  const message = error?.message || String(error);
  if (isAccessError(error)) {
    return "Model bị chặn: dùng ONNX web hoặc self-host";
  }
  if (isShapeError(error)) {
    return "ONNX của model này chưa hợp browser runtime";
  }
  if (message.toLowerCase().includes("webgpu")) {
    return "WebGPU không khả dụng";
  }
  if (message.toLowerCase().includes("dynamically imported") || message.toLowerCase().includes("failed to fetch")) {
    return "Không tải được Transformers.js";
  }
  return "Chưa chạy được model";
}

function isAccessError(error) {
  const message = (error?.message || String(error)).toLowerCase();
  return message.includes("401")
    || message.includes("403")
    || message.includes("gated")
    || message.includes("invalid username or password")
    || message.includes("official_rmbg_gated_browser_model");
}

function isShapeError(error) {
  const message = (error?.message || String(error)).toLowerCase();
  return message.includes("shapeinferenceerror")
    || message.includes("mismatch between number of inferred and declared dimensions");
}

function makeDownloadName(suffix) {
  const base = state.fileName.replace(/\.[^.]+$/, "") || "rmbg";
  return `${base}${suffix}.png`;
}

function canvasToBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Could not export canvas."));
    }, "image/png");
  });
}

async function downloadCanvas(canvas, name) {
  const blob = await canvasToBlob(canvas);
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function copyResult() {
  if (!state.finalImageData || !window.ClipboardItem) return;
  const blob = await canvasToBlob(els.resultCanvas);
  await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
  setStatus("Đã copy PNG", 100);
}

function buildMaskCanvas() {
  const maskCanvas = document.createElement("canvas");
  const maskCtx = maskCanvas.getContext("2d");
  const source = state.finalImageData;
  maskCanvas.width = source.width;
  maskCanvas.height = source.height;
  const maskData = new ImageData(source.width, source.height);

  for (let i = 0; i < source.data.length; i += 4) {
    const alpha = source.data[i + 3];
    maskData.data[i] = alpha;
    maskData.data[i + 1] = alpha;
    maskData.data[i + 2] = alpha;
    maskData.data[i + 3] = 255;
  }

  maskCtx.putImageData(maskData, 0, 0);
  return maskCanvas;
}

function setPreviewBackground(value) {
  els.resultFrame.classList.toggle("checker", value === "checker");
  els.resultFrame.style.backgroundColor = value === "checker" ? "" : value;
  if (value !== "checker") {
    els.resultFrame.style.backgroundImage = "none";
  } else {
    els.resultFrame.style.backgroundImage = "";
  }
}

els.fileInput.addEventListener("change", () => handleFile(els.fileInput.files?.[0]));

["dragenter", "dragover"].forEach((eventName) => {
  els.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    els.dropZone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  els.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    els.dropZone.classList.remove("dragover");
  });
});

els.dropZone.addEventListener("drop", (event) => {
  handleFile(event.dataTransfer?.files?.[0]);
});

els.modelPreset.addEventListener("change", () => {
  applyModelProfile();
  updateModelControls();
  state.model = null;
  state.modelKey = "";
  els.loadModelButton.textContent = "Tải model";
  updateMetrics("-");
});

els.customModel.addEventListener("change", () => {
  state.model = null;
  state.modelKey = "";
  els.loadModelButton.textContent = "Tải model";
});

[els.deviceSelect, els.dtypeSelect].forEach((control) => {
  control.addEventListener("change", () => {
    state.model = null;
    state.modelKey = "";
    els.loadModelButton.textContent = "Tải model";
    updateMetrics("-");
  });
});

els.maxSide.addEventListener("change", () => {
  if (els.fileInput.files?.[0]) handleFile(els.fileInput.files[0]);
});

els.loadModelButton.addEventListener("click", () => ensureModel().catch((error) => {
  console.error(error);
  setStatus(readableError(error));
  setBusy(false);
}));

els.removeButton.addEventListener("click", removeBackground);
els.clearButton.addEventListener("click", clearAll);

els.downloadButton.addEventListener("click", () => {
  if (state.finalImageData) downloadCanvas(els.resultCanvas, makeDownloadName("-cutout"));
});

els.copyButton.addEventListener("click", () => {
  copyResult().catch((error) => {
    console.error(error);
    setStatus("Không copy được PNG");
  });
});

els.maskButton.addEventListener("click", () => {
  if (state.finalImageData) downloadCanvas(buildMaskCanvas(), makeDownloadName("-mask"));
});

els.cleanupSlider.addEventListener("input", () => {
  els.cleanupValue.textContent = els.cleanupSlider.value;
  refineAlpha();
});

els.alphaSlider.addEventListener("input", () => {
  els.alphaValue.textContent = (Number(els.alphaSlider.value) / 100).toFixed(2);
  refineAlpha();
});

els.swatches.addEventListener("click", (event) => {
  const button = event.target.closest(".swatch");
  if (!button) return;
  els.swatches.querySelectorAll(".swatch").forEach((swatch) => swatch.classList.remove("active"));
  button.classList.add("active");
  setPreviewBackground(button.dataset.bg);
});

updateModelControls();
applyModelProfile();
updateMetrics("-");
setStatus("Chưa có ảnh");
