const STABLE_MODEL = "studioludens/birefnet-lite-512";
const INSPYRENET_MODEL = "OS-Software/InSPyReNet-SwinB-Plus-Ultra-ONNX";
const MODEL_PRESET = INSPYRENET_MODEL;
const TASK_PRIMARY = "image-segmentation";
const TASK_FALLBACK = "background-removal";
const TRANSFORMERS_CDN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0";
const GATED_BROWSER_MODELS = new Set(["briaai/rmbg-2.0", "webnn/rmbg-2.0"]);
const MODEL_PROFILES = {
  [STABLE_MODEL]: { device: "auto", dtype: "auto" },
  [INSPYRENET_MODEL]: { device: "auto", dtype: "auto" }
};

let transformers = null;
let transformersPromise = null;

const $ = (id) => document.getElementById(id);

const els = {
  fileInput: $("fileInput"),
  dropZone: $("dropZone"),
  maxSide: $("maxSide"),
  cutoutMode: $("cutoutMode"),
  modelPreset: $("modelPreset"),
  customModel: $("customModel"),
  deviceSelect: $("deviceSelect"),
  dtypeSelect: $("dtypeSelect"),
  loadModelButton: $("loadModelButton"),
  removeButton: $("removeButton"),
  clearButton: $("clearButton"),
  undoStrokeButton: $("undoStrokeButton"),
  clearSelectionButton: $("clearSelectionButton"),
  downloadButton: $("downloadButton"),
  copyButton: $("copyButton"),
  maskButton: $("maskButton"),
  originalCanvas: $("originalCanvas"),
  originalFrame: $("originalFrame"),
  resultCanvas: $("resultCanvas"),
  resultFrame: $("resultFrame"),
  selectionCanvas: $("selectionCanvas"),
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
  strokes: [],
  currentStroke: null,
  selecting: false,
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

function getCutoutMode() {
  return els.cutoutMode.value;
}

function isLocalModelPath(modelId) {
  return modelId.startsWith("/") || modelId.startsWith("./") || modelId.startsWith("../");
}

function isGatedBrowserModel(modelId) {
  return GATED_BROWSER_MODELS.has(modelId.trim().toLowerCase());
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

function getActiveModelLabel() {
  const mode = getCutoutMode();
  if (mode === "draw") return `Draw + ${getModelId()}`;
  return getModelId();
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
  els.undoStrokeButton.disabled = isBusy || !state.strokes.length;
  els.clearSelectionButton.disabled = isBusy || !state.strokes.length;
  els.fileInput.disabled = isBusy;
}

function setResultActions(enabled) {
  els.downloadButton.disabled = !enabled;
  els.copyButton.disabled = !enabled;
  els.maskButton.disabled = !enabled;
}

function isDrawMode() {
  return getCutoutMode() === "draw";
}

function updateSelectionControls() {
  const selectable = Boolean(state.sourceImageData) && isDrawMode();
  els.originalFrame.classList.toggle("selectable", selectable);
  els.undoStrokeButton.disabled = state.busy || !state.strokes.length;
  els.clearSelectionButton.disabled = state.busy || !state.strokes.length;
  renderSelectionCanvas();
}

function clearSelections({ reset = true } = {}) {
  state.strokes = [];
  state.currentStroke = null;
  state.selecting = false;
  updateSelectionControls();
  if (reset) resetResult();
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
  els.metricModel.textContent = getActiveModelLabel();
  els.metricRuntime.textContent = getRuntimeLabel();
  els.metricTime.textContent = time;
}

async function ensureTransformers(modelId = "", { silent = false } = {}) {
  if (!transformers) {
    if (!silent) setStatus("Đang tải Transformers.js", 4);
    transformersPromise ||= import(TRANSFORMERS_CDN);
    transformers = await transformersPromise;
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
  state.strokes = [];
  state.currentStroke = null;
  state.selecting = false;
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
  updateSelectionControls();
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
    state.strokes = [];
    state.currentStroke = null;
    state.selecting = false;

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
    updateSelectionControls();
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

function makePipelineOptions() {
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

  return options;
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
    state.model = await pipeline(TASK_PRIMARY, modelId, makePipelineOptions());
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

function maskToImageData(maskRaw, source = state.sourceImageData) {
  const output = new ImageData(new Uint8ClampedArray(source.data), source.width, source.height);
  const mask = maskRaw.data;
  const channels = maskRaw.channels || 1;
  for (let i = 0, p = 0; i < output.data.length; i += 4, p += channels) {
    output.data[i + 3] = mask[p];
  }
  return output;
}

function normalizeSegmentationOutput(output, source = state.sourceImageData) {
  const first = Array.isArray(output) ? output[0] : output;
  if (!first) throw new Error("Model returned no output.");
  if (first.data && first.width && first.height) return rawToImageData(first);
  if (first.mask?.data) return maskToImageData(first.mask, source);
  if (first.mask && first.mask.width && first.mask.height) return maskToImageData(first.mask, source);
  throw new Error("Unsupported segmentation output shape.");
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function getCanvasPoint(event) {
  const rect = els.originalCanvas.getBoundingClientRect();
  return {
    x: clamp(((event.clientX - rect.left) / rect.width) * els.originalCanvas.width, 0, els.originalCanvas.width),
    y: clamp(((event.clientY - rect.top) / rect.height) * els.originalCanvas.height, 0, els.originalCanvas.height)
  };
}

function addStrokePoint(event) {
  if (!state.selecting || !state.currentStroke) return;
  const point = getCanvasPoint(event);
  const previous = state.currentStroke.points[state.currentStroke.points.length - 1];
  const distance = Math.hypot(point.x - previous.x, point.y - previous.y);
  if (distance >= 2) {
    state.currentStroke.points.push(point);
    renderSelectionCanvas();
  }
}

function positionSelectionCanvas() {
  if (!state.sourceImageData) {
    els.selectionCanvas.width = 0;
    els.selectionCanvas.height = 0;
    els.selectionCanvas.style.width = "0";
    els.selectionCanvas.style.height = "0";
    return;
  }

  els.selectionCanvas.width = state.sourceImageData.width;
  els.selectionCanvas.height = state.sourceImageData.height;
  const frameRect = els.originalFrame.getBoundingClientRect();
  const canvasRect = els.originalCanvas.getBoundingClientRect();
  els.selectionCanvas.style.left = `${canvasRect.left - frameRect.left}px`;
  els.selectionCanvas.style.top = `${canvasRect.top - frameRect.top}px`;
  els.selectionCanvas.style.width = `${canvasRect.width}px`;
  els.selectionCanvas.style.height = `${canvasRect.height}px`;
}

function traceOutlinePath(ctx, stroke, offsetX = 0, offsetY = 0) {
  if (!stroke?.points?.length) return;
  ctx.beginPath();
  ctx.moveTo(stroke.points[0].x - offsetX, stroke.points[0].y - offsetY);
  for (const point of stroke.points.slice(1)) {
    ctx.lineTo(point.x - offsetX, point.y - offsetY);
  }
  if (stroke.points.length > 2) ctx.closePath();
}

function drawOutline(ctx, stroke, {
  offsetX = 0,
  offsetY = 0,
  style = "rgba(0, 168, 150, 0.92)"
} = {}) {
  if (!stroke?.points?.length) return;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = 3;
  traceOutlinePath(ctx, stroke, offsetX, offsetY);
  ctx.strokeStyle = style;
  ctx.stroke();
  ctx.restore();
}

function drawStroke(ctx, stroke) {
  drawOutline(ctx, stroke);
}

function renderSelectionCanvas() {
  positionSelectionCanvas();
  if (!state.sourceImageData) return;

  const ctx = els.selectionCanvas.getContext("2d");
  ctx.clearRect(0, 0, els.selectionCanvas.width, els.selectionCanvas.height);
  for (const stroke of state.strokes) drawStroke(ctx, stroke);
  if (state.currentStroke) drawStroke(ctx, state.currentStroke);
}

function getStrokeBounds(stroke) {
  let left = Infinity;
  let top = Infinity;
  let right = -Infinity;
  let bottom = -Infinity;

  for (const point of stroke.points) {
    left = Math.min(left, point.x);
    top = Math.min(top, point.y);
    right = Math.max(right, point.x);
    bottom = Math.max(bottom, point.y);
  }

  const padding = 16;
  const x1 = clamp(left - padding, 0, state.sourceImageData.width);
  const y1 = clamp(top - padding, 0, state.sourceImageData.height);
  const x2 = clamp(right + padding, 0, state.sourceImageData.width);
  const y2 = clamp(bottom + padding, 0, state.sourceImageData.height);
  return {
    x: Math.round(x1),
    y: Math.round(y1),
    width: Math.round(x2 - x1),
    height: Math.round(y2 - y1)
  };
}

function getSelectionRects() {
  return state.strokes
    .filter((stroke) => stroke.points.length > 0)
    .map((stroke) => ({ ...getStrokeBounds(stroke), strokes: [stroke] }))
    .filter((selection) => selection.width >= 8 && selection.height >= 8);
}

function fitCanvasToImageData(canvas, ctx, imageData) {
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  ctx.clearRect(0, 0, imageData.width, imageData.height);
  ctx.putImageData(imageData, 0, 0);
}

function resizeImageData(imageData, width, height) {
  if (imageData.width === width && imageData.height === height) return imageData;

  const sourceCanvas = document.createElement("canvas");
  sourceCanvas.width = imageData.width;
  sourceCanvas.height = imageData.height;
  sourceCanvas.getContext("2d").putImageData(imageData, 0, 0);

  const targetCanvas = document.createElement("canvas");
  targetCanvas.width = width;
  targetCanvas.height = height;
  const targetCtx = targetCanvas.getContext("2d", { willReadFrequently: true });
  targetCtx.drawImage(sourceCanvas, 0, 0, width, height);
  return targetCtx.getImageData(0, 0, width, height);
}

function buildEmptyResultImageData() {
  const source = state.sourceImageData;
  const output = new ImageData(new Uint8ClampedArray(source.data), source.width, source.height);
  for (let i = 3; i < output.data.length; i += 4) {
    output.data[i] = 0;
  }
  return output;
}

function pasteImageData(target, source, rect) {
  const fitted = resizeImageData(source, rect.width, rect.height);
  for (let y = 0; y < rect.height; y += 1) {
    for (let x = 0; x < rect.width; x += 1) {
      const sourceIndex = (y * rect.width + x) * 4;
      const targetIndex = ((rect.y + y) * target.width + rect.x + x) * 4;
      const sourceAlpha = fitted.data[sourceIndex + 3] / 255;
      if (sourceAlpha <= 0.01) continue;

      const targetAlpha = target.data[targetIndex + 3] / 255;
      const nextAlpha = sourceAlpha + targetAlpha * (1 - sourceAlpha);
      if (nextAlpha <= 0) continue;

      target.data[targetIndex] = Math.round(
        (fitted.data[sourceIndex] * sourceAlpha
          + target.data[targetIndex] * targetAlpha * (1 - sourceAlpha)) / nextAlpha
      );
      target.data[targetIndex + 1] = Math.round(
        (fitted.data[sourceIndex + 1] * sourceAlpha
          + target.data[targetIndex + 1] * targetAlpha * (1 - sourceAlpha)) / nextAlpha
      );
      target.data[targetIndex + 2] = Math.round(
        (fitted.data[sourceIndex + 2] * sourceAlpha
          + target.data[targetIndex + 2] * targetAlpha * (1 - sourceAlpha)) / nextAlpha
      );
      target.data[targetIndex + 3] = Math.round(nextAlpha * 255);
    }
  }
}

function buildOutlineMask(rect) {
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = rect.width;
  maskCanvas.height = rect.height;
  const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
  maskCtx.fillStyle = "#fff";

  for (const stroke of rect.strokes) {
    traceOutlinePath(maskCtx, stroke, rect.x, rect.y);
    maskCtx.fill("evenodd");
  }

  return maskCtx.getImageData(0, 0, rect.width, rect.height);
}

function sampleMatteColor(imageData, mask) {
  const width = imageData.width;
  const height = imageData.height;
  const sums = [0, 0, 0];
  let count = 0;

  const sample = (x, y) => {
    const index = (y * width + x) * 4;
    if (mask.data[index + 3] > 12) return;
    sums[0] += imageData.data[index];
    sums[1] += imageData.data[index + 1];
    sums[2] += imageData.data[index + 2];
    count += 1;
  };

  for (let x = 0; x < width; x += 1) {
    sample(x, 0);
    sample(x, height - 1);
  }
  for (let y = 1; y < height - 1; y += 1) {
    sample(0, y);
    sample(width - 1, y);
  }

  if (!count) {
    for (let i = 0; i < imageData.data.length; i += 4) {
      if (mask.data[i + 3] > 12) continue;
      sums[0] += imageData.data[i];
      sums[1] += imageData.data[i + 1];
      sums[2] += imageData.data[i + 2];
      count += 1;
    }
  }

  if (!count) return [240, 240, 240];
  return sums.map((sum) => Math.round(sum / count));
}

function matteOutsideOutline(imageData, mask) {
  const masked = new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
  const matte = sampleMatteColor(imageData, mask);
  for (let i = 0; i < masked.data.length; i += 4) {
    if (mask.data[i + 3] > 0) {
      masked.data[i + 3] = 255;
      continue;
    }
    masked.data[i] = matte[0];
    masked.data[i + 1] = matte[1];
    masked.data[i + 2] = matte[2];
    masked.data[i + 3] = 255;
  }
  return masked;
}

function imageDataToCanvas(imageData) {
  const canvas = document.createElement("canvas");
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  canvas.getContext("2d").putImageData(imageData, 0, 0);
  return canvas;
}

function cropSelection(rect) {
  const cropCanvas = document.createElement("canvas");
  cropCanvas.width = rect.width;
  cropCanvas.height = rect.height;
  const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: true });
  cropCtx.drawImage(
    state.sourceCanvas,
    rect.x,
    rect.y,
    rect.width,
    rect.height,
    0,
    0,
    rect.width,
    rect.height
  );

  const mask = buildOutlineMask(rect);
  const maskedImageData = matteOutsideOutline(
    cropCtx.getImageData(0, 0, rect.width, rect.height),
    mask
  );

  return {
    canvas: imageDataToCanvas(maskedImageData),
    imageData: maskedImageData,
    mask
  };
}

function clipImageDataToMask(imageData, mask) {
  const clipped = new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
  for (let i = 0; i < clipped.data.length; i += 4) {
    const maskAlpha = mask.data[i + 3];
    if (maskAlpha <= 12) {
      clipped.data[i] = 0;
      clipped.data[i + 1] = 0;
      clipped.data[i + 2] = 0;
      clipped.data[i + 3] = 0;
    } else {
      clipped.data[i + 3] = Math.round(clipped.data[i + 3] * (maskAlpha / 255));
    }
  }
  return clipped;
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

async function runAutoCutout() {
  const model = await ensureModel();
  setBusy(true);
  setStatus("Đang chạy ONNX", null);
  const output = await model(state.sourceCanvas);
  return normalizeSegmentationOutput(output);
}

async function runDrawCutout() {
  const selections = getSelectionRects();
  if (!selections.length) throw new Error("draw_selection_empty");

  const model = await ensureModel();
  setBusy(true);
  const result = buildEmptyResultImageData();

  for (let index = 0; index < selections.length; index += 1) {
    const rect = selections[index];
    const crop = cropSelection(rect);
    setStatus(`Đang tách vùng ${index + 1}/${selections.length}`, null);
    const output = await model(crop.canvas);
    const cutout = normalizeSegmentationOutput(output, crop.imageData);
    pasteImageData(result, clipImageDataToMask(cutout, crop.mask), rect);
  }

  return result;
}

async function removeBackground() {
  if (!state.sourceImageData) return;
  const started = performance.now();
  setBusy(true);
  setResultActions(false);
  setStatus("Đang tách nền", null);

  try {
    const mode = getCutoutMode();
    if (mode === "draw") {
      state.baseResultImageData = await runDrawCutout();
    } else {
      state.baseResultImageData = await runAutoCutout();
    }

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
  if (message.toLowerCase().includes("draw_selection_empty")) {
    return "Khoanh một hoặc nhiều vùng muốn giữ trên ảnh gốc";
  }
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

els.originalCanvas.addEventListener("pointerdown", (event) => {
  if (!state.sourceImageData || !isDrawMode() || state.busy) return;
  event.preventDefault();
  els.originalCanvas.setPointerCapture(event.pointerId);
  state.selecting = true;
  state.currentStroke = {
    tool: "outline",
    size: 3,
    points: [getCanvasPoint(event)]
  };
  renderSelectionCanvas();
});

els.originalCanvas.addEventListener("pointermove", (event) => {
  if (!state.selecting || !state.currentStroke) return;
  event.preventDefault();
  addStrokePoint(event);
});

function finishSelection(event, shouldCommit) {
  if (!state.selecting) return;
  if (shouldCommit) addStrokePoint(event);
  if (els.originalCanvas.hasPointerCapture?.(event.pointerId)) {
    els.originalCanvas.releasePointerCapture(event.pointerId);
  }

  if (shouldCommit && state.currentStroke?.points.length) {
    state.strokes.push(state.currentStroke);
    resetResult();
  }

  state.selecting = false;
  state.currentStroke = null;
  updateSelectionControls();
}

els.originalCanvas.addEventListener("pointerup", (event) => finishSelection(event, true));
els.originalCanvas.addEventListener("pointercancel", (event) => finishSelection(event, false));
window.addEventListener("pointerup", (event) => finishSelection(event, true));
window.addEventListener("pointercancel", (event) => finishSelection(event, false));
window.addEventListener("blur", () => {
  if (state.selecting) {
    state.selecting = false;
    state.currentStroke = null;
    updateSelectionControls();
  }
});

els.modelPreset.addEventListener("change", () => {
  applyModelProfile();
  updateModelControls();
  state.model = null;
  state.modelKey = "";
  els.loadModelButton.textContent = "Tải model";
  updateMetrics("-");
});

els.cutoutMode.addEventListener("change", () => {
  updateSelectionControls();
  resetResult();
});

els.clearSelectionButton.addEventListener("click", () => clearSelections());

els.undoStrokeButton.addEventListener("click", () => {
  state.strokes.pop();
  updateSelectionControls();
  resetResult();
});

els.customModel.addEventListener("change", () => {
  state.model = null;
  state.modelKey = "";
  els.loadModelButton.textContent = "Tải model";
  updateMetrics("-");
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

window.addEventListener("resize", renderSelectionCanvas);

updateModelControls();
updateSelectionControls();
applyModelProfile();
updateMetrics("-");
setStatus("Chưa có ảnh");
