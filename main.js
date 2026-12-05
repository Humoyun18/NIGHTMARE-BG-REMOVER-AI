"use strict";

/* =====================================
   NIGHTMARE BG v2.2
   BRIA RMBG 1.4 — with loading popup
===================================== */

const $ = id => document.getElementById(id);

const fileInput   = $("fileInput");
const selectBtn   = $("selectBtn");
const removeBtn   = $("removeBtn");
const downloadBtn = $("downloadBtn");
const resetBtn    = $("resetBtn");

const statusText  = $("status");
const preview     = $("preview");
const originalImage = $("originalImage");
const canvas      = $("resultCanvas");
const uploadBox   = $("uploadBox");

const overlay     = $("loadingOverlay");
const loadingText = $("loadingText");
const progressBar = $("progressBar");
const loadingPercent = $("loadingPercent");

const MODEL_PATH  = "./models/model_quantized.onnx";
const SIZE        = 1024;
const MAX_PIXELS  = 6000000;

let session   = null;
let currentFile = null;
let imageURL  = null;
let busy      = false;

// =====================================
// LOADING OVERLAY HELPERS
// =====================================

function setLoadingProgress(percent, message) {
    const p = Math.max(0, Math.min(100, Math.round(percent)));
    progressBar.style.width = p + "%";
    loadingPercent.textContent = p + "%";
    if (message) loadingText.textContent = message;
}

function hideLoadingOverlay() {
    overlay.classList.add("hidden");
}

function showLoadingError(message) {
    overlay.classList.add("error");
    loadingText.textContent = message;
    loadingPercent.textContent = "ERROR";
    progressBar.style.width = "100%";
}

// =====================================
// STATUS (main page)
// =====================================

function status(message) {
    statusText.textContent = message;
    console.log("[NIGHTMARE BG]", message);
}

// =====================================
// MODEL LOADING (with real progress)
// =====================================

async function loadModel() {
    try {
        setLoadingProgress(2, "Preparing AI engine...");

        ort.env.wasm.wasmPaths =
            "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";
        ort.env.wasm.numThreads = 1;

        setLoadingProgress(5, "Downloading AI model (~42 MB)...");

        const response = await fetch(MODEL_PATH);
        if (!response.ok) {
            throw new Error("Model HTTP " + response.status);
        }

        const contentLength = response.headers.get("Content-Length");
        const total = contentLength ? parseInt(contentLength, 10) : 0;

        // Stream download with progress
        const reader = response.body.getReader();
        const chunks = [];
        let received = 0;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            chunks.push(value);
            received += value.length;

            if (total > 0) {
                // 5% → 85% range for download
                const pct = 5 + (received / total) * 80;
                const mb = (received / 1048576).toFixed(1);
                const totalMb = (total / 1048576).toFixed(0);
                setLoadingProgress(pct, `Downloading model... ${mb} / ${totalMb} MB`);
            } else {
                // unknown size — fake smooth progress up to 80%
                const fake = Math.min(80, 5 + received / 600000);
                setLoadingProgress(fake, `Downloading model... ${(received / 1048576).toFixed(1)} MB`);
            }
        }

        // Combine chunks into ArrayBuffer
        setLoadingProgress(88, "Assembling model...");
        const model = new Uint8Array(received);
        let offset = 0;
        for (const chunk of chunks) {
            model.set(chunk, offset);
            offset += chunk.length;
        }

        setLoadingProgress(92, "Initializing neural network...");

        session = await ort.InferenceSession.create(model.buffer, {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all"
        });

        console.log("INPUTS:", session.inputNames);
        console.log("OUTPUTS:", session.outputNames);
        window.__nightmareSession = session;

        setLoadingProgress(100, "AI Engine Ready!");
        status("AI ENGINE READY ✓");
        removeBtn.disabled = !currentFile;

        // Short delay so user sees 100%
        await new Promise(r => setTimeout(r, 450));
        hideLoadingOverlay();

    } catch (error) {
        console.error(error);
        showLoadingError("Failed to load model: " + error.message);
        status("MODEL ERROR: " + error.message);
    }
}

// =====================================
// IMAGE PICKER + DRAG & DROP
// =====================================

function loadImageFile(file) {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
        status("Invalid image format!");
        return;
    }

    if (imageURL) URL.revokeObjectURL(imageURL);

    currentFile = file;
    imageURL = URL.createObjectURL(file);

    originalImage.onload = () => {
        preview.hidden = false;
        originalImage.hidden = false;
        canvas.hidden = true;

        downloadBtn.hidden = true;
        if (resetBtn) resetBtn.hidden = false;

        removeBtn.disabled = !session;
        uploadBox.hidden = true;

        status("IMAGE READY — " + originalImage.naturalWidth + "×" + originalImage.naturalHeight);
    };

    originalImage.onerror = () => {
        status("Cannot load image!");
    };

    originalImage.src = imageURL;
}

selectBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (!busy) fileInput.click();
});

uploadBox.addEventListener("click", () => {
    if (!busy) fileInput.click();
});

fileInput.addEventListener("change", () => {
    loadImageFile(fileInput.files[0]);
});

// Drag & drop
["dragenter", "dragover"].forEach(ev => {
    uploadBox.addEventListener(ev, e => {
        e.preventDefault();
        e.stopPropagation();
        uploadBox.classList.add("dragover");
    });
});

["dragleave", "drop"].forEach(ev => {
    uploadBox.addEventListener(ev, e => {
        e.preventDefault();
        e.stopPropagation();
        uploadBox.classList.remove("dragover");
    });
});

uploadBox.addEventListener("drop", e => {
    if (busy) return;
    const file = e.dataTransfer.files[0];
    loadImageFile(file);
});

// =====================================
// PREPROCESSING  (mean=0.5, std=1.0)
// =====================================

function preprocessImage(image) {
    const temp = document.createElement("canvas");
    temp.width  = SIZE;
    temp.height = SIZE;

    const ctx = temp.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(image, 0, 0, SIZE, SIZE);

    const pixels = ctx.getImageData(0, 0, SIZE, SIZE).data;
    const plane  = SIZE * SIZE;
    const data   = new Float32Array(plane * 3);

    for (let i = 0; i < plane; i++) {
        const p = i * 4;
        data[i]             = pixels[p]     / 255 - 0.5;
        data[plane + i]     = pixels[p + 1] / 255 - 0.5;
        data[plane * 2 + i] = pixels[p + 2] / 255 - 0.5;
    }

    return new ort.Tensor("float32", data, [1, 3, SIZE, SIZE]);
}

// =====================================
// BILINEAR MASK RESIZE
// =====================================

function resizeMask(source, srcW, srcH, dstW, dstH) {
    const output = new Float32Array(dstW * dstH);
    const scaleX = srcW / dstW;
    const scaleY = srcH / dstH;

    for (let y = 0; y < dstH; y++) {
        const fy = (y + 0.5) * scaleY - 0.5;
        const y0 = Math.max(0, Math.floor(fy));
        const y1 = Math.min(srcH - 1, y0 + 1);
        const wy = Math.max(0, fy - y0);

        for (let x = 0; x < dstW; x++) {
            const fx = (x + 0.5) * scaleX - 0.5;
            const x0 = Math.max(0, Math.floor(fx));
            const x1 = Math.min(srcW - 1, x0 + 1);
            const wx = Math.max(0, fx - x0);

            const a = source[y0 * srcW + x0];
            const b = source[y0 * srcW + x1];
            const c = source[y1 * srcW + x0];
            const d = source[y1 * srcW + x1];

            const top    = a * (1 - wx) + b * wx;
            const bottom = c * (1 - wx) + d * wx;
            output[y * dstW + x] = top * (1 - wy) + bottom * wy;
        }
    }
    return output;
}

// =====================================
// APPLY TRANSPARENT MASK
// =====================================

function applyMask(maskData, maskW, maskH, image) {
    const width  = image.naturalWidth;
    const height = image.naturalHeight;

    const resized = resizeMask(maskData, maskW, maskH, width, height);

    let min = Infinity;
    let max = -Infinity;

    for (let i = 0; i < resized.length; i++) {
        const value = resized[i];
        if (!Number.isFinite(value)) {
            throw new Error("Invalid mask values!");
        }
        if (value < min) min = value;
        if (value > max) max = value;
    }

    if (max - min < 1e-6) {
        throw new Error("AI generated an empty mask!");
    }

    const outputCanvas = canvas;
    outputCanvas.width  = width;
    outputCanvas.height = height;

    const ctx = outputCanvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(image, 0, 0, width, height);

    const result  = ctx.getImageData(0, 0, width, height);
    const pixels  = result.data;
    const range   = max - min;

    for (let i = 0; i < resized.length; i++) {
        const normalized = (resized[i] - min) / range;
        const alpha = Math.round(Math.max(0, Math.min(1, normalized)) * 255);
        pixels[i * 4 + 3] = alpha;
    }

    ctx.putImageData(result, 0, 0);
}

// =====================================
// AI PROCESSING
// =====================================

removeBtn.addEventListener("click", async () => {
    if (busy) return;

    if (!session) {
        status("AI MODEL NOT READY!");
        return;
    }

    if (!currentFile) {
        status("SELECT AN IMAGE FIRST!");
        return;
    }

    const pixels = originalImage.naturalWidth * originalImage.naturalHeight;
    if (pixels > MAX_PIXELS) {
        status("Image is too large (max ~6 MP). Choose a smaller image.");
        return;
    }

    busy = true;
    removeBtn.disabled = true;
    selectBtn.disabled = true;
    if (resetBtn) resetBtn.disabled = true;

    removeBtn.innerHTML = '<span class="spinner"></span> Processing...';
    statusText.classList.add("working");

    try {
        status("Preparing image...");
        await new Promise(r => requestAnimationFrame(r));

        const input = preprocessImage(originalImage);

        status("AI ANALYZING IMAGE...");
        const results = await session.run({
            [session.inputNames[0]]: input
        });

        const output = results[session.outputNames[0]];
        if (!output) throw new Error("AI output missing!");

        console.log("OUTPUT SHAPE:", output.dims);

        const dims = output.dims;
        if (dims.length !== 4 || dims[0] !== 1 || dims[1] !== 1) {
            throw new Error("Unexpected output shape: " + dims);
        }

        const maskH = dims[2];
        const maskW = dims[3];
        if (!maskW || !maskH) throw new Error("Invalid mask dimensions!");

        status("REMOVING BACKGROUND...");
        await new Promise(r => requestAnimationFrame(r));

        applyMask(output.data, maskW, maskH, originalImage);

        originalImage.hidden = true;
        canvas.hidden = false;
        downloadBtn.hidden = false;

        status("BACKGROUND REMOVED! ✓");

    } catch (error) {
        console.error("PROCESSING ERROR:", error);
        status("ERROR: " + error.message);
    } finally {
        busy = false;
        removeBtn.disabled = !session;
        selectBtn.disabled = false;
        if (resetBtn) resetBtn.disabled = false;
        removeBtn.innerHTML = "Remove Background";
        statusText.classList.remove("working");
    }
});

// =====================================
// DOWNLOAD PNG
// =====================================

downloadBtn.addEventListener("click", () => {
    if (!canvas.width) return;

    canvas.toBlob(blob => {
        if (!blob) {
            status("PNG EXPORT FAILED!");
            return;
        }
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = "nightmare-bg.png";
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 2000);
        status("Downloaded!");
    }, "image/png");
});

// =====================================
// RESET
// =====================================

if (resetBtn) {
    resetBtn.addEventListener("click", () => {
        if (busy) return;
        if (imageURL) URL.revokeObjectURL(imageURL);
        imageURL = null;
        currentFile = null;
        fileInput.value = "";

        originalImage.src = "";
        originalImage.hidden = true;
        canvas.hidden = true;
        preview.hidden = true;
        downloadBtn.hidden = true;
        resetBtn.hidden = true;
        uploadBox.hidden = false;
        removeBtn.disabled = true;

        status(session ? "AI ENGINE READY ✓" : "Initializing...");
    });
}

// =====================================
// START — immediately begin model load
// =====================================

loadModel();
