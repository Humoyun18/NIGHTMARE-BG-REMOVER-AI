// =====================================
// CONFIGURATION
// =====================================
// O'zingizning BRIA RMBG 1.4 ONNX model manzilingizni kiriting
const MODEL_URL = 'https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx';
const MODEL_SIZE = 1024; // RMBG-1.4 odatda 1024x1024 kirish oladi

// =====================================
// DOM ELEMENTS
// =====================================
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingText = document.getElementById('loadingText');
const progressBar = document.getElementById('progressBar');
const loadingPercent = document.getElementById('loadingPercent');

const processingOverlay = document.getElementById('processingOverlay');
const procStepText = document.getElementById('procStepText');
const procProgressBar = document.getElementById('procProgressBar');
const procPercent = document.getElementById('procPercent');
const procTimer = document.getElementById('procTimer');

const uploadBox = document.getElementById('uploadBox');
const fileInput = document.getElementById('fileInput');
const selectBtn = document.getElementById('selectBtn');
const preview = document.getElementById('preview');
const originalImage = document.getElementById('originalImage');
const resultCanvas = document.getElementById('resultCanvas');
const statusEl = document.getElementById('status');

const removeBtn = document.getElementById('removeBtn');
const downloadBtn = document.getElementById('downloadBtn');
const resetBtn = document.getElementById('resetBtn');

let ortSession = null;
let selectedFile = null;
let procInterval = null;
let timerInterval = null;

// =====================================
// MODEL LOADING WITH PROGRESS
// =====================================
function setModelProgress(percent, text) {
    const clamped = Math.max(0, Math.min(100, Math.round(percent)));
    progressBar.style.width = `${clamped}%`;
    loadingPercent.textContent = `${clamped}%`;
    if (text) loadingText.textContent = text;
}

async function fetchModelWithProgress(url) {
    const response = await fetch(url);
    if (!response.ok) {
        throw new Error(`Model yuklanmadi (HTTP ${response.status})`);
    }

    const contentLength = response.headers.get('content-length');
    if (!contentLength || !response.body) {
        const buffer = await response.arrayBuffer();
        setModelProgress(85, 'Initializing ONNX session...');
        return new Uint8Array(buffer);
    }

    const total = parseInt(contentLength, 10);
    const reader = response.body.getReader();
    const chunks = [];
    let received = 0;

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        const pct = (received / total) * 80; // 0% -> 80% yuklash uchun
        setModelProgress(pct, `Downloading AI model... (${(received / 1048576).toFixed(1)} MB)`);
    }

    const combined = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
        combined.set(chunk, offset);
        offset += chunk.length;
    }

    return combined;
}

async function initModel() {
    try {
        setModelProgress(5, 'Checking ONNX Runtime...');
        const modelBytes = await fetchModelWithProgress(MODEL_URL);

        setModelProgress(88, 'Compiling AI model in browser...');
        ortSession = await ort.InferenceSession.create(modelBytes, {
            executionProviders: ['wasm']
        });

        setModelProgress(100, 'AI Engine Ready!');
        statusEl.textContent = 'AI ENGINE READY ✓';
        statusEl.classList.remove('working');

        setTimeout(() => {
            loadingOverlay.classList.add('hidden');
        }, 350);
    } catch (err) {
        console.error(err);
        loadingOverlay.classList.add('error');
        setModelProgress(100, `Xatolik: ${err.message}`);
        statusEl.textContent = 'AI ENGINE ERROR ✕';
    }
}

// =====================================
// IMAGE PROCESSING POPUP CONTROLS
// =====================================
function setProcessingProgress(percent, stepText) {
    const clamped = Math.max(0, Math.min(100, percent));
    procProgressBar.style.width = `${clamped}%`;
    procPercent.textContent = `${Math.floor(clamped)}%`;
    if (stepText) procStepText.textContent = stepText;
}

function startProcessingPopup() {
    let currentPercent = 0;
    const startTime = performance.now();

    clearInterval(procInterval);
    clearInterval(timerInterval);

    setProcessingProgress(0, 'Rasm AI modelga tayyorlanmoqda...');
    procTimer.textContent = '0.0s';
    processingOverlay.classList.remove('hidden');

    timerInterval = setInterval(() => {
        const elapsed = ((performance.now() - startTime) / 1000).toFixed(1);
        procTimer.textContent = `${elapsed}s`;
    }, 100);

    procInterval = setInterval(() => {
        if (currentPercent < 25) {
            currentPercent += 3.5;
            setProcessingProgress(currentPercent, 'Rasm o‘lchamlari moslanmoqda...');
        } else if (currentPercent < 70) {
            currentPercent += 2.2;
            setProcessingProgress(currentPercent, 'AI obyekt chegaralarini aniqlamoqda...');
        } else if (currentPercent < 93) {
            currentPercent += 0.6;
            setProcessingProgress(currentPercent, 'Orqa fon ajratib olinmoqda...');
        } else {
            setProcessingProgress(93, 'Yakuniy maska chizilmoqda...');
        }
    }, 120);
}

function finishProcessingPopup() {
    clearInterval(procInterval);
    clearInterval(timerInterval);

    setProcessingProgress(100, 'Tayyor! Orqa fon olindi ✓');

    setTimeout(() => {
        processingOverlay.classList.add('hidden');
    }, 400);
}

function hideProcessingPopup() {
    clearInterval(procInterval);
    clearInterval(timerInterval);
    processingOverlay.classList.add('hidden');
}

// =====================================
// IMAGE UPLOAD & PREVIEW
// =====================================
function handleFile(file) {
    if (!file || !file.type.startsWith('image/')) return;
    selectedFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
        originalImage.src = e.target.result;
        originalImage.hidden = false;
        resultCanvas.hidden = true;
        preview.hidden = false;
        uploadBox.hidden = true;

        downloadBtn.hidden = true;
        resetBtn.hidden = false;
        removeBtn.disabled = !ortSession;
        statusEl.textContent = 'Rasm tanlandi. Fonni olib tashlashni bosing.';
        statusEl.classList.remove('working');
    };
    reader.readAsDataURL(file);
}

selectBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
});

uploadBox.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
        handleFile(e.target.files[0]);
    }
});

uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('dragover');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('dragover');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
    }
});

resetBtn.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    originalImage.src = '';
    preview.hidden = true;
    uploadBox.hidden = false;
    removeBtn.disabled = true;
    downloadBtn.hidden = true;
    resetBtn.hidden = true;
    statusEl.textContent = 'AI ENGINE READY ✓';
    statusEl.classList.remove('working');
});

// =====================================
// BACKGROUND REMOVAL INFERENCE
// =====================================
function preprocessImage(img) {
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = MODEL_SIZE;
    tempCanvas.height = MODEL_SIZE;
    const ctx = tempCanvas.getContext('2d');
    ctx.drawImage(img, 0, 0, MODEL_SIZE, MODEL_SIZE);

    const { data } = ctx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);
    const numPixels = MODEL_SIZE * MODEL_SIZE;
    const floatData = new Float32Array(3 * numPixels);

    // Normalize to [-0.5, 0.5] (RMBG-1.4 standard)
    for (let i = 0; i < numPixels; i++) {
        const r = data[i * 4] / 255.0 - 0.5;
        const g = data[i * 4 + 1] / 255.0 - 0.5;
        const b = data[i * 4 + 2] / 255.0 - 0.5;

        floatData[i] = r;
        floatData[numPixels + i] = g;
        floatData[2 * numPixels + i] = b;
    }

    return new ort.Tensor('float32', floatData, [1, 3, MODEL_SIZE, MODEL_SIZE]);
}

function applyMaskToCanvas(img, maskTensor) {
    const origW = img.naturalWidth;
    const origH = img.naturalHeight;

    // 1. Maska tensoridan maska canvas yasash
    const maskData = maskTensor.data;
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = 0; i < maskData.length; i++) {
        if (maskData[i] < minVal) minVal = maskData[i];
        if (maskData[i] > maxVal) maxVal = maskData[i];
    }

    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = MODEL_SIZE;
    maskCanvas.height = MODEL_SIZE;
    const maskCtx = maskCanvas.getContext('2d');
    const maskImgData = maskCtx.createImageData(MODEL_SIZE, MODEL_SIZE);

    const range = maxVal - minVal || 1;
    for (let i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
        const norm = (maskData[i] - minVal) / range;
        const alpha = Math.max(0, Math.min(255, Math.round(norm * 255)));
        maskImgData.data[i * 4] = 255;
        maskImgData.data[i * 4 + 1] = 255;
        maskImgData.data[i * 4 + 2] = 255;
        maskImgData.data[i * 4 + 3] = alpha;
    }
    maskCtx.putImageData(maskImgData, 0, 0);

    // 2. Asl o'lchamga moslashtirilgan maska
    const resizedMaskCanvas = document.createElement('canvas');
    resizedMaskCanvas.width = origW;
    resizedMaskCanvas.height = origH;
    const resizedMaskCtx = resizedMaskCanvas.getContext('2d');
    resizedMaskCtx.drawImage(maskCanvas, 0, 0, origW, origH);
    const resizedMaskAlpha = resizedMaskCtx.getImageData(0, 0, origW, origH).data;

    // 3. Yakuniy natija canvasga rasm + alpha kanalni yozish
    resultCanvas.width = origW;
    resultCanvas.height = origH;
    const outCtx = resultCanvas.getContext('2d');
    outCtx.drawImage(img, 0, 0, origW, origH);

    const outImgData = outCtx.getImageData(0, 0, origW, origH);
    for (let i = 0; i < origW * origH; i++) {
        outImgData.data[i * 4 + 3] = resizedMaskAlpha[i * 4 + 3];
    }
    outCtx.putImageData(outImgData, 0, 0);
}

removeBtn.addEventListener('click', async () => {
    if (!ortSession || !originalImage.src) return;

    removeBtn.disabled = true;
    resetBtn.disabled = true;
    statusEl.textContent = 'AI rasmni qayta ishlamoqda...';
    statusEl.classList.add('working');

    startProcessingPopup();

    // Pop-up oynani ekranga to'liq chizib olish uchun qisqa pauza
    await new Promise((resolve) => setTimeout(resolve, 60));

    try {
        const inputTensor = preprocessImage(originalImage);
        const feeds = {};
        const inputName = ortSession.inputNames[0];
        feeds[inputName] = inputTensor;

        const results = await ortSession.run(feeds);
        const outputName = ortSession.outputNames[0];
        const outputTensor = results[outputName];

        applyMaskToCanvas(originalImage, outputTensor);

        originalImage.hidden = true;
        resultCanvas.hidden = false;
        downloadBtn.hidden = false;

        statusEl.textContent = 'Orqa fon muvaffaqiyatli olib tashlandi ✓';
        statusEl.classList.remove('working');

        finishProcessingPopup();
    } catch (err) {
        console.error(err);
        hideProcessingPopup();
        statusEl.textContent = `Xatolik yuz berdi: ${err.message}`;
        statusEl.classList.remove('working');
        removeBtn.disabled = false;
    } finally {
        resetBtn.disabled = false;
    }
});

// =====================================
// DOWNLOAD RESULT PNG
// =====================================
downloadBtn.addEventListener('click', () => {
    const link = document.createElement('a');
    const baseName = selectedFile ? selectedFile.name.replace(/\.[^/.]+$/, '') : 'image';
    link.download = `${baseName}-no-bg.png`;
    link.href = resultCanvas.toDataURL('image/png');
    link.click();
});

// Start loading model on page load
initModel();
