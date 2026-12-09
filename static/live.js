'use strict';

const screenButton = document.getElementById('startScreen');
const cameraButton = document.getElementById('startCamera');
const stopButton = document.getElementById('stopLive');
const floatButton = document.getElementById('popOut');
const fullscreenButton = document.getElementById('fullScreen');
const stage = document.getElementById('stage');
const source = document.getElementById('captureSource');
const preview = document.getElementById('stereoCanvas');
const statusText = document.getElementById('liveStatus');
const fpsCounter = document.getElementById('liveFpsCounter');
const prediction = document.getElementById('livePrediction');
const size = document.getElementById('liveSize');
const quality = document.getElementById('liveQuality');
const fpsLimit = document.getElementById('liveFps');
const depth = document.getElementById('liveDepth');
const cropMode = document.getElementById('liveCrop');
const rotationMode = document.getElementById('liveRotation');
const capture = document.createElement('canvas');
const captureContext = capture.getContext('2d', {alpha: false});
const previewContext = preview.getContext('2d', {alpha: false});
const mediaDevices = navigator.mediaDevices;
const pictureInPicture = window.documentPictureInPicture;
let session = null;

function setControls() {
    screenButton.disabled = Boolean(session) || !mediaDevices?.getDisplayMedia;
    cameraButton.disabled = Boolean(session) || !mediaDevices?.getUserMedia;
    stopButton.disabled = !session;
    floatButton.disabled = !session?.stream || Boolean(pictureInPicture?.window);
    fullscreenButton.disabled = !session?.stream || Boolean(pictureInPicture?.window);
}

function stopCapture(message = 'Capture stopped.') {
    const current = session;
    session = null;
    current?.controller.abort();
    clearInterval(current?.fpsTimer);
    fpsCounter.textContent = '0.0 FPS';
    current?.stream?.getTracks().forEach(track => track.stop());
    source.srcObject = null;
    pictureInPicture?.window?.close();
    previewContext.clearRect(0, 0, preview.width, preview.height);
    statusText.textContent = message;
    setControls();
}

async function startCapture(kind) {
    if (session) return;
    const current = {controller: new AbortController(), stream: null};
    session = current;
    setControls();
    statusText.textContent = kind === 'screen' ? 'Choose what to share…' : 'Waiting for camera permission…';

    try {
        const video = {
            width: {ideal: 1280, max: 1280},
            height: {ideal: 720, max: 1280},
            frameRate: {ideal: Number(fpsLimit.value), max: 30},
        };
        const stream = kind === 'screen'
            ? await mediaDevices.getDisplayMedia({video, audio: false, selfBrowserSurface: 'exclude'})
            : await mediaDevices.getUserMedia({video, audio: false});
        if (session !== current) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }
        current.stream = stream;
        stream.getVideoTracks()[0].addEventListener('ended', () => {
            if (session === current) stopCapture('The shared source ended.');
        }, {once: true});
        source.srcObject = stream;
        await source.play();
        if (session !== current) return;

        setControls();
        statusText.textContent = 'Rendering the first frame…';
        current.framesDisplayed = [];
        current.measurementStart = performance.now();
        current.fpsTimer = setInterval(() => updateFpsCounter(current, performance.now()), 500);
        await renderLive(current);
    } catch (error) {
        if (session === current) {
            const message = error.name === 'NotAllowedError' ? 'Capture permission was not granted.' : error.message;
            stopCapture(message);
        }
    }
}

// Video-frame callbacks avoid copying the same source frame twice. The timeout
// lets the loop check capture progress even when presentation callbacks stall.
function waitForSourceFrame() {
    return new Promise(resolve => {
        const timer = setTimeout(() => {
            if (callback !== undefined) source.cancelVideoFrameCallback(callback);
            resolve();
        }, 50);
        const callback = source.requestVideoFrameCallback?.(() => {
            clearTimeout(timer);
            resolve();
        });
    });
}

function captureJpeg() {
    const sourceWidth = source.videoWidth;
    const sourceHeight = source.videoHeight;
    const square = cropMode.value === 'square';
    const shortSide = Math.min(sourceWidth, sourceHeight);
    const cropWidth = square ? shortSide : sourceWidth;
    const cropHeight = square ? shortSide : sourceHeight;
    const left = (sourceWidth - cropWidth) / 2;
    const top = (sourceHeight - cropHeight) / 2;
    // Keep the source's sampling scale so cropping actually reduces the frame sent to SHARP.
    const scale = Math.min(1, Number(size.value) / Math.max(sourceWidth, sourceHeight));
    const width = Math.max(2, Math.round(cropWidth * scale));
    const height = Math.max(2, Math.round(cropHeight * scale));
    const rotation = Number(rotationMode.value);
    const quarterTurn = Math.abs(rotation) === 90;
    const canvasWidth = quarterTurn ? height : width;
    const canvasHeight = quarterTurn ? width : height;
    if (capture.width !== canvasWidth || capture.height !== canvasHeight) {
        capture.width = canvasWidth;
        capture.height = canvasHeight;
    }

    captureContext.save();
    captureContext.translate(canvasWidth / 2, canvasHeight / 2);
    captureContext.rotate(rotation * Math.PI / 180);
    captureContext.drawImage(source, left, top, cropWidth, cropHeight, -width / 2, -height / 2, width, height);
    captureContext.restore();
    return new Promise(resolve => capture.toBlob(resolve, 'image/jpeg', quality.value === 'detail' ? 0.94 : 0.85));
}

function updateFpsCounter(current, now) {
    if (session !== current) return;
    const windowMs = 2000;
    while (current.framesDisplayed.length && current.framesDisplayed[0] <= now - windowMs) {
        current.framesDisplayed.shift();
    }
    const elapsed = Math.max(500, Math.min(windowMs, now - current.measurementStart));
    const fps = current.framesDisplayed.length * 1000 / elapsed;
    fpsCounter.textContent = fps.toFixed(1) + ' FPS';
}

async function renderLive(current) {
    let previousFrameTime = -1;
    let lastRequest = -Infinity;
    let lastStatus = -Infinity;
    while (session === current) {
        const interval = 1000 / Number(fpsLimit.value);
        const delay = lastRequest + interval - performance.now();
        if (delay > 0) {
            await new Promise(resolve => setTimeout(resolve, delay));
            continue;
        }
        if (source.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || source.currentTime === previousFrameTime) {
            await waitForSourceFrame();
            continue;
        }

        // Wait for this result before capturing again. Slow GPU inference
        // discards intermediate source frames instead of building a queue.
        lastRequest = performance.now();
        previousFrameTime = source.currentTime;
        const frame = await captureJpeg();
        if (session !== current) return;
        if (!frame) throw new Error('Could not capture a frame.');

        const settings = new URLSearchParams({
            prediction_mode: prediction.value,
            quality: quality.value,
            depth_strength: String(depth.valueAsNumber / 100),
        });
        const response = await fetch('/api/live/frame?' + settings, {
            method: 'POST',
            body: frame,
            headers: {'Content-Type': 'image/jpeg'},
            signal: current.controller.signal,
        });
        if (response.status === 429) {
            statusText.textContent = 'GPU busy. Waiting for the current render…';
            await new Promise(resolve => setTimeout(resolve, 250));
            continue;
        }
        if (!response.ok) {
            const data = await response.json().catch(() => null);
            throw new Error(data?.error || 'Live rendering failed (HTTP ' + response.status + ').');
        }
        const bitmap = await createImageBitmap(await response.blob());
        try {
            if (session !== current) return;
            if (preview.width !== bitmap.width || preview.height !== bitmap.height) {
                preview.width = bitmap.width;
                preview.height = bitmap.height;
            }
            previewContext.drawImage(bitmap, 0, 0);
        } finally {
            bitmap.close();
        }

        const displayed = performance.now();
        current.framesDisplayed.push(displayed);
        if (displayed - lastStatus > 650) {
            statusText.textContent = Math.round(displayed - lastRequest) + ' ms per frame';
            lastStatus = displayed;
        }
    }
}

screenButton.addEventListener('click', () => startCapture('screen'));
cameraButton.addEventListener('click', () => startCapture('camera'));
stopButton.addEventListener('click', () => stopCapture());
fpsLimit.addEventListener('change', () => {
    const track = session?.stream?.getVideoTracks()[0];
    if (track) {
        const frameRate = {ideal: Number(fpsLimit.value), max: 30};
        track.applyConstraints({...track.getConstraints(), frameRate}).catch(() => {
            // Browser pacing still enforces the selected render limit.
        });
    }
});
fullscreenButton.addEventListener('click', async () => {
    try {
        await stage.requestFullscreen();
    } catch (error) {
        statusText.textContent = error.message;
    }
});
depth.addEventListener('input', () => {
    const label = depth.value + '%';
    document.getElementById('liveDepthValue').value = label;
    depth.setAttribute('aria-valuetext', label);
});

floatButton.hidden = !pictureInPicture;
floatButton.addEventListener('click', async () => {
    try {
        const current = session;
        const pip = await pictureInPicture.requestWindow({width: 720, height: 280});
        if (!current || session !== current) {
            pip.close();
            return;
        }
        Object.assign(pip.document.body.style, {margin: '0', background: 'black', height: '100vh'});
        Object.assign(preview.style, {width: '100%', height: '100%', objectFit: 'contain', display: 'block'});
        pip.document.body.append(preview, fpsCounter);
        pip.addEventListener('pagehide', () => {
            stage.append(preview, fpsCounter);
            preview.removeAttribute('style');
            setControls();
        }, {once: true});
        setControls();
    } catch (error) {
        statusText.textContent = error.message;
    }
});

window.addEventListener('pagehide', () => stopCapture());
setControls();
if (!window.isSecureContext) {
    statusText.textContent = 'This LAN address needs trusted HTTPS to enable camera and screen sharing.';
} else if (!mediaDevices?.getDisplayMedia) {
    statusText.textContent = mediaDevices?.getUserMedia
        ? 'Screen sharing is unavailable in this browser. Camera capture is available.'
        : 'This browser does not support camera or screen capture.';
}
