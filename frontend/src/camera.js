import { onDevice, infer, warmup } from "./device.js";
import { Tracker } from "./tracker.js";

export const api = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
export const label = (name) =>
  name === "plastic carry"
    ? "Plastic bag"
    : name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());

export async function post(path, body, signal) {
  if (onDevice) return infer(path, body, signal);
  const r = await fetch(api + path, { method: "POST", body, signal });
  const data = await r.json().catch(() => ({}));
  if (!r.ok || (data.count === undefined && !data.results)) {
    const error = new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Detection failed. Check the API connection.",
    );
    error.status = r.status;
    throw error;
  }
  return data;
}

export function draw(canvas, boxes) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 2;
  ctx.font = "bold 14px system-ui";
  for (const b of boxes) {
    ctx.strokeStyle = ctx.fillStyle = "#9df991";
    ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    const name = "#" + b.id + "  " + label(b.class_name);
    const w = ctx.measureText(name).width + 14;
    const x = Math.max(0, Math.min(canvas.width - w, b.x1));
    const y = Math.max(23, b.y1);
    ctx.fillRect(x, y - 23, w, 23);
    ctx.fillStyle = "#112419";
    ctx.fillText(name, x + 7, y - 7);
  }
}

// Keep a single request in flight. After a slow response sample the newest frame.
export function startFeed({
  video,
  overlay,
  fast,
  confidence,
  target,
  onFrame,
  onTick,
  onError,
  onStart,
}) {
  const controller = new AbortController();
  const { signal } = controller;
  const capture =
    typeof OffscreenCanvas !== "undefined" &&
    OffscreenCanvas.prototype.convertToBlob
      ? new OffscreenCanvas(1, 1)
      : document.createElement("canvas");
  const ctx = capture.getContext("2d", { alpha: false });
  let stream,
    timer,
    ticker,
    tracker,
    lastTime = -1,
    lastCheck = -Infinity,
    lastPaint = -Infinity,
    pending = null,
    sending = false,
    next = 0,
    measured = [];
  function stop() {
    controller.abort();
    clearInterval(ticker);
    clearTimeout(timer);
    pending = null;
    stream?.getTracks().forEach((t) => t.stop());
    if (video.srcObject === stream) video.srcObject = null;
  }
  function fail(e) {
    if (signal.aborted) return;
    stop();
    onError(
      e.name === "NotAllowedError"
        ? "Allow camera access in your browser and try again."
        : e.name === "NotFoundError"
          ? "No camera found."
          : e.message,
    );
  }
  async function sample() {
    if (signal.aborted) return;
    const now = performance.now();
    const frame =
      video.getVideoPlaybackQuality?.().totalVideoFrames || video.currentTime;
    if (video.readyState < 2 || frame === lastTime || now + 1 < next) {
      timer = setTimeout(run, Math.max(1, next - now));
      return;
    }
    lastTime = frame;
    // Keep the cadence anchored when a browser timer fires a few ms late.
    const period = 1000 / target;
    next = (now - next > period ? now : next) + period;
    const scale = Math.min(
      1,
      (fast ? 640 : 960) / Math.max(video.videoWidth, video.videoHeight),
    );
    const w = Math.round(video.videoWidth * scale),
      h = Math.round(video.videoHeight * scale);
    if (capture.width !== w || capture.height !== h) {
      pending = null;
      capture.width = overlay.width = w;
      capture.height = overlay.height = h;
      tracker.tracks = [];
    }
    ctx.drawImage(video, 0, 0, w, h);
    const jpeg = await (capture.convertToBlob
      ? capture.convertToBlob({ type: "image/jpeg", quality: 0.85 })
      : new Promise((resolve) => capture.toBlob(resolve, "image/jpeg", 0.85)));
    if (signal.aborted) return;
    if (!jpeg) throw new Error("Could not capture video.");
    // Keep just the latest encoded frame while the server is working.
    pending = { jpeg, w, h };
    timer = setTimeout(run, Math.max(0, next - performance.now()));
    if (!sending) drain();
  }
  async function send({ jpeg, w, h }) {
    const now = performance.now();
    // Recheck a new track at full resolution, at most once per second.
    const verify = fast && now - lastCheck >= 1000 && tracker.pending;
    if (verify) lastCheck = now;
    const data = await post(
      "/api/frame?fast=" + (fast && !verify) + "&confidence=" + confidence,
      jpeg,
      AbortSignal.any([signal, AbortSignal.timeout(15000)]),
    );
    if (signal.aborted || overlay.width !== w || overlay.height !== h) return;
    const done = performance.now();
    const boxes = tracker.update(data.detections, done, verify);
    draw(overlay, boxes);
    measured = measured.filter((t) => done - t < 2000);
    measured.push(done);
    const span = done - measured[0];
    const fps =
      span > 500 ? (((measured.length - 1) * 1000) / span).toFixed(1) : "–";
    // Paint boxes at inference speed. Avoid rebuilding the whole dashboard for each frame.
    if (done - lastPaint >= 120) {
      onFrame({ boxes, fps, ms: data.inference_ms, ...tracker.clock(done) });
      lastPaint = done;
    }
  }
  function run() {
    sample().catch(fail);
  }
  async function drain() {
    sending = true;
    try {
      while (pending && !signal.aborted) {
        const frame = pending;
        pending = null;
        await send(frame);
      }
    } catch (e) {
      if (e.status === 429 && !signal.aborted) {
        draw(overlay, []);
        onFrame({
          boxes: [],
          fps: 0,
          ms: null,
          ...tracker.clock(performance.now()),
        });
        await new Promise((resolve) => setTimeout(resolve, 500));
        pending = null;
      } else fail(e);
    } finally {
      sending = false;
    }
  }
  async function open() {
    if (!navigator.mediaDevices?.getUserMedia)
      throw new Error("Camera access requires HTTPS or localhost.");
    if (onDevice) {
      await warmup(AbortSignal.any([signal, AbortSignal.timeout(120000)]));
      if (signal.aborted) return;
    }
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: target },
      },
    });
    if (signal.aborted) return stop();
    stream.getVideoTracks()[0].onended = () =>
      fail(new Error("Camera disconnected."));
    video.srcObject = stream;
    await video.play();
    if (signal.aborted) return;
    tracker = new Tracker(performance.now());
    ticker = setInterval(() => onTick(tracker.clock(performance.now())), 250);
    onStart();
    run();
  }
  open().catch(fail);
  return stop;
}
