import { labels } from "./detection.js";

export const onDevice = import.meta.env.MODE === "browser";
export const localInfo = {
  name: "ReCycleAI",
  engine: "On-device ONNX",
  class_names: labels,
  confidence_threshold: 0.3,
  live_size: 384,
  image_size: 640,
  live_fps: 32,
  checkpoint_exists: true,
};

let worker,
  sequence = 0;
const jobs = new Map();
function run(job, signal) {
  signal.throwIfAborted();
  if (!worker) {
    worker = new Worker(new URL("./inference.worker.js", import.meta.url), {
      type: "module",
    });
    worker.onmessage = ({ data: { id, error, result } }) => {
      const waiting = jobs.get(id);
      if (waiting)
        error ? waiting.reject(Error(error)) : waiting.resolve(result);
    };
    worker.onerror = () => {
      worker.terminate();
      worker = null;
      for (const waiting of jobs.values())
        waiting.reject(
          Error(
            "Model startup failed. Try a recent version of Edge, Chrome, Firefox or Safari.",
          ),
        );
    };
  }
  const id = ++sequence;
  const abort = () => jobs.get(id)?.reject(signal.reason);
  signal.addEventListener("abort", abort, { once: true });
  return new Promise((resolve, reject) => {
    jobs.set(id, { resolve, reject });
    worker.postMessage({ ...job, id });
  }).finally(() => {
    jobs.delete(id);
    signal.removeEventListener("abort", abort);
  });
}

export const warmup = (signal) => run({}, signal);

export async function infer(path, body, signal) {
  const url = new URL(path, location.origin);
  const live = url.pathname === "/api/frame";
  const fast = live && url.searchParams.get("fast") === "true";
  const threshold = Number(url.searchParams.get("confidence") || 0.3);
  const scan = (file) => run({ file, live, fast, threshold }, signal);
  if (live) return scan(body);
  if (body.has("file")) return scan(body.get("file"));
  const results = [];
  for (const file of body.getAll("files")) {
    signal.throwIfAborted();
    try {
      results.push({ ...(await scan(file)), ok: true, filename: file.name });
    } catch (e) {
      signal.throwIfAborted();
      results.push({ ok: false, filename: file.name, error: e.message });
    }
  }
  return { results };
}
