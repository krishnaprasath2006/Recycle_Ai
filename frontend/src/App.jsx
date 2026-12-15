import { onDevice, localInfo } from "./device.js";
import { useEffect, useState, useRef } from "react";
import {
  Recycle,
  Image as Photo,
  Video,
  Upload,
  Download,
  ScanLine,
  SlidersHorizontal,
  Scan,
  Activity,
  Square,
  Timer,
  Boxes,
  X,
  AlertCircle,
  CircleCheck,
  LoaderCircle,
  ArrowUpRight,
} from "lucide-react";
import { api, startFeed, post, label } from "./camera";

const empty = {
  boxes: [],
  fps: "–",
  ms: null,
  minute: 1,
  seconds: 60,
  total: 0,
  counts: {},
  history: [],
};
const sum = (counts) => Object.values(counts).reduce((a, b) => a + b, 0);
const entries = (counts) => Object.entries(counts).sort((a, b) => b[1] - a[1]);
const describe = (counts) =>
  entries(counts)
    .map(([k, n]) => label(k) + " × " + n)
    .join(" · ");

function Scanner() {
  return (
    <svg className="scanner" viewBox="0 0 220 174" aria-hidden="true">
      <defs>
        <linearGradient id="body">
          <stop stopColor="#9df79a" stopOpacity=".03" />
          <stop offset=".3" stopColor="#acff9e" stopOpacity=".38" />
          <stop offset=".65" stopColor="#81de97" stopOpacity=".06" />
          <stop offset="1" stopColor="#acff9e" stopOpacity=".3" />
        </linearGradient>
        <linearGradient id="beam">
          <stop stopColor="#baff9c" stopOpacity="0" />
          <stop offset=".5" stopColor="#caffab" />
          <stop offset="1" stopColor="#baff9c" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path
        d="M56 35V20h15m78 0h15v15m0 105v15h-15m-78 0H56v-15"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
      />
      <g
        transform="rotate(23 110 87)"
        stroke="currentColor"
        strokeLinejoin="round"
        fill="url(#body)"
      >
        <rect x="99" y="20" width="22" height="12" rx="3" fill="#91de8d" />
        <path d="M100 32h20v10q0 5 8 11t8 14v16l-3 6 3 6v8l-3 5 3 5v8l-3 5 3 5v9q-1 10-13 10H97q-12 0-13-10v-9l3-5-3-5v-8l3-5-3-5v-8l3-6-3-6V67q0-8 8-14t8-11z" />
        <path
          d="M97 37h26M85 65q25 7 50 0M85 80q25 7 50 0M87 89q23 6 46 0m-46 19q23 6 46 0m-46 18q23 6 46 0m-47 13q24 6 48 0"
          opacity=".8"
          fill="none"
        />
        <path
          d="M105 45Q93 60 93 64v16m0 16v6m0 12v6m0 12v6"
          fill="none"
          strokeWidth="3"
          opacity=".7"
        />
      </g>
      <path
        d="M0 85h220"
        stroke="url(#beam)"
        strokeWidth="2"
        style={{ filter: "drop-shadow(0 0 5px #9af191)" }}
      />
    </svg>
  );
}

function List({ counts, message }) {
  return Object.keys(counts).length ? (
    <ul>
      {entries(counts).map(([k, n]) => (
        <li key={k}>
          <span>{label(k)}</span>
          <b>{n}</b>
        </li>
      ))}
    </ul>
  ) : (
    <div className="empty">
      <Boxes size={29} strokeWidth={1.4} />
      {message}
    </div>
  );
}

function Camera({ model, threshold }) {
  const video = useRef(null),
    overlay = useRef(null),
    stop = useRef(null);
  const [status, setStatus] = useState("idle"),
    [error, setError] = useState("");
  const [fast, setFast] = useState(true),
    [stats, setStats] = useState(empty);
  const active = status === "active",
    running = active || status === "starting";
  function end() {
    stop.current?.();
    setStatus("stopped");
    setStats((s) => ({ ...s, boxes: [], fps: "–", ms: null }));
  }
  useEffect(() => {
    const hide = () => {
      if (document.hidden && stop.current) end();
    };
    document.addEventListener("visibilitychange", hide);
    window.addEventListener("pagehide", end);
    return () => {
      stop.current?.();
      document.removeEventListener("visibilitychange", hide);
      window.removeEventListener("pagehide", end);
    };
  }, []);
  function start() {
    setStatus("starting");
    setError("");
    setStats(empty);
    stop.current = startFeed({
      video: video.current,
      overlay: overlay.current,
      fast,
      confidence: threshold,
      target: model?.live_fps || 32,
      onStart: () => setStatus("active"),
      onError: (e) => {
        end();
        setError(e);
      },
      onFrame: setStats,
      onTick: (data) => setStats((s) => ({ ...s, ...data })),
    });
  }
  const visible = {};
  for (const box of stats.boxes)
    visible[box.class_name] = (visible[box.class_name] || 0) + 1;
  return (
    <div className="layout">
      <section>
        <div className="bar">
          <strong>
            <Video /> Camera feed
          </strong>
          <select
            aria-label="Camera mode"
            value={fast ? "fast" : "detail"}
            disabled={running}
            onChange={(e) => setFast(e.target.value === "fast")}
          >
            <option value="fast">Fast · {model?.live_size || 384}px</option>
            <option value="detail">
              Detail · {model?.image_size || 640}px
            </option>
          </select>
        </div>
        <div className="stage">
          <div className="feed" hidden={!active}>
            <video muted playsInline ref={video} />
            <canvas ref={overlay} />
          </div>
          {!active && (
            <>
              <div className="lens">
                <Video size={40} />
              </div>
              <h2>
                {status === "starting"
                  ? onDevice
                    ? "Preparing models and camera…"
                    : "Connecting to camera…"
                  : status === "stopped"
                    ? "Camera stopped"
                    : "Ready to track"}
              </h2>
              <p>Keep the camera steady and move items through the frame.</p>
              <p>
                {onDevice
                  ? "Video stays on your device. Models download on first use."
                  : "Frames go to the detection server for analysis."}
              </p>
            </>
          )}
          {active && (
            <span className="live">
              <i /> LIVE
            </span>
          )}
        </div>
        {error && <ErrorText text={error} />}
        <div className="bar controls">
          <span className="mono">
            {stats.fps} FPS &nbsp; / &nbsp;{" "}
            {stats.ms == null ? "–" : Math.round(stats.ms)} ms
          </span>
          <button
            className={running ? "secondary" : "primary"}
            onClick={running ? end : start}
          >
            {running ? (
              <>
                <Square />
                Stop camera
              </>
            ) : (
              <>
                <Video />
                Start camera
              </>
            )}
          </button>
        </div>
      </section>
      <aside>
        <div className="bar">
          <strong>
            <Activity /> Live counts
          </strong>
          <span className="mono">
            MIN {String(stats.minute).padStart(2, "0")}
          </span>
        </div>
        <div className="metrics">
          <div>
            <b>{stats.boxes.length}</b>Visible
          </div>
          <div>
            <b>{sum(stats.counts)}</b>This min
          </div>
          <div>
            <b>{stats.total}</b>Session
          </div>
        </div>
        <h3>In frame</h3>
        <List counts={visible} message="Waiting for confirmed tracks" />
        <h3>
          New this minute{" "}
          <span>
            <Timer />
            {stats.seconds}s
          </span>
        </h3>
        <div className="timer">
          <div style={{ width: (stats.seconds / 60) * 100 + "%" }} />
        </div>
        <p className="explain">
          {describe(stats.counts) || "No new objects yet."}
        </p>
        {stats.history.length > 0 && (
          <details open>
            <summary>Previous minutes</summary>
            <div className="history">
              {stats.history.map((r) => (
                <p key={r.minute}>
                  Min {r.minute} · {sum(r.counts)} objects
                  <br />
                  {describe(r.counts)}
                </p>
              ))}
            </div>
          </details>
        )}
        <p className="hint">
          Each track counts once after two sightings. An item that leaves and
          returns may count again. Starting a new session resets the totals.
        </p>
      </aside>
    </div>
  );
}

const ErrorText = ({ text }) => (
  <div role="alert">
    <AlertCircle />
    {text}
  </div>
);
function Photos({ threshold }) {
  const input = useRef(null),
    controller = useRef(null);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [drag, setDrag] = useState(false);
  const [rows, setRows] = useState([]),
    [index, setIndex] = useState(0);
  const row = rows[index];
  useEffect(() => () => controller.current?.abort(), []);
  async function scan(list) {
    const files = Array.from(list);
    if (!files.length || busy) return;
    setError("");
    if (
      files.length > 10 ||
      files.some((f) => f.size > 15 * 1024 ** 2) ||
      files.reduce((n, f) => n + f.size, 0) > 31 * 1024 ** 2
    ) {
      setError("Choose up to 10 photos, 15 MB each and 31 MB total.");
      return;
    }
    setRows([]);
    setIndex(0);
    setBusy(true);
    const batch = files.length > 1;
    const body = new FormData();
    files.forEach((file) => body.append(batch ? "files" : "file", file));
    controller.current = new AbortController();
    try {
      const data = await post(
        "/api/detect" + (batch ? "/batch" : "") + "?confidence=" + threshold,
        body,
        AbortSignal.any([
          controller.current.signal,
          AbortSignal.timeout(90000),
        ]),
      );
      setRows(
        batch ? data.results : [{ ...data, ok: true, filename: files[0].name }],
      );
    } catch (e) {
      if (e.name !== "AbortError") setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="layout">
      <section
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          scan(e.dataTransfer.files);
        }}
      >
        <div className="bar">
          <strong>
            <ScanLine /> Image scanner
          </strong>
          {row ? (
            <button
              onClick={() => {
                setRows([]);
                setError("");
              }}
            >
              <X />
              Clear
            </button>
          ) : (
            <span className="mono">{busy ? "ANALYZING" : "PHOTO MODE"}</span>
          )}
        </div>
        <input
          ref={input}
          type="file"
          aria-label="Select images"
          hidden
          multiple
          accept="image/jpeg,image/png,image/webp"
          onChange={(e) => {
            scan(e.target.files);
            e.target.value = "";
          }}
        />
        <div className={"stage " + (drag ? "drag" : "")}>
          {busy ? (
            <>
              <LoaderCircle className="spin" size={34} />
              <h2>Analyzing images…</h2>
              {onDevice && (
                <p>
                  First use downloads the models. Your photos stay on your
                  device.
                </p>
              )}
              <button onClick={() => controller.current.abort()}>Cancel</button>
            </>
          ) : row ? (
            row.ok ? (
              <img
                src={row.annotated_image}
                alt={"Detections in " + row.filename}
              />
            ) : (
              <ErrorText text={row.error} />
            )
          ) : (
            <>
              <Scanner />
              <h2>{drag ? "Drop to analyze" : "Drop your images here"}</h2>
              <p>JPG, PNG or WebP · Up to 15 MB each</p>
              <button className="primary" onClick={() => input.current.click()}>
                <Upload />
                Choose images
              </button>
              {onDevice && (
                <button
                  className="sample"
                  onClick={async () => {
                    try {
                      const r = await fetch("/coffee.png");
                      if (!r.ok) throw Error();
                      await scan([
                        new File(
                          [await r.blob()],
                          "Coffee cup · Rachel Michetti (CC0).png",
                          { type: "image/png" },
                        ),
                      ]);
                    } catch {
                      setError("Could not load the sample image.");
                    }
                  }}
                >
                  Try a sample photo
                </button>
              )}
            </>
          )}
        </div>
        {error && <ErrorText text={error} />}
        {rows.length > 1 && (
          <div className="pages">
            {rows.map((r, i) => (
              <button
                key={i}
                title={r.filename}
                aria-pressed={index === i}
                onClick={() => setIndex(i)}
              >
                {i + 1} · {r.ok ? r.count + " found" : "Error"}
              </button>
            ))}
          </div>
        )}
        <div className="bar controls">
          {row ? (
            <>
              <button onClick={() => input.current.click()}>
                <Upload />
                New scan
              </button>
              {row.ok && (
                <a
                  download={"recycle-" + (index + 1) + ".jpg"}
                  href={row.annotated_image}
                >
                  <Download />
                  Save image
                </a>
              )}
            </>
          ) : (
            <>
              <span>
                <CircleCheck />
                Automatic detection
              </span>
              <span>Up to 10 images</span>
            </>
          )}
        </div>
      </section>
      <aside>
        <div className="bar">
          <strong>
            <Scan /> Detection results
          </strong>
          {row?.ok && (
            <span className="mono">{Math.round(row.inference_ms)} ms</span>
          )}
        </div>
        <div className="metrics">
          <div>
            <b>{row?.count ?? 0}</b>Objects
          </div>
          <div>
            <b>{Object.keys(row?.counts || {}).length}</b>Categories
          </div>
        </div>
        <h3>Category breakdown</h3>
        <List
          counts={row?.counts || {}}
          message={
            row?.ok
              ? "No objects above the threshold."
              : "Your results will appear here"
          }
        />
        {row?.ok && (
          <details>
            <summary>Confidence by object</summary>
            <ul>
              {row.detections.map((d, i) => (
                <li key={i}>
                  {label(d.class_name)}
                  <b>{Math.round(100 * d.confidence)}%</b>
                </li>
              ))}
            </ul>
          </details>
        )}
        <p className="hint">
          {row?.filename ||
            "For best results, use a well-lit photo with space between items."}
        </p>
      </aside>
    </div>
  );
}

export default function App() {
  const [camera, setCamera] = useState(false),
    [model, setModel] = useState(null),
    [threshold, setThreshold] = useState(0.3),
    [settings, setSettings] = useState(false);
  useEffect(() => {
    if (onDevice) {
      setModel(localInfo);
      return;
    }
    const c = new AbortController();
    fetch(api + "/api/model", { signal: c.signal })
      .then((r) => r.json())
      .then((d) => {
        setModel(d.active);
        setThreshold(d.active.confidence_threshold);
      })
      .catch(() => {
        if (!c.signal.aborted) setModel({});
      });
    return () => c.abort();
  }, []);
  return (
    <>
      <header>
        <div>
          <div className="logo">
            <Recycle />
            ReCycle<span>AI</span>
          </div>
          <span className="status">
            <i className={model?.checkpoint_exists ? "" : "offline"} />
            {!model
              ? "Connecting"
              : model.checkpoint_exists
                ? onDevice
                  ? "On-device detection"
                  : "System ready"
                : "Check API"}
          </span>
        </div>
      </header>
      <main>
        <div className="heading">
          <div>
            <h1>Waste detection</h1>
            <p>
              {onDevice
                ? "Analyze photos and live video privately on your device."
                : "Identify and count waste in photos or a live camera feed."}
            </p>
          </div>
          <button
            className="settings"
            aria-expanded={settings}
            onClick={() => setSettings(!settings)}
          >
            <SlidersHorizontal />
            Confidence {Math.round(threshold * 100)}%
          </button>
        </div>
        {settings && (
          <div className="options">
            <label>
              Minimum confidence{" "}
              <input
                aria-label="Minimum confidence"
                type="range"
                min=".1"
                max=".9"
                step=".05"
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
            </label>
            Applies to the next scan or camera session. Lower values can add
            false detections.
          </div>
        )}
        <nav>
          {["Image upload", "Live camera"].map((text, i) => (
            <button
              key={text}
              aria-pressed={camera === !!i}
              onClick={() => setCamera(!!i)}
            >
              {i ? <Video /> : <Photo />}
              {text}
            </button>
          ))}
        </nav>
        {camera ? (
          <Camera threshold={threshold} model={model} />
        ) : (
          <Photos threshold={threshold} />
        )}
        <footer>
          <span>
            {model?.name || "ReCycleAI"} · {model?.engine || "YOLO11"}
            {onDevice && (
              <a
                href="https://github.com/krishnaprasath2006/Recycle_Ai/tree/vercel-live"
                target="_blank"
                rel="noreferrer"
              >
                Source
              </a>
            )}
          </span>
          <details>
            <summary>
              Supported labels <ArrowUpRight />
            </summary>
            <p>
              {model?.class_names?.map(label).join(" · ") ||
                "Connect to the API to view labels."}
            </p>
            <p>
              Fast mode uses the primary model. Detail mode adds material and
              available shape predictions. A detected object may still be
              reusable.
            </p>
          </details>
        </footer>
      </main>
    </>
  );
}
