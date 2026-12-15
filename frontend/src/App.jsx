import { useState, useRef, useEffect, useCallback } from 'react';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';
const DETECTION_INTERVAL_MS = 1000; // ~1 detection per second (CPU-friendly)
const CAPTURE_WIDTH = 640;
const CAPTURE_HEIGHT = 480;

export default function App() {
  /* ---------- Image upload state (existing) ---------- */
  const [file, setFile] = useState(null);
  const [files, setFiles] = useState([]);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [batchResults, setBatchResults] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState('upload'); // 'upload' | 'camera'

  /* ---------- Model info ---------- */
  const [modelInfo, setModelInfo] = useState(null);

  /* ---------- Live camera state (new) ---------- */
  const videoRef = useRef(null);
  const captureCanvasRef = useRef(null); // hidden canvas for frame capture
  const overlayRef = useRef(null); // visible overlay for bounding boxes
  const streamRef = useRef(null);
  const captureWidthRef = useRef(CAPTURE_WIDTH);
  const captureHeightRef = useRef(CAPTURE_HEIGHT);
  const loopRef = useRef(false);
  const abortControllerRef = useRef(null);

  const [isCameraOn, setIsCameraOn] = useState(false);
  const [isDetectionOn, setIsDetectionOn] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [cameraStatus, setCameraStatus] = useState('disconnected'); // disconnected | requesting-permission | initializing | active | permission-denied | unavailable | error
  const [detectionStatus, setDetectionStatus] = useState('idle'); // idle | starting | running | paused | error
  const [detections, setDetections] = useState([]);
  const [detectionBusy, setDetectionBusy] = useState(false);
  const [objectCount, setObjectCount] = useState(0);
  const [lastInferenceAt, setLastInferenceAt] = useState(null);
  const [inferenceDuration, setInferenceDuration] = useState(null);

  /* ---------- Model info ---------- */
  useEffect(() => {
    let cancelled = false;
    async function loadModel() {
      try {
        const res = await fetch(`${API_BASE}/api/model`);
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled) setModelInfo(data);
      } catch {
        // ignore - health pill will show connection issues
      }
    }
    loadModel();
    return () => { cancelled = true; };
  }, []);

  const activeModel = modelInfo?.active || null;
  const activeModelLabel = activeModel
    ? `${activeModel.name} - ${activeModel.num_classes}-Class Waste Detection`
    : 'ReCycleAI - Waste Detection';
  const activeClassNames = activeModel?.class_names || [];

  /* ---------- Image upload functions (existing) ---------- */
  function chooseFile(event) {
    const selected = Array.from(event.target.files || []);
    setFiles(selected);
    setFile(selected[0] || null);
    setResult(null);
    setBatchResults(null);
    setError('');
    setPreview(selected[0] ? URL.createObjectURL(selected[0]) : '');
  }

  async function detectUpload() {
    if (files.length === 0 && !file) return;
    setBusy(true);
    setError('');
    setResult(null);
    setBatchResults(null);
    try {
      if (files.length > 1) {
        const body = new FormData();
        files.forEach((f) => body.append('files', f));
        const response = await fetch(`${API_BASE}/api/detect/batch`, { method: 'POST', body });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Batch detection request failed.');
        setBatchResults(data);
      } else {
        const single = files[0] || file;
        const body = new FormData();
        body.append('file', single);
        const response = await fetch(`${API_BASE}/api/detect`, { method: 'POST', body });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Detection request failed.');
        setResult(data);
      }
    } catch (err) {
      setError(err.message || 'Could not connect to the ReCycleAI API.');
    } finally {
      setBusy(false);
    }
  }

  /* ---------- Live camera functions (new) ---------- */

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  // Resize overlay canvas to match the displayed video box exactly
  const resizeOverlay = useCallback(() => {
    const video = videoRef.current;
    const overlay = overlayRef.current;
    if (!video || !overlay) return;
    const rect = video.getBoundingClientRect();
    const displayW = Math.max(rect.width, 1);
    const displayH = Math.max(rect.height, 1);
    overlay.width = displayW;
    overlay.height = displayH;
    drawBoxes(detections);
  }, [detections]);

  useEffect(() => {
    window.addEventListener('resize', resizeOverlay);
    return () => window.removeEventListener('resize', resizeOverlay);
  }, [resizeOverlay]);

  async function startCamera() {
    setCameraError('');
    setCameraStatus('requesting-permission');

    // Try multiple constraint sets as fallback.
    // Desktop systems typically only have a user-facing webcam;
    // 'environment' (rear camera) often does not exist.
    const constraintSets = [
      {
        video: {
          width: { ideal: CAPTURE_WIDTH },
          height: { ideal: CAPTURE_HEIGHT },
          facingMode: 'environment',
        },
        audio: false,
      },
      {
        video: {
          width: { ideal: CAPTURE_WIDTH },
          height: { ideal: CAPTURE_HEIGHT },
          facingMode: 'user',
        },
        audio: false,
      },
      {
        video: {
          width: { ideal: CAPTURE_WIDTH },
          height: { ideal: CAPTURE_HEIGHT },
        },
        audio: false,
      },
      {
        video: true,
        audio: false,
      },
    ];

    let lastError = null;

    for (const constraints of constraintSets) {
      try {
        setCameraStatus('initializing');
        const stream = await navigator.mediaDevices.getUserMedia(constraints);

        streamRef.current = stream;
        const video = videoRef.current;
        if (!video) throw new Error('Video element not found.');

        video.srcObject = stream;

        // Explicitly play the video — autoplay attribute alone is unreliable
        // after dynamic srcObject assignment.
        await video.play();

        await new Promise((resolve, reject) => {
          if (video.readyState >= 2) {
            resolve();
            return;
          }
          video.onloadedmetadata = () => resolve();
          video.onerror = () => reject(new Error('Failed to load video stream.'));
        });

        captureWidthRef.current = video.videoWidth > 0 ? video.videoWidth : CAPTURE_WIDTH;
        captureHeightRef.current = video.videoHeight > 0 ? video.videoHeight : CAPTURE_HEIGHT;

        resizeOverlay();
        setIsCameraOn(true);
        setCameraStatus('active');
        setIsDetectionOn(false);
        setDetectionStatus('idle');
        return; // Success — exit the retry loop.
      } catch (err) {
        lastError = err;
        // Continue to the next constraint set.
        if (err.name === 'NotAllowedError') {
          setCameraStatus('permission-denied');
          setCameraError('Camera permission denied. Please allow camera access and try again.');
          break; // Don't retry other constraints if permission was denied.
        }
      }
    }

    // All constraint sets failed.
    setCameraStatus('error');
    setDetectionStatus('error');
    if (lastError) {
      if (lastError.name === 'NotFoundError') {
        setCameraError('No camera found on this device.');
      } else if (lastError.name === 'NotReadableError') {
        setCameraError('Camera is already in use by another application.');
      } else if (lastError.name === 'NotSupportedError' || lastError.name === 'TypeError') {
        setCameraError('Camera access is not supported in this browser.');
      } else {
        setCameraError(`Unable to start camera: ${lastError.message}`);
      }
    }
  }

  function stopCamera() {
    setIsDetectionOn(false);
    setIsCameraOn(false);
    loopRef.current = false;

    // Abort any in-flight request
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    const video = videoRef.current;
    if (video) {
      video.pause();
      video.srcObject = null;
    }

    setCameraStatus('disconnected');
    setDetectionStatus('idle');
    setDetections([]);
    setObjectCount(0);
    setLastInferenceAt(null);
    setInferenceDuration(null);
    setCameraError('');
    clearOverlay();
  }

  function clearOverlay() {
    const overlay = overlayRef.current;
    if (!overlay) return;
    const ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, overlay.width || 0, overlay.height || 0);
  }

  function toggleDetection() {
    if (!isCameraOn) return;
    setIsDetectionOn((prev) => !prev);
  }

  function drawBoxes(dets) {
    const overlay = overlayRef.current;
    const video = videoRef.current;
    if (!overlay || !video) return;

    const rect = video.getBoundingClientRect();
    const displayW = Math.max(rect.width, 1);
    const displayH = Math.max(rect.height, 1);
    overlay.width = displayW;
    overlay.height = displayH;

    const ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, displayW, displayH);

    const scaleX = displayW / captureWidthRef.current;
    const scaleY = displayH / captureHeightRef.current;

    const colors = [
      '#22D3EE', '#8B5CF6', '#10B981', '#F59E0B', '#F43F5E',
      '#38BDF8', '#A78BFA', '#34D399', '#FBBF24', '#FB7185',
    ];

    ctx.lineWidth = 3;
    ctx.font = 'bold 13px Inter, sans-serif';
    ctx.textBaseline = 'top';

    dets.forEach((d, i) => {
      const color = colors[i % colors.length];
      const x1 = d.x1 * scaleX;
      const y1 = d.y1 * scaleY;
      const x2 = d.x2 * scaleX;
      const y2 = d.y2 * scaleY;
      const w = x2 - x1;
      const h = y2 - y1;

      ctx.strokeStyle = color;
      ctx.strokeRect(x1, y1, w, h);

      const label = `${d.class_name} ${(d.confidence * 100).toFixed(0)}%`;
      const metrics = ctx.measureText(label);
      const labelHeight = 20;
      const labelX = x1;
      const labelY = Math.max(4, y1 - labelHeight - 4);

      ctx.fillStyle = color;
      ctx.fillRect(labelX, labelY, metrics.width + 10, labelHeight);
      ctx.fillStyle = '#0B1020';
      ctx.fillText(label, labelX + 5, labelY + 3);
      ctx.strokeStyle = color;
    });
  }

  const detectionLoop = useCallback(async () => {
    if (!isCameraOn || !isDetectionOn || detectionBusy || loopRef.current !== true) {
      return;
    }

    const video = videoRef.current;
    const canvas = captureCanvasRef.current;

    if (!video || !canvas) {
      setDetectionStatus('error');
      setIsDetectionOn(false);
      setCameraError('Camera or capture canvas not ready.');
      return;
    }

    if (video.readyState < 2) {
      setTimeout(detectionLoop, 300);
      return;
    }

    setDetectionBusy(true);
    setDetectionStatus('running');

    const startTime = performance.now();

    try {
      const ctx = canvas.getContext('2d');
      canvas.width = captureWidthRef.current;
      canvas.height = captureHeightRef.current;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise((resolve) => {
        canvas.toBlob(resolve, 'image/jpeg', 0.8);
      });

      if (!blob) {
        throw new Error('Failed to capture frame from camera.');
      }

      const formData = new FormData();
      formData.append('file', blob, 'frame.jpg');

      const controller = new AbortController();
      abortControllerRef.current = controller;
      const timeoutId = setTimeout(() => controller.abort(), 15000);

      const response = await fetch(`${API_BASE}/api/detect`, {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });
      clearTimeout(timeoutId);
      abortControllerRef.current = null;

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || 'Detection request failed.');
      }

      const data = await response.json();
      const endTime = performance.now();
      const duration = Math.round(endTime - startTime);

      const dets = data.detections || [];
      setDetections(dets);
      setObjectCount(data.count || 0);
      setLastInferenceAt(Date.now());
      setInferenceDuration(duration);
      setDetectionStatus('running');
      drawBoxes(dets);
    } catch (err) {
      if (err.name === 'AbortError') {
        setCameraError('Detection request timed out.');
      } else {
        setCameraError(err.message || 'Detection failed.');
      }
      setDetectionStatus('error');
      setIsDetectionOn(false);
    } finally {
      setDetectionBusy(false);
      abortControllerRef.current = null;
      if (isCameraOn && isDetectionOn && loopRef.current === true) {
        setTimeout(detectionLoop, DETECTION_INTERVAL_MS);
      }
    }
  }, [isCameraOn, isDetectionOn, detectionBusy]);

  // Start detection loop when detection is toggled on
  useEffect(() => {
    if (isCameraOn && isDetectionOn && !loopRef.current) {
      loopRef.current = true;
      setDetectionStatus('starting');
      detectionLoop();
    }
    if (!isCameraOn || !isDetectionOn) {
      loopRef.current = false;
      setDetectionStatus('idle');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isCameraOn, isDetectionOn]);

  /* ---------- Render ---------- */
  const statusLabels = {
    disconnected: 'Camera disconnected',
    'requesting-permission': 'Requesting camera permission',
    initializing: 'Initializing camera',
    active: 'Camera active',
    'permission-denied': 'Camera permission denied',
    unavailable: 'Camera unavailable',
    error: 'Camera error',
  };

  const detectionLabels = {
    idle: 'Detection paused',
    starting: 'Detection starting',
    running: 'Detection running',
    paused: 'Detection paused',
    error: 'Detection error',
  };

  return (
    <main className="page-shell">
      <div className="page-container">
        <header className="topbar">
          <div className="brand">
            <div className="brand-mark">♻</div>
            <div className="brand-info">
              <p className="brand-name">ReCycle<span>AI</span></p>
              <p className="brand-tagline">{activeModelLabel}</p>
            </div>
          </div>
          <div className="api-pill">
            <span className="status-dot" aria-hidden="true"></span>
            Local API
          </div>
        </header>

                <section className="intro">
          <p className="eyebrow">Computer vision / Waste classification</p>
          <h2>Detect waste in real time</h2>
          <p className="subcopy">
            Upload an image or use your webcam to identify waste objects with bounding boxes, class labels and confidence scores.
          </p>
        </section>

        {activeModel && (
          <section className="model-banner card">
            <div className="model-banner-main">
              <p className="model-banner-label">Active model</p>
              <p className="model-banner-name">{activeModelLabel}</p>
              <p className="model-banner-meta">
                {activeModel.source ? `Source: ${activeModel.source}` : ''}{activeModel.license ? ` ? License: ${activeModel.license}` : ''}
              </p>
            </div>
            <div className="model-banner-classes">
              <p className="model-banner-label">Classes ({activeClassNames.length})</p>
              <div className="class-chips">
                {activeClassNames.map((c) => (
                  <span className="class-chip" key={c}>{c}</span>
                ))}
              </div>
            </div>
          </section>
        )}

        <div className="tabs">
          <button
            className={`tab-button ${activeTab === 'upload' ? 'active' : ''}`}
            onClick={() => {
              setActiveTab('upload');
              setError('');
              setResult(null);
            }}
          >
            <span className="tab-icon">📷</span>Image Upload
          </button>
          <button
            className={`tab-button ${activeTab === 'camera' ? 'active' : ''}`}
            onClick={() => {
              setActiveTab('camera');
              setCameraError('');
              setDetections([]);
              setObjectCount(0);
            }}
          >
            <span className="tab-icon">🎥</span>Live Camera
          </button>
        </div>

        <section className="workspace">
          {activeTab === 'upload' ? (
            <div className="upload-section">
              <div className="card upload-panel">
                <div className="section-heading">
                  <span className="step">01</span>
                  <h3>Upload an image</h3>
                </div>
                                <label className="dropzone">
                  <input type="file" accept="image/*" multiple onChange={chooseFile} />
                  <div className="upload-icon">+</div>
                  <strong>{files.length > 1 ? `${files.length} images selected` : (file ? file.name : 'Choose image(s)')}</strong>
                  <small>
                    {files.length > 1 ? 'Multiple images ? batch detection will run sequentially' : (file ? 'Image selected ? ready for detection' : 'JPG, PNG or WEBP ? up to 10 images, 15 MB each')}
                  </small>
                </label>
                                <button
                  className="btn btn-primary detect-button"
                  onClick={detectUpload}
                  disabled={(files.length === 0 && !file) || busy}
                >
                  {busy ? 'Detecting?' : (files.length > 1 ? `Run batch detection (${files.length})` : 'Run waste detection')}
                </button>
                {error && <p className="error-message">{error}</p>}
              </div>

                            <div className="card result-panel">
                <div className="section-heading">
                  <span className="step">02</span>
                  <h3>Detection result</h3>
                </div>
                <div className="image-stage">
                  {result?.annotated_image ? (
                    <img src={result.annotated_image} alt="Detected waste with bounding boxes" className="result-image" />
                  ) : preview ? (
                    <img src={preview} alt="Selected upload preview" className="result-image" />
                  ) : (
                    <div className="empty-state">
                      <div className="empty-icon">?</div>
                      <p>Your detected image will appear here</p>
                    </div>
                  )}
                </div>
                {result && (
                  <div className="result-summary">
                    <div className="count-badge">{result.count} object(s) detected</div>
                    {result.model && (
                      <small className="meta-note">Model: {result.model.name} ? {result.inference_ms ?? '?'} ms</small>
                    )}
                    <div className="detection-list">
                      {result.detections.map((item, index) => (
                        <div className="detection-row detection-row-multi" key={`${item.class_id}-${index}-${item.x1}-${item.y1}`}>
                          <div className="det-main">
                            <span className="det-name">{item.object_type || item.class_name}</span>
                            {item.material_type && <span className="det-material">Material: {item.material_type}</span>}
                          </div>
                          <div className="det-conf">
                            {item.object_confidence != null ? (
                              <>
                                <b>{(item.object_confidence * 100).toFixed(1)}%</b>
                                {item.material_confidence != null && <small>mat {(item.material_confidence * 100).toFixed(1)}%</small>}
                              </>
                            ) : (
                              <b>{(item.confidence * 100).toFixed(1)}%</b>
                            )}
                          </div>
                        </div>
                      ))}
                      {result.count === 0 && (
                        <small className="empty-note">No objects detected above the confidence threshold.</small>
                      )}
                    </div>
                  </div>
                )}
                {batchResults && (
                  <div className="result-summary batch-results">
                    <div className="count-badge">{batchResults.succeeded}/{batchResults.total} images processed</div>
                    {batchResults.model && (
                      <small className="meta-note">Model: {batchResults.model.name}</small>
                    )}
                    <div className="batch-list">
                      {batchResults.results.map((r, idx) => (
                        <div className="batch-item" key={`${r.filename}-${idx}`}>
                          <div className="batch-item-header">
                            <strong className="batch-filename">{r.filename}</strong>
                            <span className={`batch-status ${r.ok ? 'ok' : 'fail'}`}>
                              {r.ok ? `${r.count} object(s)` : 'Error'}
                            </span>
                          </div>
                          {r.ok && r.annotated_image && (
                            <img src={r.annotated_image} alt={`Detections for ${r.filename}`} className="batch-image" />
                          )}
                          {r.ok && r.detections && r.detections.length > 0 && (
                            <div className="detection-list compact">
                              {r.detections.map((d, i) => (
                                <div className="detection-row" key={`${d.class_id}-${i}-${d.x1}`}>
                                  <span>{d.object_type ? `${d.object_type}${d.material_type ? ` (${d.material_type})` : ''}` : d.class_name}</span>
                                  <b>{((d.object_confidence ?? d.confidence) * 100).toFixed(1)}%</b>
                                </div>
                              ))}
                            </div>
                          )}
                          {r.ok && r.count === 0 && (
                            <small className="empty-note">No objects detected.</small>
                          )}
                          {!r.ok && <small className="error-note">{r.error}</small>}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="live-workspace camera-section">
              <div className="card camera-panel">
                <div className="section-heading">
                  <span className="step">01</span>
                  <h3>Live Camera Detection</h3>
                </div>

                {/* Camera status + error */}
                {cameraStatus === 'error' || cameraStatus === 'permission-denied' || cameraStatus === 'unavailable' && (
                  <div className="camera-alert error">
                    {cameraError || 'Camera error occurred.'}
                    <button className="btn btn-outline retry-button" onClick={startCamera}>
                      Retry
                    </button>
                  </div>
                )}

                <div className="camera-stage">
                  {/* Always keep the video element mounted so videoRef is available. */}
                  <video
                    ref={videoRef}
                    autoPlay
                    muted
                    playsInline
                    className={`camera-video ${isCameraOn ? 'active' : ''}`}
                  />
                  {/* Hidden canvas for frame capture (not rendered visibly) */}
                  <canvas ref={captureCanvasRef} className="capture-canvas" style={{ display: 'none' }} />
                  <canvas ref={overlayRef} className="camera-overlay" />
                  {!isCameraOn && (
                    <div className="camera-placeholder">
                      <div className="empty-icon">🎥</div>
                      <p>Camera is off. Click Start Camera to begin.</p>
                    </div>
                  )}
                  {cameraStatus === 'initializing' && (
                    <div className="camera-loading">
                      <div className="spinner"></div>
                      <p>Starting camera…</p>
                    </div>
                  )}
                </div>

                <div className="camera-controls">
                  {!isCameraOn ? (
                    <button className="btn btn-primary cam-button start" onClick={startCamera}>
                      Start Camera
                    </button>
                  ) : (
                    <>
                      <button className="btn btn-danger cam-button stop" onClick={stopCamera}>
                        Stop Camera
                      </button>
                      <button
                        className={`btn btn-success detect-button ${isDetectionOn ? 'active' : ''}`}
                        onClick={toggleDetection}
                        disabled={detectionBusy}
                      >
                        {isDetectionOn ? 'Pause Detection' : 'Start Detection'}
                      </button>
                    </>
                  )}
                  {detectionBusy && <span className="busy-badge">Inferring…</span>}
                </div>

                                <div className="camera-status-bar">
                  <span className={`status-dot ${cameraStatus === 'active' ? 'live' : ''}`} aria-hidden="true"></span>
                  <span className="status-text">{statusLabels[cameraStatus]}</span>
                  {isCameraOn && (
                    <>
                      <span className="divider">?</span>
                      <span className="status-text">{detectionLabels[detectionStatus]}</span>
                      <span className="divider">?</span>
                      <span className="status-text">
                        {captureWidthRef.current}x{captureHeightRef.current}
                      </span>
                      {activeModel && (
                        <>
                          <span className="divider">?</span>
                          <span className="status-text">{activeModel.name}</span>
                        </>
                      )}
                      {lastInferenceAt && (
                        <>
                          <span className="divider">?</span>
                          <span className="status-text">
                            Last inference {inferenceDuration ? `(~${inferenceDuration}ms)` : ''}
                          </span>
                        </>
                      )}
                    </>
                  )}
                </div>
              </div>


              <div className="card result-panel camera-results">
                <div className="section-heading">
                  <span className="step">02</span>
                  <h3>Live Detections</h3>
                </div>
                {!isCameraOn ? (
                  <div className="camera-result-stage empty">
                    <div className="empty-icon">□</div>
                    <p>Start the camera to see live detections.</p>
                  </div>
                ) : null}
                <div className="result-summary">
                  <div className="count-badge">{objectCount} object(s) detected</div>
                  <div className="detection-list">
                    {detections.map((item, index) => (
                      <div className="detection-row" key={`${item.class_id}-${index}`}>
                        <span>{item.object_type ? `${item.object_type}${item.material_type ? ` (${item.material_type})` : ''}` : item.class_name}</span>
                        <b>{((item.object_confidence ?? item.confidence) * 100).toFixed(1)}%</b>
                      </div>
                    ))}
                    {isCameraOn && detections.length === 0 && !detectionBusy && (
                      <small className="empty-note">No objects detected above the confidence threshold.</small>
                    )}
                  </div>
                  {detectionStatus === 'error' && (
                    <p className="error-message">{cameraError || 'Detection error occurred.'}</p>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>

                <footer>ReCycleAI - Local waste detection - CPU inference</footer>
      </div>
    </main>
  );
}
