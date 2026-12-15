// All boxes are in capture pixels. Each camera session owns one tracker.
function affinity(t, d, now) {
  const dt = Math.min(250, now - t.seen);
  const dx = dt * t.vx,
    dy = dt * t.vy;
  const a = t.box;
  const aw = a.x2 - a.x1,
    ah = a.y2 - a.y1;
  const bw = d.x2 - d.x1,
    bh = d.y2 - d.y1;
  const areaRatio = (aw * ah) / (bw * bh);
  if (areaRatio < 0.3 || areaRatio > 3.3) return 0;
  const w = Math.max(0, Math.min(a.x2 + dx, d.x2) - Math.max(a.x1 + dx, d.x1));
  const h = Math.max(0, Math.min(a.y2 + dy, d.y2) - Math.max(a.y1 + dy, d.y1));
  const iou = (w * h) / (aw * ah + bw * bh - w * h);
  const dist = Math.hypot(
    (a.x1 + a.x2 + 2 * dx - d.x1 - d.x2) / (aw + bw),
    (a.y1 + a.y2 + 2 * dy - d.y1 - d.y2) / (ah + bh),
  );
  const same = t.label === d.class_name;
  if (iou < (same ? 0.12 : 0.43) && !(same && dist < 0.65)) return 0;
  return iou + 0.2 * Math.max(0, 1 - dist) + (same ? 0.12 : 0);
}

export class Tracker {
  constructor(start) {
    this.start = start;
    this.tracks = [];
    this.next = 1;
    this.total = 0;
    this.minute = 0;
    this.counts = {};
    this.history = [];
  }

  clock(now) {
    const minute = Math.max(0, Math.floor((now - this.start) / 60000));
    // Keep only the latest hour, even after a suspended browser tab.
    if (minute > this.minute + 60) {
      this.minute = minute - 60;
      this.history = [];
      this.counts = {};
    }
    while (minute > this.minute) {
      this.history.unshift({ minute: ++this.minute, counts: this.counts });
      this.history.length = Math.min(60, this.history.length);
      this.counts = {};
    }
    return {
      total: this.total,
      minute: this.minute + 1,
      counts: { ...this.counts },
      seconds: Math.ceil((this.start + (this.minute + 1) * 60000 - now) / 1000),
      history: [...this.history],
    };
  }

  get pending() {
    return this.tracks.some((t) => !t.confirmed);
  }

  update(detections, now, verified = false) {
    this.clock(now);
    this.tracks = this.tracks.filter((t) => now - t.seen <= 1300);
    const pairs = [];
    for (const t of this.tracks) {
      for (const d of detections) {
        const score = affinity(t, d, now);
        if (score > 0) pairs.push({ t, d, score });
      }
    }
    // One-to-one assignment prevents two nearby objects from sharing one ID.
    const matched = new Set(),
      used = new Set();
    for (const { t, d } of pairs.sort((a, b) => b.score - a.score)) {
      if (matched.has(t) || used.has(d)) continue;
      const dt = Math.max(1, now - t.seen);
      t.vx = 0.5 * t.vx + (0.25 * (d.x1 + d.x2 - t.box.x1 - t.box.x2)) / dt;
      t.vy = 0.5 * t.vy + (0.25 * (d.y1 + d.y2 - t.box.y1 - t.box.y2)) / dt;
      t.box = d;
      t.seen = now;
      matched.add(t);
      used.add(d);
      if (!t.confirmed) {
        // Two observations filter single-frame noise. Freeze the winning label for this ID.
        if (verified || d.confidence > t.score) t.label = d.class_name;
        t.confirmed = true;
        this.total++;
        this.counts[t.label] = (this.counts[t.label] || 0) + 1;
      }
    }
    this.tracks = this.tracks.filter((t) => t.confirmed || matched.has(t));
    for (const d of detections) {
      if (!used.has(d))
        this.tracks.push({
          id: this.next++,
          seen: now,
          box: d,
          label: d.class_name,
          score: d.confidence,
          vx: 0,
          vy: 0,
          confirmed: false,
        });
    }
    return [...matched].map((t) => ({
      ...t.box,
      class_name: t.label,
      id: t.id,
    }));
  }
}
