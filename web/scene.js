/* PiCar OS - perception rendering: AR overlay on the video and a top-down
   "what the car sees" scene. Pure drawing; no network or state here. */
"use strict";

const Scene = (() => {
  const COL = {
    accent: "#22d3ee", ai: "#a78bfa", ok: "#34d399", warn: "#fbbf24", danger: "#f43f5e",
    text: "#eef3f8", muted: "rgba(238,243,248,.55)", grid: "rgba(255,255,255,.07)",
  };
  const HFOV = 62;            // camera horizontal field of view (deg)
  const CLASS_COL = { person: COL.warn, "stop sign": COL.danger, "traffic light": COL.danger };

  function fit(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  function label(ctx, text, x, y, color) {
    ctx.font = "600 11px system-ui, sans-serif";
    const w = ctx.measureText(text).width + 12;
    roundRect(ctx, x, y - 18, w, 17, 6);
    ctx.fillStyle = color; ctx.fill();
    ctx.fillStyle = "#06121a"; ctx.fillText(text, x + 6, y - 6);
  }

  function distColor(d, stop, safe) {
    if (d == null) return COL.ok;
    if (d < stop) return COL.danger;
    if (d < safe) return COL.warn;
    return COL.ok;
  }

  /* ---------------------------------------------------------- AR overlay */
  function drawAR(canvas, st, cfg) {
    const { ctx, w, h } = fit(canvas);
    ctx.clearRect(0, 0, w, h);
    if (!st) return;
    // displayed image rect for a 4:3 stream under object-fit: contain
    const ar = 4 / 3;
    let iw = w, ih = w / ar;
    if (ih > h) { ih = h; iw = h * ar; }
    const ox = (w - iw) / 2, oy = (h - ih) / 2;
    const X = (v) => ox + v * iw, Y = (v) => oy + v * ih;

    // predicted path guidelines (only meaningful when the camera looks ahead)
    const level = Math.abs(st.pan || 0) < 12 && Math.abs(st.tilt || 0) < 20;
    if (level) {
      const safe = cfg?.safe_distance ?? 40, stop = st.stopping_distance ?? 20;
      const col = distColor(st.distance, stop, safe);
      const bend = ((st.steer || 0) / 30) * iw * 0.28;
      ctx.lineWidth = 3; ctx.lineCap = "round";
      for (const side of [-1, 1]) {
        const grad = ctx.createLinearGradient(0, Y(1), 0, Y(0.55));
        grad.addColorStop(0, col); grad.addColorStop(1, "rgba(0,0,0,0)");
        ctx.strokeStyle = grad;
        ctx.beginPath();
        ctx.moveTo(X(0.5 + side * 0.24), Y(1));
        ctx.quadraticCurveTo(X(0.5 + side * 0.14) + bend * 0.35, Y(0.78), X(0.5 + side * 0.06) + bend, Y(0.58));
        ctx.stroke();
      }
    }

    // lane line
    const lane = st.perception?.lane;
    if (lane && lane.points?.length === 2) {
      ctx.strokeStyle = COL.ai; ctx.lineWidth = 4; ctx.setLineDash([10, 8]);
      ctx.beginPath(); ctx.moveTo(X(lane.points[0][0]), Y(lane.points[0][1]));
      ctx.lineTo(X(lane.points[1][0]), Y(lane.points[1][1])); ctx.stroke(); ctx.setLineDash([]);
    }

    // object detections
    for (const o of st.perception?.objects || []) {
      const [x0, y0, x1, y1] = o.box;
      const c = CLASS_COL[o.label] || COL.accent;
      ctx.strokeStyle = c; ctx.lineWidth = 2;
      roundRect(ctx, X(x0), Y(y0), X(x1) - X(x0), Y(y1) - Y(y0), 8); ctx.stroke();
      label(ctx, `${o.label} ${Math.round(o.score * 100)}%`, X(x0), Math.max(oy + 18, Y(y0)), c);
    }

    // tracked target (face / colour)
    const t = st.perception?.target;
    if (t?.box) {
      const [x0, y0, x1, y1] = t.box;
      ctx.strokeStyle = COL.ai; ctx.lineWidth = 2.5;
      const cx = X((x0 + x1) / 2), cy = Y((y0 + y1) / 2), r = Math.max(X(x1) - X(x0), Y(y1) - Y(y0)) / 2;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx - 8, cy); ctx.lineTo(cx + 8, cy); ctx.moveTo(cx, cy - 8); ctx.lineTo(cx, cy + 8); ctx.stroke();
      label(ctx, `tracking ${t.kind}`, cx - r, cy - r, COL.ai);
    }
  }

  /* ---------------------------------------------------------- top-down scene */
  function drawScene(canvas, st, cfg, opts = {}) {
    const { ctx, w, h } = fit(canvas);
    ctx.clearRect(0, 0, w, h);
    const mini = !!opts.mini;
    const range = mini ? 150 : 200;                 // cm shown from car to top edge
    const carY = h - (mini ? 22 : 46), carX = w / 2;
    const scale = (carY - (mini ? 8 : 64)) / range;  // px per cm
    const P = (deg, cm) => {                          // polar (deg from forward, cm) -> canvas
      const a = (deg * Math.PI) / 180;
      return [carX + Math.sin(a) * cm * scale, carY - Math.cos(a) * cm * scale];
    };
    if (!st) return;
    const safe = cfg?.safe_distance ?? 40, stop = st.stopping_distance ?? 20;

    // range rings
    ctx.strokeStyle = COL.grid; ctx.lineWidth = 1;
    ctx.font = "10px system-ui"; ctx.fillStyle = COL.muted;
    for (let r = 50; r <= range; r += 50) {
      ctx.beginPath(); ctx.arc(carX, carY, r * scale, Math.PI * 1.08, Math.PI * 1.92); ctx.stroke();
      if (!mini) ctx.fillText(`${r / 100} m`, carX + 4, carY - r * scale + 12);
    }

    // camera field of view
    const pan = st.pan || 0;
    ctx.fillStyle = "rgba(167,139,250,.06)";
    ctx.beginPath(); ctx.moveTo(carX, carY);
    for (let d = pan - HFOV / 2; d <= pan + HFOV / 2; d += 2) ctx.lineTo(...P(d, range * 1.2));
    ctx.closePath(); ctx.fill();

    // predicted path (bicycle model, exaggerated for visibility)
    const steer = st.steer || 0;
    ctx.strokeStyle = "rgba(34,211,238,.35)"; ctx.lineWidth = mini ? 10 : 18; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(carX, carY);
    for (let s = 0; s <= range * 0.85; s += 5) {
      const heading = (steer * 1.6 * s) / range;     // degrees of heading change along the path
      const [x, y] = P(heading / 2, s);
      ctx.lineTo(x, y);
    }
    ctx.stroke();

    // ultrasonic cone + obstacle
    const d = st.distance;
    const col = distColor(d, stop, safe);
    const reach = Math.min(d ?? range, range);
    const g = ctx.createRadialGradient(carX, carY, 0, carX, carY, reach * scale);
    g.addColorStop(0, "rgba(255,255,255,0)"); g.addColorStop(1, d != null ? col + "55" : "rgba(52,211,153,.12)");
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.moveTo(carX, carY);
    for (let a = -15; a <= 15; a += 3) ctx.lineTo(...P(a, reach));
    ctx.closePath(); ctx.fill();
    if (d != null && d < range) {
      ctx.strokeStyle = col; ctx.lineWidth = mini ? 3 : 5;
      ctx.beginPath(); ctx.arc(carX, carY, d * scale, Math.PI * 1.5 - 0.27, Math.PI * 1.5 + 0.27); ctx.stroke();
      if (!mini) { ctx.fillStyle = col; ctx.font = "700 12px system-ui"; ctx.fillText(`${Math.round(d)} cm`, ...P(18, d)); }
    }
    // stopping distance
    ctx.setLineDash([4, 5]); ctx.strokeStyle = "rgba(244,63,94,.6)"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(carX, carY, stop * scale, Math.PI * 1.3, Math.PI * 1.7); ctx.stroke(); ctx.setLineDash([]);

    // detected objects, placed by bearing (camera pan + image position) and estimated range
    for (const o of st.perception?.objects || []) {
      const cx = o.box[0] + o.box[2] - 1, height = o.box[3] - o.box[1];
      const brg = pan + cx * (HFOV / 2);
      let dist = Math.max(20, Math.min(range * 0.95, 45 / Math.max(height, 0.08)));
      if (Math.abs(brg) < 15 && d != null && Math.abs(dist - d) < 80) dist = d;
      const [x, y] = P(brg, dist);
      const c = CLASS_COL[o.label] || COL.accent;
      ctx.fillStyle = c + "33"; ctx.strokeStyle = c; ctx.lineWidth = 2;
      const s = mini ? 9 : 16;
      roundRect(ctx, x - s / 2, y - s / 2, s, s, 4); ctx.fill(); ctx.stroke();
      if (!mini) { ctx.fillStyle = c; ctx.font = "600 11px system-ui"; ctx.fillText(o.label, x + s / 2 + 4, y + 4); }
    }

    // lane
    const lane = st.perception?.lane;
    if (lane) {
      ctx.strokeStyle = COL.ai; ctx.lineWidth = 3; ctx.setLineDash([8, 6]);
      const bx = carX + lane.offset * 40 * scale, by = carY - 30 * scale;
      const tx = bx + Math.tan((lane.angle * Math.PI) / 180) * 90 * scale, ty = carY - 120 * scale;
      ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(tx, ty); ctx.stroke(); ctx.setLineDash([]);
    }

    // edge warning
    if (st.cliff) {
      ctx.fillStyle = "rgba(244,63,94,.35)";
      ctx.fillRect(carX - 30 * scale, carY - 22 * scale, 60 * scale, 8 * scale);
    }

    // the car itself
    drawCar(ctx, carX, carY, mini ? 0.55 : 1, steer, st.estop);
  }

  function drawCar(ctx, x, y, k, steer, estop) {
    ctx.save(); ctx.translate(x, y); ctx.scale(k, k);
    // wheels
    ctx.fillStyle = "#0b0f15"; ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = 1;
    for (const [wx, wy, rot] of [[-15, -14, steer], [15, -14, steer], [-15, 12, 0], [15, 12, 0]]) {
      ctx.save(); ctx.translate(wx, wy); ctx.rotate((rot * Math.PI) / 180);
      roundRect(ctx, -3.5, -6, 7, 12, 2); ctx.fill(); ctx.stroke(); ctx.restore();
    }
    // body
    const g = ctx.createLinearGradient(0, -24, 0, 22);
    g.addColorStop(0, estop ? "#fb7185" : "#67e8f9"); g.addColorStop(1, estop ? "#9f1239" : "#0e7490");
    ctx.fillStyle = g; roundRect(ctx, -12, -24, 24, 46, 8); ctx.fill();
    ctx.fillStyle = "rgba(255,255,255,.85)"; roundRect(ctx, -7, -18, 14, 9, 3); ctx.fill();
    ctx.restore();
  }

  return { drawAR, drawScene };
})();
