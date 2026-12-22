/* Original abstract biometric mesh illustration. No photo or real face data. */
(function (global) {
  'use strict';

  var NODES = [
    [0, -1.10], [-0.45, -0.94], [0.45, -0.94], [-0.82, -0.56], [0.82, -0.56],
    [-0.93, -0.05], [0.93, -0.05], [-0.79, 0.43], [0.79, 0.43], [-0.53, 0.78],
    [0.53, 0.78], [0, 1.02], [-0.62, -0.37], [-0.22, -0.42], [0.22, -0.42],
    [0.62, -0.37], [-0.40, -0.15], [0.40, -0.15], [0, -0.30], [0, 0.24],
    [-0.16, 0.30], [0.16, 0.30], [-0.28, 0.55], [0, 0.60], [0.28, 0.55]
  ];

  var LINKS = [
    [0, 1], [1, 2], [2, 0],
    [1, 3], [2, 4], [3, 4],
    [3, 5], [4, 6], [5, 6],
    [5, 7], [6, 8], [7, 8],
    [7, 9], [8, 10], [9, 10],
    [9, 11], [10, 11],
    [1, 12], [12, 13], [13, 2], [13, 14], [14, 15], [15, 4],
    [0, 18], [18, 19], [19, 11], [19, 20], [19, 21], [20, 23], [21, 24],
    [12, 16], [16, 13], [14, 17], [17, 15],
    [16, 18], [17, 18], [16, 5], [17, 6],
    [16, 20], [17, 21], [20, 23], [21, 24], [23, 22], [24, 22],
    [20, 9], [21, 10], [23, 7], [24, 8]
  ];

  var OUTLINE = [0, 4, 6, 8, 10, 11, 9, 7, 5, 3];

  function smooth(ctx, pts, closed) {
    if (!pts.length) return;
    if (pts.length < 3) {
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (var k = 1; k < pts.length; k += 1) ctx.lineTo(pts[k][0], pts[k][1]);
      if (closed) ctx.closePath();
      return;
    }
    ctx.beginPath();
    var firstMid = [(pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2];
    ctx.moveTo(firstMid[0], firstMid[1]);
    var count = closed ? pts.length : pts.length - 1;
    for (var i = 0; i < count; i += 1) {
      var current = pts[(i + 1) % pts.length];
      var next = pts[(i + 2) % pts.length] || pts[0];
      if (!closed && i === pts.length - 2) next = pts[pts.length - 1];
      var mid = [(current[0] + next[0]) / 2, (current[1] + next[1]) / 2];
      ctx.quadraticCurveTo(current[0], current[1], mid[0], mid[1]);
    }
    if (closed) ctx.closePath();
  }

  function FaceMesh(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.running = false;
    this.active = true;
    this.raf = 0;
    this.last = 0;
    this.started = 0;
    this.t = 1.4;
    this.pendingWidth = 340;
    this.pendingHeight = 340;
    this.cssWidth = 340;
    this.cssHeight = 340;
    this.dpr = 1;
    this.motionQuery = global.matchMedia ? global.matchMedia('(prefers-reduced-motion: reduce)') : null;
    this.reduced = Boolean(this.motionQuery && this.motionQuery.matches);
    this.tick = this.tick.bind(this);
    this._onResize = this._onResize.bind(this);
    this._onMotionChange = this._onMotionChange.bind(this);
    if (typeof ResizeObserver !== 'undefined') {
      this.observer = new ResizeObserver(this._onResize);
      try { this.observer.observe(canvas, { box: 'device-pixel-content-box' }); }
      catch (error) { this.observer.observe(canvas, { box: 'content-box' }); }
    } else {
      this.fallbackResize();
      global.addEventListener('resize', this.fallbackResize.bind(this));
    }
    if (this.motionQuery) {
      if (this.motionQuery.addEventListener) this.motionQuery.addEventListener('change', this._onMotionChange);
      else if (this.motionQuery.addListener) this.motionQuery.addListener(this._onMotionChange);
    }
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) this.stop();
      else if (this.active) this.start();
    }.bind(this));
    this.start();
  }

  FaceMesh.prototype.fallbackResize = function () {
    var dpr = global.devicePixelRatio || 1;
    var width = this.canvas.clientWidth || 340;
    var height = this.canvas.clientHeight || 340;
    this.pendingWidth = Math.max(1, Math.round(width * dpr));
    this.pendingHeight = Math.max(1, Math.round(height * dpr));
    this.cssWidth = width;
    this.cssHeight = height;
    this.dpr = dpr;
  };

  FaceMesh.prototype._onResize = function (entries) {
    var entry = entries[entries.length - 1];
    if (!entry) return;
    var dpr = global.devicePixelRatio || 1;
    var device = entry.devicePixelContentBoxSize && entry.devicePixelContentBoxSize[0];
    if (device) {
      this.pendingWidth = Math.max(1, device.inlineSize);
      this.pendingHeight = Math.max(1, device.blockSize);
    } else {
      var rect = entry.contentRect || { width: this.canvas.clientWidth || 340, height: this.canvas.clientHeight || 340 };
      this.pendingWidth = Math.max(1, Math.round(rect.width * dpr));
      this.pendingHeight = Math.max(1, Math.round(rect.height * dpr));
    }
    this.cssWidth = this.canvas.clientWidth || (this.pendingWidth / dpr);
    this.cssHeight = this.canvas.clientHeight || (this.pendingHeight / dpr);
    this.dpr = this.canvas.width ? this.canvas.width / this.cssWidth : dpr;
    if (!this.running) this.render(this.t);
  };

  FaceMesh.prototype._onMotionChange = function (event) {
    this.reduced = Boolean(event.matches);
    if (this.reduced) { this.stop(); this.render(4.2); }
    else if (this.active && !document.hidden) this.start();
  };

  FaceMesh.prototype._syncCanvas = function () {
    if (this.canvas.width !== this.pendingWidth || this.canvas.height !== this.pendingHeight) {
      this.canvas.width = this.pendingWidth;
      this.canvas.height = this.pendingHeight;
    }
    var width = this.canvas.clientWidth || this.cssWidth || 340;
    var height = this.canvas.clientHeight || this.cssHeight || 340;
    this.cssWidth = width;
    this.cssHeight = height;
    this.dpr = this.canvas.width / width;
  };

  FaceMesh.prototype.start = function () {
    if (this.running || !this.active) return;
    this.running = true;
    this._syncCanvas();
    if (this.reduced) {
      this.render(4.2);
      this.running = false;
      return;
    }
    this.started = performance.now();
    this.last = 0;
    this.raf = requestAnimationFrame(this.tick);
  };

  FaceMesh.prototype.stop = function () {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
  };

  FaceMesh.prototype.setActive = function (active) {
    this.active = Boolean(active);
    if (this.active && !document.hidden) this.start();
    else this.stop();
  };

  FaceMesh.prototype.tick = function (now) {
    if (!this.running) return;
    if (!this.last || now - this.last >= 32) {
      this.t = (now - this.started) / 1000;
      this._syncCanvas();
      this.render(this.t);
      this.last = now;
    }
    this.raf = requestAnimationFrame(this.tick);
  };

  FaceMesh.prototype.render = function (t) {
    var ctx = this.ctx;
    if (!ctx) return;
    this._syncCanvas();
    var w = this.cssWidth;
    var h = this.cssHeight;
    var dpr = this.dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    var cx = w / 2;
    var cy = h / 2 + 1;
    var unit = Math.min(w, h) / 360;
    var R = 112 * unit;

    var halo = ctx.createRadialGradient(cx, cy - R * 0.08, 2, cx, cy, R * 1.58);
    halo.addColorStop(0, 'rgba(55, 158, 223, 0.20)');
    halo.addColorStop(0.5, 'rgba(34, 115, 183, 0.085)');
    halo.addColorStop(1, 'rgba(18, 83, 145, 0)');
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.6, 0, Math.PI * 2);
    ctx.fill();

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(t * 0.032);
    ctx.strokeStyle = 'rgba(113, 182, 232, 0.2)';
    ctx.lineWidth = Math.max(0.7, 1.05 * unit);
    ctx.setLineDash([3.2 * unit, 10.5 * unit]);
    ctx.beginPath();
    ctx.arc(0, 0, R * 1.44, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-t * 0.02);
    for (var orbit = 0; orbit < 3; orbit += 1) {
      var angle = orbit * (Math.PI * 2 / 3) + 0.35;
      var ox = Math.cos(angle) * R * 1.48;
      var oy = Math.sin(angle) * R * 1.48;
      ctx.fillStyle = orbit === 1 ? '#64e5d5' : '#7ac3ff';
      ctx.shadowColor = orbit === 1 ? '#4fe1d0' : '#60a9ff';
      ctx.shadowBlur = 8 * unit;
      ctx.beginPath();
      ctx.arc(ox, oy, 1.8 * unit, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    var pts = NODES.map(function (p) { return [cx + p[0] * R, cy + p[1] * R]; });
    ctx.save();
    smooth(ctx, OUTLINE.map(function (index) { return pts[index]; }), true);
    var faceFill = ctx.createLinearGradient(cx, cy - R, cx, cy + R);
    faceFill.addColorStop(0, 'rgba(68, 157, 222, 0.115)');
    faceFill.addColorStop(0.48, 'rgba(37, 116, 186, 0.05)');
    faceFill.addColorStop(1, 'rgba(63, 203, 188, 0.075)');
    ctx.fillStyle = faceFill;
    ctx.fill();
    ctx.lineWidth = Math.max(0.95, 1.45 * unit);
    ctx.strokeStyle = 'rgba(112, 205, 242, 0.56)';
    ctx.shadowColor = 'rgba(78, 192, 233, 0.3)';
    ctx.shadowBlur = 10 * unit;
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (var i = 0; i < LINKS.length; i += 1) {
      var a = pts[LINKS[i][0]];
      var b = pts[LINKS[i][1]];
      var strong = i < 17 || i >= 37;
      ctx.strokeStyle = strong ? 'rgba(102, 195, 238, 0.32)' : 'rgba(93, 175, 222, 0.2)';
      ctx.lineWidth = Math.max(0.55, (strong ? 0.95 : 0.72) * unit);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(122, 227, 221, 0.56)';
    ctx.lineWidth = Math.max(0.9, 1.3 * unit);
    [[12, 16], [13, 16], [14, 17], [15, 17]].forEach(function (pair) {
      ctx.beginPath();
      ctx.moveTo(pts[pair[0]][0], pts[pair[0]][1]);
      ctx.lineTo(pts[pair[1]][0], pts[pair[1]][1]);
      ctx.stroke();
    });
    smooth(ctx, [pts[12], [pts[12][0], pts[13][1] - 3 * unit], pts[13]], false);
    ctx.stroke();
    smooth(ctx, [pts[14], [pts[14][0], pts[15][1] - 3 * unit], pts[15]], false);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(108, 214, 235, 0.58)';
    ctx.lineWidth = Math.max(0.9, 1.25 * unit);
    ctx.beginPath(); ctx.arc(pts[16][0], pts[16][1], R * 0.09, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(pts[17][0], pts[17][1], R * 0.09, 0, Math.PI * 2); ctx.stroke();
    smooth(ctx, [pts[22], [pts[23][0] - R * 0.07, pts[23][1] + R * 0.015], pts[23], [pts[23][0] + R * 0.07, pts[23][1] + R * 0.015], pts[24]], false);
    ctx.strokeStyle = 'rgba(109, 219, 221, 0.62)';
    ctx.stroke();
    ctx.restore();

    for (var n = 0; n < pts.length; n += 1) {
      var pulse = 0.5 + 0.5 * Math.sin(t * 1.5 + n * 0.51);
      var base = (n === 16 || n === 17 || n === 19 || n === 23) ? 2.05 : 1.35;
      var radius = (base + pulse * 0.52) * unit;
      ctx.fillStyle = 'rgba(160, 240, 244, ' + (0.62 + pulse * 0.32) + ')';
      ctx.shadowColor = 'rgba(93, 223, 241, 0.9)';
      ctx.shadowBlur = (4 + pulse * 4) * unit;
      ctx.beginPath();
      ctx.arc(pts[n][0], pts[n][1], radius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.shadowBlur = 0;

    var phase = (t * 0.24) % 1;
    var scanY = cy + (-1.1 + phase * 2.22) * R;
    var normalized = (scanY - cy) / (R * 1.12);
    if (Math.abs(normalized) < 1) {
      var half = R * 0.94 * Math.sqrt(1 - normalized * normalized);
      var scanGradient = ctx.createLinearGradient(cx - half, 0, cx + half, 0);
      scanGradient.addColorStop(0, 'rgba(79, 225, 208, 0)');
      scanGradient.addColorStop(0.18, 'rgba(95, 220, 237, 0.32)');
      scanGradient.addColorStop(0.5, 'rgba(185, 252, 255, 0.92)');
      scanGradient.addColorStop(0.82, 'rgba(95, 220, 237, 0.32)');
      scanGradient.addColorStop(1, 'rgba(79, 225, 208, 0)');
      ctx.strokeStyle = scanGradient;
      ctx.lineWidth = Math.max(1.1, 1.55 * unit);
      ctx.shadowColor = 'rgba(79, 225, 208, 0.7)';
      ctx.shadowBlur = 14 * unit;
      ctx.beginPath();
      ctx.moveTo(cx - half, scanY);
      ctx.lineTo(cx + half, scanY);
      ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.fillStyle = 'rgba(92, 223, 218, 0.055)';
      ctx.beginPath();
      ctx.ellipse(cx, scanY - 8 * unit, half * 0.9, 9 * unit, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = 'rgba(111, 182, 232, 0.42)';
    for (var d = 0; d < 4; d += 1) {
      var dx = cx + (d % 2 === 0 ? -1 : 1) * R * 1.18;
      var dy = cy + (d < 2 ? -1 : 1) * R * 0.86;
      ctx.fillRect(dx - 2.2 * unit, dy - 0.7, 4.4 * unit, 1.4);
      ctx.fillRect(dx - 0.7, dy - 2.2 * unit, 1.4, 4.4 * unit);
    }
  };

  global.FaceMesh = FaceMesh;
})(window);
