// Receipt text reading for the browser version when the AI reader can't be
// used: PaddleOCR (PP-OCRv4, Chinese + English; models Apache-2.0, packaged by
// @gutenye/ocr-models) run on the device with ONNX Runtime. The first scan
// downloads about 16 MB, then the browser keeps it.
// Text lines are found by the detection model, straightened, then read by the
// recognition model. Returns [{text, score, corners: [[x,y] x4]}], corners
// clockwise from where the text starts, in the photo's pixels.
(function () {
  const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  const MODELS = 'https://cdn.jsdelivr.net/npm/@gutenye/ocr-models@1.4.2/assets/';
  let ready = null;

  function loadScript(src) {
    return new Promise((ok, bad) => {
      const s = document.createElement('script');
      s.src = src;
      s.crossOrigin = 'anonymous';
      s.onload = ok;
      s.onerror = () => bad(new Error('Could not load the text reader'));
      document.head.appendChild(s);
    });
  }

  function engine() {
    if (!ready) {
      ready = (async () => {
        if (!window.ort) await loadScript(ORT + 'ort.wasm.min.js');
        ort.env.wasm.wasmPaths = ORT;
        ort.env.wasm.numThreads = 1;
        const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
        const [det, rec, keys] = await Promise.all([
          ort.InferenceSession.create(MODELS + 'ch_PP-OCRv4_det_infer.onnx', opts),
          ort.InferenceSession.create(MODELS + 'ch_PP-OCRv4_rec_infer.onnx', opts),
          fetch(MODELS + 'ppocr_keys_v1.txt').then((r) => r.text()),
        ]);
        const dict = keys.split(/\r?\n/);
        if (dict[dict.length - 1] === '') dict.pop();
        dict.push(' ');
        return { det, rec, dict };
      })();
      ready.catch(() => { ready = null; });
    }
    return ready;
  }

  function loadImage(src) {
    return new Promise((ok, bad) => {
      const i = new Image();
      i.crossOrigin = 'anonymous';
      i.onload = () => ok(i);
      i.onerror = () => bad(new Error('Could not open the photo'));
      i.src = src;
    });
  }

  // ---- detection: probability map -> text regions
  async function detect(e, img, limit) {
    const scale = Math.min(1, limit / Math.max(img.width, img.height));
    const w = Math.max(32, Math.round(img.width * scale / 32) * 32);
    const h = Math.max(32, Math.round(img.height * scale / 32) * 32);
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.drawImage(img, 0, 0, w, h);
    const px = g.getImageData(0, 0, w, h).data;
    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    const input = new Float32Array(3 * w * h);
    for (let i = 0; i < w * h; i++) {
      for (let k = 0; k < 3; k++) input[k * w * h + i] = (px[i * 4 + k] / 255 - mean[k]) / std[k];
    }
    const out = await e.det.run({ [e.det.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, h, w]) });
    const prob = out[e.det.outputNames[0]].data;
    return { prob, w, h, sx: img.width / w, sy: img.height / h };
  }

  // Connected areas above the threshold, each as an oriented rectangle.
  function regions(map, thresh = 0.3, boxThresh = 0.5, unclip = 1.6) {
    const { prob, w, h } = map;
    const seen = new Uint8Array(w * h);
    const found = [];
    const stack = new Int32Array(w * h);
    for (let start = 0; start < w * h; start++) {
      if (seen[start] || prob[start] <= thresh) continue;
      let top = 0, n = 0, sum = 0, mx = 0, my = 0;
      const pts = [];
      stack[top++] = start; seen[start] = 1;
      while (top) {
        const p = stack[--top];
        const x = p % w, y = (p / w) | 0;
        pts.push(x, y); n++; sum += prob[p]; mx += x; my += y;
        if (x > 0 && !seen[p - 1] && prob[p - 1] > thresh) { seen[p - 1] = 1; stack[top++] = p - 1; }
        if (x < w - 1 && !seen[p + 1] && prob[p + 1] > thresh) { seen[p + 1] = 1; stack[top++] = p + 1; }
        if (y > 0 && !seen[p - w] && prob[p - w] > thresh) { seen[p - w] = 1; stack[top++] = p - w; }
        if (y < h - 1 && !seen[p + w] && prob[p + w] > thresh) { seen[p + w] = 1; stack[top++] = p + w; }
      }
      if (n < 10 || sum / n < boxThresh) continue;
      mx /= n; my /= n;
      // Direction of the line from the spread of its pixels.
      let sxx = 0, syy = 0, sxy = 0;
      for (let i = 0; i < pts.length; i += 2) {
        const dx = pts[i] - mx, dy = pts[i + 1] - my;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
      }
      let a = 0.5 * Math.atan2(2 * sxy, sxx - syy);
      // Short blobs ("1", "RM") have no clear direction: keep them upright.
      const tr = sxx + syy, det = sxx * syy - sxy * sxy, disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
      if ((tr / 2 + disc) < 4 * (tr / 2 - disc)) a = 0;
      const ca = Math.cos(a), sa = Math.sin(a);
      let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
      for (let i = 0; i < pts.length; i += 2) {
        const dx = pts[i] - mx, dy = pts[i + 1] - my;
        const u = dx * ca + dy * sa, v = -dx * sa + dy * ca;
        if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v;
      }
      let bw = u1 - u0 + 1, bh = v1 - v0 + 1;
      if (Math.min(bw, bh) < 3) continue;
      // The model marks the middle of the text; grow it back out (as DBNet's unclip).
      const d = (bw * bh * unclip) / (2 * (bw + bh));
      const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
      // Corners for the app: close to the letters, so neighbours don't overlap.
      const cw = bw + 0.6 * d, ch = bh + d;
      bw += 2 * d; bh += 2 * d;
      const cx = mx + cu * ca - cv * sa, cy = my + cu * sa + cv * ca;
      found.push({ cx: cx * map.sx, cy: cy * map.sy, w: bw * map.sx, h: bh * map.sy, cw: cw * map.sx, ch: ch * map.sy, a });
    }
    return found;
  }

  // ---- recognition: one straightened line image -> text
  async function readLine(e, img, r) {
    const H = 48;
    const W = Math.max(16, Math.min(1600, Math.round((r.w / r.h) * H)));
    const c = document.createElement('canvas');
    c.width = W; c.height = H;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.fillStyle = '#fff';
    g.fillRect(0, 0, W, H);
    g.translate(W / 2, H / 2);
    g.scale(W / r.w, H / r.h);
    g.rotate(-r.a);
    g.drawImage(img, -r.cx, -r.cy);
    const px = g.getImageData(0, 0, W, H).data;
    const input = new Float32Array(3 * W * H);
    for (let i = 0; i < W * H; i++) {
      for (let k = 0; k < 3; k++) input[k * W * H + i] = (px[i * 4 + k] / 255 - 0.5) / 0.5;
    }
    const out = await e.rec.run({ [e.rec.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, H, W]) });
    const t = out[e.rec.outputNames[0]];
    const [, steps, classes] = t.dims;
    const data = t.data;
    let text = '', last = 0, score = 0, n = 0;
    for (let s = 0; s < steps; s++) {
      let best = 0, bp = -1;
      for (let k = 0; k < classes; k++) {
        const v = data[s * classes + k];
        if (v > bp) { bp = v; best = k; }
      }
      if (best !== 0 && best !== last) { text += e.dict[best - 1] || ''; score += bp; n++; }
      last = best;
    }
    return { text: text.trim(), score: n ? score / n : 0 };
  }

  window.splitsyPaddle = async function (src, limit) {
    const e = await engine();
    const img = await loadImage(src);
    const found = regions(await detect(e, img, limit || 1280));
    const lines = [];
    for (const r of found) {
      const { text, score } = await readLine(e, img, r);
      if (!text || score < 0.5) continue;
      const ca = Math.cos(r.a), sa = Math.sin(r.a);
      const corner = (u, v) => [Math.round(r.cx + u * ca - v * sa), Math.round(r.cy + u * sa + v * ca)];
      lines.push({ text, score, corners: [corner(-r.cw / 2, -r.ch / 2), corner(r.cw / 2, -r.ch / 2), corner(r.cw / 2, r.ch / 2), corner(-r.cw / 2, r.ch / 2)] });
    }
    return JSON.stringify(lines);
  };
})();
