// PDF receipts and invoices in the browser version (lib/services/pdf_web.dart).
// pdf.js (Apache-2.0) draws the pages; it is loaded from the CDN the first time
// a PDF is picked (about 1.8 MB, then kept by the browser), never before.
// Every function answers with JSON; problems come back as {"error": "..."}:
// password, wrong_password, damaged, empty, no_reader (pdf.js couldn't be
// loaded: offline or blocked; the next try loads it again).
(function () {
  const PDFJS = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/';
  // As sharp as the AI reader takes in one picture (2576 px on the long side,
  // about 3.6 million pixels), at most 4x (288 dpi) so a tiny receipt isn't
  // blown up. The preview for the bill: pages one below the other.
  const MAX_SIDE = 2576, MAX_PIXELS = 3600000, MAX_SCALE = 4, MAX_BYTES = 4800000;
  const PREVIEW_W = 1100, PREVIEW_H = 4000, GAP = 16;
  let lib = null, fresh = 0;
  const docs = new Map();

  function pdfjs() {
    if (!lib) {
      // After a worker failure pdf.js keeps that failure for good, so a later
      // try loads a new copy of it (the query makes it a new module).
      lib = import(PDFJS + 'legacy/build/pdf.min.mjs' + (fresh ? '?try=' + fresh : '')).then((m) => {
        m.GlobalWorkerOptions.workerSrc = PDFJS + 'legacy/build/pdf.worker.min.mjs';
        return m;
      });
      lib.catch(() => { lib = null; });
    }
    return lib.catch((e) => {
      throw Object.assign(new Error('pdf.js not loaded: ' + e), { name: 'NoReader' });
    });
  }

  function problem(e) {
    const name = e && e.name;
    if (name === 'NoReader') return 'no_reader';
    // pdf.js loaded, but its worker didn't (the connection went meanwhile).
    if (/fake worker failed/i.test((e && e.message) || '')) {
      lib = null;
      fresh++;
      return 'no_reader';
    }
    if (name === 'PasswordException') return e.code === 2 ? 'wrong_password' : 'password';
    if (e && /empty/i.test(e.message || '')) return 'empty';
    return 'damaged';
  }

  async function open(src, password) {
    const key = src + '\u0000' + (password || '');
    if (docs.has(key)) return docs.get(key);
    const m = await pdfjs();
    const data = new Uint8Array(await (await fetch(src)).arrayBuffer());
    if (data.length === 0) throw Object.assign(new Error('empty'), { name: 'Empty' });
    const doc = await m.getDocument({
      data,
      password: password || undefined,
      cMapUrl: PDFJS + 'cmaps/',
      cMapPacked: true,
      standardFontDataUrl: PDFJS + 'standard_fonts/',
      isEvalSupported: false,
    }).promise;
    for (const [k, d] of docs) { d.destroy(); docs.delete(k); }
    docs.set(key, doc);
    return doc;
  }

  function canvas(w, h) {
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(w));
    c.height = Math.max(1, Math.round(h));
    return c;
  }

  // Where the print is, in points: [left, top, right, bottom], or null if blank.
  async function contentBox(page) {
    const base = page.getViewport({ scale: 1 });
    const scale = Math.min(2, 1000 / Math.max(base.width, base.height));
    const vp = page.getViewport({ scale });
    const c = canvas(vp.width, vp.height);
    const g = c.getContext('2d', { willReadFrequently: true });
    await page.render({ canvasContext: g, viewport: vp }).promise;
    const { width: w, height: h } = c;
    const p = g.getImageData(0, 0, w, h).data;
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        if (Math.min(p[i], p[i + 1], p[i + 2]) < 230) {
          if (x < x0) x0 = x; if (x > x1) x1 = x;
          if (y < y0) y0 = y; if (y > y1) y1 = y;
        }
      }
    }
    if (x1 < 0) return null;
    const pad = 0.015 * Math.max(base.width, base.height);
    return [
      Math.max(0, x0 / scale - pad), Math.max(0, y0 / scale - pad),
      Math.min(base.width, (x1 + 1) / scale + pad), Math.min(base.height, (y1 + 1) / scale + pad),
    ];
  }

  function jpeg(c) {
    for (let q = 0.88; ; q -= 0.12) {
      const url = c.toDataURL('image/jpeg', q);
      if (url.length * 0.75 <= MAX_BYTES || q <= 0.5) return url;
    }
  }

  // The page's own text, in the picture's pixels, as ocr_paddle.js gives
  // lines: [{text, corners: [[x,y] x4]}], corners clockwise from where the
  // text starts.
  async function text(m, page, vp) {
    const out = [];
    const content = await page.getTextContent();
    for (const item of content.items) {
      if (!item.str || !item.str.trim()) continue;
      const t = m.Util.transform(vp.transform, item.transform);
      const fx = Math.hypot(t[0], t[1]), fy = Math.hypot(t[2], t[3]);
      if (!fx || !fy) continue;
      const ux = [t[0] / fx, t[1] / fx], up = [t[2] / fy, t[3] / fy];
      const len = item.width * vp.scale, hi = fy * 0.8, lo = fy * 0.2;
      const pt = (along, rise) => [Math.round(t[4] + ux[0] * along + up[0] * rise), Math.round(t[5] + ux[1] * along + up[1] * rise)];
      out.push({ text: item.str, corners: [pt(0, hi), pt(len, hi), pt(len, -lo), pt(0, -lo)] });
    }
    return out;
  }

  window.splitsyPdfOpen = async function (src, password) {
    try {
      const doc = await open(src, password);
      return JSON.stringify({ count: doc.numPages });
    } catch (e) {
      console.warn('PDF open', e);
      return JSON.stringify({ error: problem(e) });
    }
  };

  window.splitsyPdfRender = async function (src, password, pagesJson) {
    try {
      const m = await pdfjs();
      const doc = await open(src, password);
      const wanted = JSON.parse(pagesJson);
      const boxes = [];
      for (const n of wanted) {
        boxes.push(n >= 1 && n <= doc.numPages ? await contentBox(await doc.getPage(n)) : null);
      }
      const shown = boxes.filter(Boolean);
      const gaps = GAP * Math.max(0, shown.length - 1);
      let pw = PREVIEW_W;
      let total = shown.reduce((s, b) => s + (b[3] - b[1]) / (b[2] - b[0]) * pw, 0) + gaps;
      if (total > PREVIEW_H) {
        pw *= (PREVIEW_H - gaps) / (total - gaps);
        total = PREVIEW_H;
      }
      const preview = shown.length ? canvas(pw, total) : null;
      const pg = preview && preview.getContext('2d');
      if (pg) { pg.fillStyle = '#dcdce0'; pg.fillRect(0, 0, preview.width, preview.height); }
      let top = 0;
      const pages = [];
      for (let i = 0; i < wanted.length; i++) {
        const n = wanted[i], box = boxes[i];
        if (!box) { pages.push({ page: n, blank: true }); continue; }
        const page = await doc.getPage(n);
        const bw = box[2] - box[0], bh = box[3] - box[1];
        const s = Math.min(MAX_SIDE / Math.max(bw, bh), Math.sqrt(MAX_PIXELS / (bw * bh)), MAX_SCALE);
        const vp = page.getViewport({ scale: s, offsetX: -box[0] * s, offsetY: -box[1] * s });
        const c = canvas(bw * s, bh * s);
        await page.render({ canvasContext: c.getContext('2d'), viewport: vp }).promise;
        const ph = bh / bw * pw;
        pg.drawImage(c, 0, top, pw, ph);
        top += ph + GAP;
        pages.push({ page: n, image: jpeg(c), text: await text(m, page, vp), blank: false });
        c.width = c.height = 0;
      }
      let url = null;
      if (preview) {
        const blob = await new Promise((ok) => preview.toBlob(ok, 'image/jpeg', 0.82));
        url = URL.createObjectURL(blob);
      }
      return JSON.stringify({ pages, preview: url });
    } catch (e) {
      console.warn('PDF render', e);
      return JSON.stringify({ error: problem(e) });
    }
  };

  // Lets go of the open PDF once its pages are read.
  window.splitsyPdfClose = function () {
    for (const [k, d] of docs) { d.destroy(); docs.delete(k); }
  };
})();
