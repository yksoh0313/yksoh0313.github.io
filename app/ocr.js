// Backup receipt text reading for the browser version, used when the
// PaddleOCR reader (ocr_paddle.js) can't load. Tesseract.js runs on the device;
// the first use downloads it and the English + Chinese models (about 8 MB).
(function () {
  const VERSION = '5.1.1';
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

  function worker() {
    if (!ready) {
      ready = (async () => {
        if (!window.Tesseract) await loadScript(`https://cdn.jsdelivr.net/npm/tesseract.js@${VERSION}/dist/tesseract.min.js`);
        return Tesseract.createWorker('eng+chi_sim', 1);
      })();
      ready.catch(() => { ready = null; });
    }
    return ready;
  }

  function loadImage(src) {
    return new Promise((ok, bad) => {
      const i = new Image();
      i.onload = () => ok(i);
      i.onerror = () => bad(new Error('Could not open the photo'));
      i.src = src;
    });
  }

  // Grey, contrast stretched, long side about 2000 px: thermal receipts are
  // faint and photos small, and Tesseract reads far better this way.
  async function prepare(src) {
    const img = await loadImage(src);
    const scale = Math.min(2, 2000 / Math.max(img.width, img.height));
    const c = document.createElement('canvas');
    c.width = Math.round(img.width * scale);
    c.height = Math.round(img.height * scale);
    const g = c.getContext('2d', { willReadFrequently: true });
    g.drawImage(img, 0, 0, c.width, c.height);
    const d = g.getImageData(0, 0, c.width, c.height);
    const p = d.data;
    const hist = new Array(256).fill(0);
    for (let i = 0; i < p.length; i += 4) {
      const y = (p[i] * 299 + p[i + 1] * 587 + p[i + 2] * 114) / 1000 | 0;
      p[i] = y;
      hist[y]++;
    }
    const n = p.length / 4;
    let lo = 0, hi = 255, acc = 0;
    while (lo < 254 && (acc += hist[lo]) < n * 0.02) lo++;
    acc = 0;
    while (hi > lo + 1 && (acc += hist[hi]) < n * 0.10) hi--;
    for (let i = 0; i < p.length; i += 4) {
      let y = (p[i] - lo) * 255 / Math.max(1, hi - lo);
      y = y < 0 ? 0 : y > 255 ? 255 : y;
      p[i] = p[i + 1] = p[i + 2] = y;
    }
    g.putImageData(d, 0, 0);
    return c;
  }

  const prepared = new Map();

  // Returns JSON: [{text, bbox:{x0,y0,x1,y1}, baseline:{x0,y0,x1,y1}}].
  // psm 4 = one column of varying sizes (receipts), 11 = sparse text
  // (screenshots of bookings and e-receipts).
  window.splitsyOcr = async function (src, psm) {
    const w = await worker();
    if (!prepared.has(src)) {
      prepared.clear();
      prepared.set(src, await prepare(src));
    }
    await w.setParameters({ preserve_interword_spaces: '1', tessedit_pageseg_mode: String(psm) });
    const { data } = await w.recognize(prepared.get(src));
    return JSON.stringify(data.lines.map((l) => ({ text: l.text, bbox: l.bbox, baseline: l.baseline })));
  };

  // The photo as a JPEG of at most `max` px on the long side, base64 without
  // the data: prefix, for the AI reader on the server.
  window.splitsyJpeg = async function (src, max) {
    const img = await loadImage(src);
    const scale = Math.min(1, max / Math.max(img.width, img.height));
    const c = document.createElement('canvas');
    c.width = Math.round(img.width * scale);
    c.height = Math.round(img.height * scale);
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.85).split(',')[1];
  };
})();
