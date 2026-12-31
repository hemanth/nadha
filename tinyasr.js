/**
 * Self-contained TinyASR streaming client for Nadha (Apache-2.0, dkaraush/tinyasr / TelegramMessenger/TinyASR).
 * Uses shared WASM binaries from /ai/_shared/tinyasr/ (with GitHub raw fallback for local dev),
 * Cache API persistence for INT4 Zipformer `.tzf.gz` models, and native-rate AudioWorklet 16 kHz resampling.
 */

export const DEFAULT_WASM_BASE = '/ai/_shared/tinyasr/';
export const FALLBACK_WASM_BASE = 'https://raw.githubusercontent.com/dkaraush/tinyasr/HEAD/web/';
export const DEFAULT_MODEL_BASE = 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/';
export const DEFAULT_CACHE_NAME = 'tinyasr-models-v1';

const MODEL_INFO = {
  en: { file: 'en-ru-uk.tzf', name: 'English / Russian / Ukrainian', mb: 33.4 },
};

export function wordsToText(words) {
  if (!Array.isArray(words) || words.length === 0) return '';
  let out = '';
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (!w || !w.text) continue;
    if (w.text === '\n' || w.text === '\n\n') {
      out += w.text;
      continue;
    }
    const needsSpace = out.length > 0 && !out.endsWith('\n') && !w.join;
    out += (needsSpace ? ' ' : '') + w.text;
  }
  return out.trim();
}

async function gunzipBuffer(buf) {
  const b = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

async function fetchCachedBuffer(url, { label = url, cacheName = DEFAULT_CACHE_NAME, onProgress } = {}) {
  let cache = null;
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(cacheName);
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        onProgress?.({ file: label, loaded: 1, total: 1, progress: 100, cached: true });
        return await hit.arrayBuffer();
      }
    } catch {}
  }

  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) throw new Error(`Failed to fetch ${label} (HTTP ${res.status})`);

  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total) {
    const buf = await res.arrayBuffer();
    onProgress?.({ file: label, loaded: buf.byteLength, total: buf.byteLength, progress: 100, cached: false });
    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }));
      } catch {}
    }
    return buf;
  }

  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0;
  let lastPct = -1;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.byteLength;
    const pct = Math.min(99, Math.round((loaded / total) * 100));
    if (pct !== lastPct) {
      lastPct = pct;
      onProgress?.({ file: label, loaded, total, progress: pct, cached: false });
    }
  }
  const combined = new Uint8Array(loaded);
  let off = 0;
  for (const p of parts) {
    combined.set(p, off);
    off += p.byteLength;
  }
  onProgress?.({ file: label, loaded, total, progress: 100, cached: false });
  if (cache) {
    try {
      await cache.put(url, new Response(combined.buffer.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }));
    } catch {}
  }
  return combined.buffer;
}

async function fetchBestWasm(wasmBase, name, cacheName) {
  const bases = wasmBase === DEFAULT_WASM_BASE ? [DEFAULT_WASM_BASE, FALLBACK_WASM_BASE] : [wasmBase];
  let lastErr = null;
  for (const base of bases) {
    try {
      const relaxedBuf = await fetchCachedBuffer(`${base}${name}-relaxed.wasm`, {
        label: `${name}-relaxed.wasm`,
        cacheName,
      });
      if (WebAssembly.validate(relaxedBuf)) return relaxedBuf;
    } catch (err) {
      lastErr = err;
    }
    try {
      return await fetchCachedBuffer(`${base}${name}.wasm`, {
        label: `${name}.wasm`,
        cacheName,
      });
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error(`Could not load ${name}.wasm`);
}

const STREAM_WORKER_SOURCE = `
let x = null, MEM = null, vad = null, S = 0, M = 0;
const models = {};
const BEAM = 1;
const mem = () => new Uint8Array(MEM.buffer);
function str(p) { if (!p) return null; const m = mem(); let e = p; while (m[e]) e++; return new TextDecoder().decode(m.slice(p, e)); }
function put(b) { const p = x.tinyasr_alloc(b.length); mem().set(b, p); return [p, b.length]; }
function cstr(s) { return put(new TextEncoder().encode(s + "\\0")); }
function free([p, n]) { x.tinyasr_dealloc(p, n); }
function withPcm(a, f) {
  const p = x.tinyasr_alloc(a.length * 4);
  new Float32Array(MEM.buffer, p, a.length).set(a);
  try { return f(p); } finally { x.tinyasr_dealloc(p, a.length * 4); }
}
function stopSession() {
  if (!S) return;
  postMessage({ type: "events", ev: JSON.parse(str(x.tinyasr_session_finish(S))) });
  x.tinyasr_session_free(S);
  S = 0;
}
onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.type === "init") {
      vad = new Uint8Array(m.vad);
      const inst = new WebAssembly.Instance(new WebAssembly.Module(m.wasm), { env: { now: () => performance.now() / 1000 } });
      x = inst.exports;
      MEM = x.memory;
      postMessage({ type: "ready" });
    } else if (m.type === "model") {
      if (!models[m.file]) {
        const a = put(new Uint8Array(m.buf)), v = put(vad), err = x.tinyasr_alloc(256);
        mem()[err] = 0;
        const ptr = x.tinyasr_load(a[0], a[1], v[0], v[1], err, 256);
        free(a); free(v);
        const e = str(err); x.tinyasr_dealloc(err, 256);
        if (!ptr) throw new Error(e || "Failed to load " + m.file);
        models[m.file] = ptr;
      }
      postMessage({ type: "loaded", file: m.file });
    } else if (m.type === "start") {
      stopSession();
      M = models[m.file];
      const l = cstr(m.lang || "en"), err = x.tinyasr_alloc(512);
      mem()[err] = 0;
      S = x.tinyasr_session_new(M, l[0], x.tinyasr_clock(), BEAM, 0, err, 512);
      const e = str(err);
      free(l); x.tinyasr_dealloc(err, 512);
      if (!S) throw new Error(e || "Failed to start session");
      postMessage({ type: "started" });
    } else if (m.type === "audio") {
      if (S) {
        const res = withPcm(m.x, (p) => x.tinyasr_session_push(S, p, m.x.length));
        postMessage({ type: "events", ev: JSON.parse(str(res)) });
      }
    } else if (m.type === "stop") {
      stopSession();
      postMessage({ type: "stopped" });
    }
  } catch (err) {
    postMessage({ type: "error", text: String(err?.message || err) });
  }
};
`;

const MIC_WORKLET_SOURCE = `
class TinyAsrMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.r = sampleRate / 16000;
    this.t = 0;
    this.p = 0;
    this.q = 0;
    this.o = [];
  }
  process(inputs) {
    const c = inputs[0]?.[0];
    if (!c) return true;
    const r = this.r, n = c.length, x = new Float32Array(n);
    for (let j = 0; j < n; j++) {
      const a = j > 0 ? c[j - 1] : this.p;
      const b = c[j];
      const d = j + 1 < n ? c[j + 1] : c[j];
      x[j] = r >= 2 ? (a + b + d) / 3 : b;
    }
    let t = this.t;
    while (t < n - 1) {
      const k = Math.floor(t), f = t - k, a = k < 0 ? this.q : x[k];
      this.o.push(a + (x[k + 1] - a) * f);
      t += r;
    }
    this.t = t - n;
    this.p = c[n - 1];
    this.q = x[n - 1];
    if (this.o.length >= 640) {
      const out = Float32Array.from(this.o);
      this.o = [];
      this.port.postMessage(out, [out.buffer]);
    }
    return true;
  }
}
registerProcessor("tinyasr-mic", TinyAsrMicProcessor);
`;

export function createTinyAsrClient({
  wasmBase = DEFAULT_WASM_BASE,
  modelBase = DEFAULT_MODEL_BASE,
  cacheName = DEFAULT_CACHE_NAME,
} = {}) {
  let worker = null;
  let bootPromise = null;
  const loadedFiles = new Set();
  const pendingLoad = new Map();
  let activeCallbacks = null;
  let stopResolver = null;
  let micState = null;

  async function init(onDownloadProgress) {
    if (worker) return;
    if (bootPromise) return bootPromise;
    bootPromise = (async () => {
      const [wasmBuf, vadGz] = await Promise.all([
        fetchBestWasm(wasmBase, 'tinyasr', cacheName),
        fetchCachedBuffer(`${modelBase}silero_vad.onnx.gz`, {
          label: 'Silero VAD (1.9 MB)',
          cacheName,
          onProgress: onDownloadProgress,
        }),
      ]);
      const vadBuf = await gunzipBuffer(vadGz);
      const blobUrl = URL.createObjectURL(new Blob([STREAM_WORKER_SOURCE], { type: 'text/javascript' }));
      const w = new Worker(blobUrl);
      URL.revokeObjectURL(blobUrl);

      await new Promise((resolve, reject) => {
        w.onmessage = (ev) => {
          const m = ev.data;
          if (m.type === 'ready') {
            resolve();
          } else if (m.type === 'loaded') {
            loadedFiles.add(m.file);
            pendingLoad.get(m.file)?.resolve();
            pendingLoad.delete(m.file);
          } else if (m.type === 'events' && activeCallbacks) {
            for (const e of m.ev || []) {
              if (e.type === 'commit') activeCallbacks.onCommit?.(e.words || []);
              else if (e.type === 'replace') activeCallbacks.onReplace?.(e.words || []);
              else if (e.type === 'partial') activeCallbacks.onPartial?.(e.open || [], e.tail || []);
            }
          } else if (m.type === 'stopped') {
            stopResolver?.();
            stopResolver = null;
          } else if (m.type === 'error') {
            const err = new Error(m.text);
            for (const p of pendingLoad.values()) p.reject(err);
            pendingLoad.clear();
            activeCallbacks?.onError?.(err);
            stopResolver?.();
            stopResolver = null;
            reject(err);
          }
        };
        w.onerror = (e) => reject(new Error(e.message || 'TinyASR worker error'));
        w.postMessage({ type: 'init', wasm: wasmBuf, vad: vadBuf }, [wasmBuf, vadBuf]);
      });
      worker = w;
    })();
    try {
      await bootPromise;
    } catch (err) {
      bootPromise = null;
      throw err;
    }
  }

  async function ensureLanguage(lang = 'en', onDownloadProgress) {
    await init(onDownloadProgress);
    const info = MODEL_INFO.en;
    if (loadedFiles.has(info.file)) return { file: info.file, langCode: lang || 'en', info };

    const gzBuf = await fetchCachedBuffer(`${modelBase}${info.file}.gz`, {
      label: `TinyASR ${info.name} (${info.mb} MB)`,
      cacheName,
      onProgress: onDownloadProgress,
    });
    const rawBuf = await gunzipBuffer(gzBuf);
    await new Promise((resolve, reject) => {
      pendingLoad.set(info.file, { resolve, reject });
      worker.postMessage({ type: 'model', file: info.file, buf: rawBuf }, [rawBuf]);
    });
    return { file: info.file, langCode: lang || 'en', info };
  }

  async function startMic({ lang = 'en', onCommit, onReplace, onPartial, onError, onDownloadProgress } = {}) {
    const resolved = await ensureLanguage(lang, onDownloadProgress);
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const ctx = new AudioContext();
    const workletUrl = URL.createObjectURL(new Blob([MIC_WORKLET_SOURCE], { type: 'text/javascript' }));
    await ctx.audioWorklet.addModule(workletUrl);
    URL.revokeObjectURL(workletUrl);

    activeCallbacks = { onCommit, onReplace, onPartial, onError };
    worker.postMessage({ type: 'start', file: resolved.file, lang: resolved.langCode });

    const src = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, 'tinyasr-mic');
    node.port.onmessage = (ev) => {
      if (worker && micState) {
        const chunk = ev.data;
        worker.postMessage({ type: 'audio', x: chunk }, [chunk.buffer]);
      }
    };
    src.connect(node);
    if (ctx.state === 'suspended') await ctx.resume();
    micState = { stream, ctx, node };
    return resolved;
  }

  async function stopMic() {
    if (micState) {
      const m = micState;
      micState = null;
      try { m.node.disconnect(); } catch {}
      try { m.stream.getTracks().forEach((t) => t.stop()); } catch {}
      try { await m.ctx.close(); } catch {}
    }
    if (worker) {
      await new Promise((resolve) => {
        stopResolver = resolve;
        worker.postMessage({ type: 'stop' });
        setTimeout(() => {
          if (stopResolver === resolve) {
            stopResolver = null;
            resolve();
          }
        }, 3000);
      });
    }
    activeCallbacks = null;
  }

  return { init, ensureLanguage, startMic, stopMic };
}
