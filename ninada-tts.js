/**
 * Nadha TTS backed by Ninada 24 kHz English neural voice (21.7 MB mobile ONNX).
 * Replaces 262.8 MB FP32 Supertonic + 6 blocking pre-baked acknowledgment clips.
 */

import * as ort from 'onnxruntime-web';

const NINADA_CACHE = 'ninada-onnx-v5.1.2';
const NINADA_MODEL_URL =
  'https://huggingface.co/gnumanth/ninada/resolve/main/onnx_mobile/en_female.onnx?v=5.1.2';
const NINADA_MODULE_URLS = [
  '/ai/ninada/ninada.mjs',
  'https://h3manth.com/ai/ninada/ninada.mjs',
];

let synth = null;
let ready = false;
let loadingPromise = null;

async function fetchCachedBytes(url, onProgress) {
  let cache = null;
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(NINADA_CACHE);
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        const buf = await hit.arrayBuffer();
        onProgress?.(100, 'Ninada 24k (cached)');
        return new Uint8Array(buf);
      }
    } catch {
      // Cache API optional
    }
  }

  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) throw new Error(`Ninada voice download failed (HTTP ${res.status})`);

  const total = Number(res.headers.get('content-length')) || 22735530;
  if (!res.body) {
    const buf = await res.arrayBuffer();
    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }));
      } catch {}
    }
    onProgress?.(100, 'Ninada 24k ready');
    return new Uint8Array(buf);
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastPct = -1;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const pct = Math.min(99, Math.round((loaded / total) * 100));
    if (pct !== lastPct) {
      lastPct = pct;
      onProgress?.(pct, `Ninada 24k (${pct}%)`);
    }
  }
  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(merged.buffer.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }),
      );
    } catch {}
  }
  onProgress?.(100, 'Ninada 24k ready');
  return merged;
}

async function importNinadaModule() {
  let lastErr = null;
  for (const url of NINADA_MODULE_URLS) {
    try {
      return await import(/* @vite-ignore */ url);
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error('Could not load ninada.mjs');
}

export async function initNinadaTTS(onProgress) {
  if (ready && synth) return true;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    try {
      onProgress?.(5, 'Ninada 24k (21.7 MB)...');
      const [ninadaMod, modelBytes] = await Promise.all([
        importNinadaModule(),
        fetchCachedBytes(NINADA_MODEL_URL, onProgress),
      ]);
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      synth = await ninadaMod.ninada('en', { ort, session, voice: 'female' });
      ready = true;
      onProgress?.(100, 'Ninada 24k ready');
      return true;
    } catch (err) {
      console.warn('[Nadha TTS] Ninada unavailable, using browser SpeechSynthesis:', err);
      ready = false;
      return false;
    } finally {
      loadingPromise = null;
    }
  })();

  return loadingPromise;
}

export async function synthesizeWav(text) {
  if (!ready || !synth || !text?.trim()) return null;
  const { wav } = await synth.synthesize(text.trim(), { lang: 'en', voice: 'female' });
  const blob = new Blob([wav], { type: 'audio/wav' });
  return { url: URL.createObjectURL(blob) };
}

export function isNinadaReady() {
  return ready && Boolean(synth);
}
