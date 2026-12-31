/**
 * Nadha LLM Engine
 * Modes:
 *   - auto: Chrome Built-in Gemini Nano (0 MB) -> LFM2.5-350M (243 MB WebGPU f16 / 280 MB q4 WebGPU or WASM)
 *   - lfm25-350m: Liquid AI LFM2.5-350M ONNX (243 MB mobile-friendly, WebGPU + WASM fallback)
 *   - bonsai-1.7b: PrismML Bonsai 1.7B 1-bit ONNX (277 MB WebGPU)
 *   - gemma4-e2b: Gemma 4 E2B WebGPU (1.91 GB, litert-community/gemma-4-E2B-it-litert-lm)
 */

const TRANSFORMERS_ESM = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4/+esm';
const MEDIAPIPE_ESM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-genai/+esm';
const MEDIAPIPE_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-genai@latest/wasm';

const LFM25_350M_REPO = 'onnx-community/LFM2.5-350M-ONNX';
const BONSAI_17B_REPO = 'onnx-community/Bonsai-1.7B-ONNX';
const GEMMA4_E2B_URL =
  'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-web.task';

const SYSTEM_PROMPT = `You are Nadha, an intelligent and concise on-device voice assistant.
Respond in 1 to 3 natural spoken sentences.
Use plain prose only: no markdown, no bullet points, no asterisks, no emojis.
Answer directly without filler phrases like "Sure!" or "Here is".
If you are unsure, say so briefly.`;

export const LLM_MODES = [
  { id: 'auto', label: 'Auto (Gemini Nano / LFM2.5-350M)' },
  { id: 'lfm25-350m', label: 'LFM2.5-350M (243 MB Mobile)' },
  { id: 'bonsai-1.7b', label: 'Bonsai 1.7B 1-bit (277 MB WebGPU)' },
  { id: 'gemma4-e2b', label: 'Gemma 4 E2B (1.9 GB WebGPU)' },
];

export async function detectBuiltinAi() {
  try {
    if (typeof LanguageModel !== 'undefined' && typeof LanguageModel.availability === 'function') {
      const status = await LanguageModel.availability({
        expectedInputs: [{ type: 'text', languages: ['en'] }],
        expectedOutputs: [{ type: 'text', languages: ['en'] }],
      });
      if (status === 'available' || status === 'readily') return 'global';
    }
    if (window.ai?.languageModel) {
      const caps =
        typeof window.ai.languageModel.capabilities === 'function'
          ? await window.ai.languageModel.capabilities()
          : { available: 'readily' };
      if (caps.available && caps.available !== 'no' && caps.available !== 'after-download') {
        return 'window.ai';
      }
    }
  } catch {
    // Built-in AI not enabled in this browser
  }
  return null;
}

export async function detectWebGpu() {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    return { supported: false, hasF16: false };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { supported: false, hasF16: false };
    const hasF16 = Boolean(adapter.features && adapter.features.has('shader-f16'));
    return { supported: true, hasF16 };
  } catch {
    return { supported: false, hasF16: false };
  }
}

function stripThinkingAndTokens(raw) {
  if (!raw) return '';
  return raw
    .replace(/<\|thought>[\s\S]*?<thought\|>/g, '')
    .replace(/<\|thought>[\s\S]*$/g, '')
    .replace(/<think>[\s\S]*?<\/think>/g, '')
    .replace(/<think>[\s\S]*$/g, '')
    .replace(/<turn\|>/g, '')
    .replace(/<\|turn>\s*model\s*/g, '')
    .replace(/<\|im_end\|>/g, '')
    .replace(/[*_`#]/g, '')
    .trim();
}

function buildGemma4Prompt(history, userText) {
  const turns = history.slice(-4);
  let out = `<|turn>system\n${SYSTEM_PROMPT}<turn|>\n`;
  for (const t of turns) {
    const role = t.role === 'user' ? 'user' : 'model';
    out += `<|turn>${role}\n${t.text}<turn|>\n`;
  }
  out += `<|turn>user\n${userText}<turn|>\n<|turn>model\n<|thought>\n<thought|>`;
  return out;
}

function buildMessages(history, userText) {
  const turns = history.slice(-4);
  const messages = [{ role: 'system', content: SYSTEM_PROMPT }];
  for (const t of turns) {
    messages.push({ role: t.role === 'user' ? 'user' : 'assistant', content: t.text });
  }
  messages.push({ role: 'user', content: userText });
  return messages;
}

function makeProgressAdapter(displayName, onStatus) {
  const fileProgress = new Map();
  return (evt) => {
    if (!evt) return;
    if (evt.status === 'progress' && evt.file) {
      const pct = typeof evt.progress === 'number' ? evt.progress : 0;
      fileProgress.set(evt.file, pct);
      let sum = 0;
      for (const v of fileProgress.values()) sum += v;
      const avg = Math.min(99, Math.max(5, Math.round(sum / fileProgress.size)));
      onStatus?.({ progress: avg, label: `${displayName} (${avg}%)` });
    } else if (evt.status === 'ready') {
      onStatus?.({ progress: 100, label: `${displayName} ready` });
    }
  };
}

export function createNadhaLlm() {
  let activeBackend = null; // 'chrome-ai' | 'lfm25-350m' | 'bonsai-1.7b' | 'gemma4-e2b'
  let activeLabel = '';
  let builtinSession = null;
  let tfGenerator = null;
  let tfModCache = null;
  let mpEngine = null;
  let filesetCache = null;
  let history = [];
  let loadGeneration = 0;

  async function disposeActive() {
    if (builtinSession) {
      try {
        builtinSession.destroy?.();
      } catch {}
      builtinSession = null;
    }
    if (tfGenerator) {
      try {
        await tfGenerator.dispose?.();
      } catch {}
      tfGenerator = null;
    }
    if (mpEngine) {
      try {
        mpEngine.close?.();
      } catch {}
      mpEngine = null;
    }
    activeBackend = null;
    activeLabel = '';
  }

  async function getTransformers() {
    if (!tfModCache) {
      tfModCache = await import(/* @vite-ignore */ TRANSFORMERS_ESM);
    }
    return tfModCache;
  }

  async function getMediaPipe() {
    const mod = await import(/* @vite-ignore */ MEDIAPIPE_ESM);
    const { FilesetResolver, LlmInference } = mod;
    if (!filesetCache) {
      filesetCache = await FilesetResolver.forGenAiTasks(MEDIAPIPE_WASM);
    }
    return { fileset: filesetCache, LlmInference };
  }

  async function loadBuiltinAi(apiMode, onStatus) {
    onStatus?.({ progress: 40, label: 'Starting Gemini Nano...' });
    let sess = null;
    if (apiMode === 'global') {
      sess = await LanguageModel.create({
        systemPrompt: SYSTEM_PROMPT,
        expectedInputs: [{ type: 'text', languages: ['en'] }],
        expectedOutputs: [{ type: 'text', languages: ['en'] }],
      });
    } else {
      sess = await window.ai.languageModel.create({
        systemPrompt: SYSTEM_PROMPT,
      });
    }
    builtinSession = sess;
    activeBackend = 'chrome-ai';
    activeLabel = 'Gemini Nano';
    onStatus?.({ progress: 100, label: 'Gemini Nano ready (0 MB)' });
    return { backend: activeBackend, label: activeLabel };
  }

  async function loadLfm25(onStatus, gen) {
    const gpu = await detectWebGpu();
    if (gen !== loadGeneration) return null;
    const device = gpu.supported ? 'webgpu' : 'wasm';
    const dtype = gpu.supported && gpu.hasF16 ? 'q4f16' : 'q4';
    const sizeHint = dtype === 'q4f16' ? '243 MB' : '280 MB';
    const displayName = `LFM2.5-350M (${device.toUpperCase()})`;
    onStatus?.({ progress: 8, label: `Loading LFM2.5-350M (${sizeHint} ${device.toUpperCase()})...` });

    const { pipeline } = await getTransformers();
    if (gen !== loadGeneration) return null;

    const pipe = await pipeline('text-generation', LFM25_350M_REPO, {
      device,
      dtype,
      progress_callback: makeProgressAdapter('LFM2.5-350M', onStatus),
    });
    if (gen !== loadGeneration) {
      try { await pipe.dispose?.(); } catch {}
      return null;
    }
    tfGenerator = pipe;
    activeBackend = 'lfm25-350m';
    activeLabel = displayName;
    onStatus?.({ progress: 100, label: displayName });
    return { backend: activeBackend, label: activeLabel };
  }

  async function loadBonsai17B(onStatus, gen) {
    const gpu = await detectWebGpu();
    if (gen !== loadGeneration) return null;
    if (!gpu.supported) {
      throw new Error('Bonsai 1.7B 1-bit requires WebGPU. Switch to LFM2.5-350M on CPU/mobile browsers without WebGPU.');
    }
    const displayName = 'Bonsai 1.7B 1-bit';
    onStatus?.({ progress: 8, label: `Loading ${displayName} (277 MB WebGPU)...` });

    const { pipeline } = await getTransformers();
    if (gen !== loadGeneration) return null;

    const pipe = await pipeline('text-generation', BONSAI_17B_REPO, {
      device: 'webgpu',
      dtype: 'q1',
      progress_callback: makeProgressAdapter(displayName, onStatus),
    });
    if (gen !== loadGeneration) {
      try { await pipe.dispose?.(); } catch {}
      return null;
    }
    tfGenerator = pipe;
    activeBackend = 'bonsai-1.7b';
    activeLabel = displayName;
    onStatus?.({ progress: 100, label: displayName });
    return { backend: activeBackend, label: activeLabel };
  }

  async function loadGemma4E2B(onStatus, gen) {
    const displayName = 'Gemma 4 E2B';
    onStatus?.({ progress: 12, label: `Loading ${displayName} (1.9 GB WebGPU)...` });

    const { fileset, LlmInference } = await getMediaPipe();
    if (gen !== loadGeneration) return null;

    onStatus?.({ progress: 25, label: `Fetching ${displayName} (1.9 GB)...` });
    const engine = await LlmInference.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: GEMMA4_E2B_URL },
      maxTokens: 2048,
      temperature: 0.7,
      topK: 40,
    });
    if (gen !== loadGeneration) {
      try { engine.close?.(); } catch {}
      return null;
    }
    mpEngine = engine;
    activeBackend = 'gemma4-e2b';
    activeLabel = displayName;
    onStatus?.({ progress: 100, label: `${displayName} ready` });
    return { backend: activeBackend, label: activeLabel };
  }

  async function load(mode = 'auto', onStatus) {
    const gen = ++loadGeneration;
    await disposeActive();
    history = [];

    if (mode === 'auto' || mode === 'chrome-ai') {
      const apiMode = await detectBuiltinAi();
      if (gen !== loadGeneration) return null;
      if (apiMode) {
        try {
          return await loadBuiltinAi(apiMode, onStatus);
        } catch (err) {
          if (mode === 'chrome-ai') throw err;
          console.warn('[Nadha LLM] Gemini Nano init failed, falling back to LFM2.5-350M:', err);
        }
      } else if (mode === 'chrome-ai') {
        throw new Error('Chrome Built-in Gemini Nano is not available on this device.');
      }
      return await loadLfm25(onStatus, gen);
    }

    if (mode === 'bonsai-1.7b') {
      return await loadBonsai17B(onStatus, gen);
    }

    if (mode === 'gemma4-e2b') {
      return await loadGemma4E2B(onStatus, gen);
    }

    return await loadLfm25(onStatus, gen);
  }

  async function generate(userText, onPartial) {
    const cleanedInput = (userText || '').trim();
    if (!cleanedInput) return '';
    if (!activeBackend) throw new Error('LLM is still loading.');

    let rawReply = '';

    if (activeBackend === 'chrome-ai' && builtinSession) {
      if (typeof builtinSession.promptStreaming === 'function') {
        const stream = builtinSession.promptStreaming(cleanedInput);
        let latest = '';
        for await (const chunk of stream) {
          if (latest && chunk.startsWith(latest)) latest = chunk;
          else latest += chunk;
          const cleaned = stripThinkingAndTokens(latest);
          if (cleaned) onPartial?.(cleaned);
        }
        rawReply = latest;
      } else {
        rawReply = await builtinSession.prompt(cleanedInput);
      }
    } else if ((activeBackend === 'lfm25-350m' || activeBackend === 'bonsai-1.7b') && tfGenerator) {
      const { TextStreamer } = await getTransformers();
      const messages = buildMessages(history, cleanedInput);
      let accum = '';
      const streamer = new TextStreamer(tfGenerator.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text) => {
          accum += text;
          const cleaned = stripThinkingAndTokens(accum);
          if (cleaned) onPartial?.(cleaned);
        },
      });
      const output = await tfGenerator(messages, {
        max_new_tokens: 160,
        do_sample: true,
        temperature: 0.7,
        streamer,
      });
      const last = output?.[0]?.generated_text;
      if (Array.isArray(last)) {
        rawReply = last.at(-1)?.content || accum;
      } else {
        rawReply = accum || (typeof last === 'string' ? last : '');
      }
    } else if (mpEngine) {
      const prompt = buildGemma4Prompt(history, cleanedInput);
      let accum = '';
      await new Promise((resolve, reject) => {
        try {
          const maybePromise = mpEngine.generateResponse(prompt, (partial, done) => {
            if (typeof partial === 'string') {
              accum += partial;
              const cleaned = stripThinkingAndTokens(accum);
              if (cleaned) onPartial?.(cleaned);
            }
            if (done) resolve();
          });
          if (maybePromise && typeof maybePromise.then === 'function') {
            maybePromise.then(resolve, reject);
          }
        } catch (err) {
          reject(err);
        }
      });
      rawReply = accum;
    }

    const finalText = stripThinkingAndTokens(rawReply);
    if (finalText) {
      history.push({ role: 'user', text: cleanedInput });
      history.push({ role: 'model', text: finalText });
      if (history.length > 8) history = history.slice(-8);
    }
    return finalText;
  }

  return {
    load,
    switchModel: load,
    generate,
    getBackend: () => activeBackend,
    getLabel: () => activeLabel,
    isReady: () => Boolean(activeBackend),
    resetHistory: () => {
      history = [];
    },
    dispose: disposeActive,
  };
}
