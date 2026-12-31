/**
 * Nadha LLM Engine
 * Modes:
 *   - auto: Chrome Built-in Gemini Nano (0 MB) -> Gemma 3 270M WebGPU (276 MB)
 *   - gemma4-e2b: Gemma 4 E2B WebGPU (1.91 GB, litert-community/gemma-4-E2B-it-litert-lm)
 *   - gemma3-270m: Gemma 3 270M WebGPU (276 MB, /ai/llm-inference/gemma3-270m-it-q8-web.task)
 *   - chrome-ai: Chrome Built-in Gemini Nano (LanguageModel API)
 */

const MEDIAPIPE_ESM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-genai/+esm';
const MEDIAPIPE_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-genai@latest/wasm';

const GEMMA3_270M_PATHS = [
  '/ai/llm-inference/gemma3-270m-it-q8-web.task',
  'https://h3manth.com/ai/llm-inference/gemma3-270m-it-q8-web.task',
];

const GEMMA4_E2B_URL =
  'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-web.task';

const SYSTEM_PROMPT = `You are Nadha, an intelligent and concise on-device voice assistant.
Respond in 1 to 3 natural spoken sentences.
Use plain prose only: no markdown, no bullet points, no asterisks, no emojis.
Answer directly without filler phrases like "Sure!" or "Here is".
If you are unsure, say so briefly.`;

export const LLM_MODES = [
  { id: 'auto', label: 'Auto (Gemini Nano / Gemma 3)' },
  { id: 'gemma4-e2b', label: 'Gemma 4 E2B (1.9 GB WebGPU)' },
  { id: 'gemma3-270m', label: 'Gemma 3 270M (276 MB WebGPU)' },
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

function stripThinkingAndTokens(raw) {
  if (!raw) return '';
  return raw
    .replace(/<\|thought>[\s\S]*?<thought\|>/g, '')
    .replace(/<\|thought>[\s\S]*$/g, '')
    .replace(/<turn\|>/g, '')
    .replace(/<end_of_turn>/g, '')
    .replace(/<start_of_turn>\s*model\s*/g, '')
    .replace(/<\|turn>\s*model\s*/g, '')
    .replace(/[*_`#]/g, '')
    .trim();
}

function buildGemma3Prompt(history, userText) {
  const turns = history.slice(-4);
  let out = '';
  for (let i = 0; i < turns.length; i++) {
    const t = turns[i];
    if (t.role === 'user') {
      const prefix = i === 0 ? `${SYSTEM_PROMPT}\n\n` : '';
      out += `<start_of_turn>user\n${prefix}${t.text}<end_of_turn>\n`;
    } else {
      out += `<start_of_turn>model\n${t.text}<end_of_turn>\n`;
    }
  }
  const sysPrefix = turns.length === 0 ? `${SYSTEM_PROMPT}\n\n` : '';
  out += `<start_of_turn>user\n${sysPrefix}${userText}<end_of_turn>\n<start_of_turn>model\n`;
  return out;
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

export function createNadhaLlm() {
  let activeBackend = null; // 'chrome-ai' | 'gemma3-270m' | 'gemma4-e2b'
  let activeLabel = '';
  let builtinSession = null;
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
    if (mpEngine) {
      try {
        mpEngine.close?.();
      } catch {}
      mpEngine = null;
    }
    activeBackend = null;
    activeLabel = '';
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

  async function getMediaPipe() {
    const mod = await import(/* @vite-ignore */ MEDIAPIPE_ESM);
    const { FilesetResolver, LlmInference } = mod;
    if (!filesetCache) {
      filesetCache = await FilesetResolver.forGenAiTasks(MEDIAPIPE_WASM);
    }
    return { fileset: filesetCache, LlmInference };
  }

  async function loadMediaPipeModel(kind, onStatus, gen) {
    const isGemma4 = kind === 'gemma4-e2b';
    const displayName = isGemma4 ? 'Gemma 4 E2B' : 'Gemma 3 270M';
    const sizeLabel = isGemma4 ? '1.9 GB' : '276 MB';
    onStatus?.({ progress: 12, label: `Loading ${displayName} (${sizeLabel} WebGPU)...` });

    const { fileset, LlmInference } = await getMediaPipe();
    if (gen !== loadGeneration) return null;

    const candidates = isGemma4 ? [GEMMA4_E2B_URL] : GEMMA3_270M_PATHS;
    let lastErr = null;
    for (const modelAssetPath of candidates) {
      try {
        onStatus?.({ progress: 25, label: `Fetching ${displayName} (${sizeLabel})...` });
        const engine = await LlmInference.createFromOptions(fileset, {
          baseOptions: { modelAssetPath },
          maxTokens: isGemma4 ? 2048 : 1024,
          temperature: 0.7,
          topK: 40,
        });
        if (gen !== loadGeneration) {
          try { engine.close?.(); } catch {}
          return null;
        }
        mpEngine = engine;
        activeBackend = kind;
        activeLabel = displayName;
        onStatus?.({ progress: 100, label: `${displayName} ready` });
        return { backend: activeBackend, label: activeLabel };
      } catch (err) {
        lastErr = err;
      }
    }
    throw lastErr || new Error(`Could not load ${displayName}`);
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
          console.warn('[Nadha LLM] Gemini Nano init failed, falling back to Gemma 3 270M:', err);
        }
      } else if (mode === 'chrome-ai') {
        throw new Error('Chrome Built-in Gemini Nano is not available on this device.');
      }
      return await loadMediaPipeModel('gemma3-270m', onStatus, gen);
    }

    if (mode === 'gemma4-e2b') {
      return await loadMediaPipeModel('gemma4-e2b', onStatus, gen);
    }

    return await loadMediaPipeModel('gemma3-270m', onStatus, gen);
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
          // Newer Chrome returns incremental chunks; older versions return cumulative text
          if (latest && chunk.startsWith(latest)) latest = chunk;
          else latest += chunk;
          const cleaned = stripThinkingAndTokens(latest);
          if (cleaned) onPartial?.(cleaned);
        }
        rawReply = latest;
      } else {
        rawReply = await builtinSession.prompt(cleanedInput);
      }
    } else if (mpEngine) {
      const prompt =
        activeBackend === 'gemma4-e2b'
          ? buildGemma4Prompt(history, cleanedInput)
          : buildGemma3Prompt(history, cleanedInput);

      let accum = '';
      await new Promise((resolve, reject) => {
        try {
          mpEngine.generateResponse(prompt, (partial, done) => {
            if (typeof partial === 'string') {
              accum += partial;
              const cleaned = stripThinkingAndTokens(accum);
              if (cleaned) onPartial?.(cleaned);
            }
            if (done) resolve();
          });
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
