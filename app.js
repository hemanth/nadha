/**
 * Nadha - On-Device Voice Assistant
 *
 * STT: TinyASR WASM streaming (865 KB Rust WASM + 33.4 MB INT4 Zipformer + Silero VAD)
 * LLM: Auto (Chrome Gemini Nano 0 MB -> LFM2.5-350M 243 MB mobile), Bonsai 1.7B 1-bit (277 MB), or Gemma 4 E2B (1.91 GB)
 * TTS: Ninada 24 kHz English neural voice (21.7 MB mobile ONNX) with SpeechSynthesis fallback
 */

import { createNadhaLlm } from './llm-engine.js';
import { initNinadaTTS, synthesizeWav, isNinadaReady } from './ninada-tts.js';
import {
  initWhisperSTT,
  startContinuousListening,
  stopContinuousListening,
  isListening,
} from './whisper-stt.js';

const llm = createNadhaLlm();

const state = {
  sttReady: false,
  llmReady: false,
  ttsReady: false,
  isListening: false,
  isProcessing: false,
  isSpeaking: false,
  llmLabel: 'Loading...',
  sttLabel: 'Loading...',
  ttsLabel: 'Browser voice',
  loadProgress: { llm: 0, stt: 0, tts: 0 },
};

const elements = {
  status: document.getElementById('status'),
  statusText: document.getElementById('status-text'),
  userText: document.getElementById('user-text'),
  aiText: document.getElementById('ai-text'),
  voiceBtn: document.getElementById('voice-btn'),
  waveform: document.getElementById('waveform'),
  hint: document.getElementById('hint'),
  llmSelect: document.getElementById('llm-select'),
  stackInfo: document.getElementById('stack-info'),
  progressWrap: document.getElementById('inline-loading'),
  progressBar: document.getElementById('progress'),
  progressText: document.getElementById('progress-text'),
};

function setStatus(status, text) {
  elements.status.className = `status ${status}`;
  elements.statusText.textContent = text;
  elements.voiceBtn.className = `voice-btn ${status}`;
  if (elements.waveform) {
    elements.waveform.classList.toggle('active', status === 'listening' || status === 'speaking');
  }
}

function renderStackInfo() {
  if (elements.stackInfo) {
    elements.stackInfo.textContent = `${state.llmLabel} · ${state.sttLabel} · ${state.ttsLabel}`;
  }
  const avg = Math.round(
    (state.loadProgress.llm + state.loadProgress.stt + state.loadProgress.tts) / 3,
  );
  if (elements.progressBar) {
    elements.progressBar.style.width = `${Math.min(100, avg)}%`;
  }
  const allDone = state.llmReady && state.sttReady && state.loadProgress.tts >= 100;
  if (elements.progressWrap) {
    elements.progressWrap.classList.toggle('done', allDone);
  }
  if (elements.progressText && !allDone) {
    elements.progressText.textContent = `${Math.min(100, avg)}%`;
  }
  if (elements.voiceBtn) {
    elements.voiceBtn.disabled = !(state.llmReady && state.sttReady);
  }
}

let currentAudio = null;

function stopPlayback() {
  if (currentAudio) {
    try {
      currentAudio.pause();
    } catch {}
    currentAudio = null;
  }
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }
  state.isSpeaking = false;
}

async function speakText(text) {
  if (!text?.trim()) return;
  if (isListening()) {
    stopContinuousListening();
    state.isListening = false;
  }

  state.isSpeaking = true;
  setStatus('speaking', 'Speaking...');

  try {
    if (isNinadaReady()) {
      const audio = await synthesizeWav(text);
      if (audio) {
        await new Promise((resolve) => {
          currentAudio = new Audio(audio.url);
          currentAudio.onended = () => {
            URL.revokeObjectURL(audio.url);
            currentAudio = null;
            resolve();
          };
          currentAudio.onerror = () => {
            URL.revokeObjectURL(audio.url);
            currentAudio = null;
            resolve();
          };
          currentAudio.play().catch(() => {
            URL.revokeObjectURL(audio.url);
            currentAudio = null;
            resolve();
          });
        });
        state.isSpeaking = false;
        return;
      }
    }
  } catch (err) {
    console.warn('[Nadha TTS] Ninada synth error, falling back:', err);
  }

  // Fallback to browser SpeechSynthesis while Ninada downloads or on error
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    await new Promise((resolve) => {
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.02;
      utter.onend = resolve;
      utter.onerror = resolve;
      window.speechSynthesis.speak(utter);
    });
  }
  state.isSpeaking = false;
}

async function processWithLLM(userInput) {
  if (!state.llmReady || state.isProcessing) return;

  state.isProcessing = true;
  setStatus('thinking', 'Thinking...');
  elements.aiText.textContent = '';

  try {
    const reply = await llm.generate(userInput, (partial) => {
      elements.aiText.textContent = partial;
    });
    const finalText = (reply || elements.aiText.textContent || '').trim();
    elements.aiText.textContent = finalText;

    if (finalText) {
      await speakText(finalText);
    }
  } catch (err) {
    console.error('[Nadha] LLM error:', err);
    elements.aiText.textContent = err?.message || 'Generation failed.';
  } finally {
    state.isProcessing = false;
    if (state.sttReady && !state.isSpeaking) {
      startAlwaysOnListening();
    } else {
      setStatus('idle', 'Tap to speak');
    }
  }
}

function startAlwaysOnListening() {
  if (!state.sttReady || state.isProcessing) return;
  state.isListening = true;
  setStatus('listening', 'Listening...');

  startContinuousListening({
    onInterim: (text) => {
      elements.userText.textContent = text;
      setStatus('listening', 'Listening...');
    },
    onFinal: async (text) => {
      const cleaned = (text || '').trim();
      if (!cleaned || state.isProcessing) return;
      elements.userText.textContent = cleaned;
      stopContinuousListening();
      state.isListening = false;
      await processWithLLM(cleaned);
    },
    onError: (err) => {
      console.error('[Nadha] STT error:', err);
      state.isListening = false;
      if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
        setStatus('idle', 'Mic blocked');
      } else {
        setStatus('idle', 'Tap to speak');
      }
    },
  });
}

window.toggleVoice = function toggleVoice() {
  if (!(state.llmReady && state.sttReady)) return;
  if (elements.hint) elements.hint.classList.add('hidden');

  if (state.isSpeaking) {
    stopPlayback();
    setStatus('idle', 'Tap to speak');
    return;
  }

  if (isListening()) {
    stopContinuousListening();
    state.isListening = false;
    setStatus('idle', 'Tap to speak');
  } else if (!state.isProcessing) {
    startAlwaysOnListening();
  }
};

async function loadSelectedLlm(mode) {
  state.llmReady = false;
  state.loadProgress.llm = 5;
  const loadingNames = {
    'lfm25-350m': 'LFM2.5-350M...',
    'bonsai-1.7b': 'Bonsai 1.7B 1-bit...',
    'gemma4-e2b': 'Gemma 4 E2B...',
  };
  state.llmLabel = loadingNames[mode] || 'Detecting LLM...';
  renderStackInfo();
  if (elements.llmSelect) elements.llmSelect.disabled = true;
  setStatus('thinking', `Loading ${loadingNames[mode]?.replace('...', '') || 'LLM'}...`);

  try {
    const info = await llm.load(mode, ({ progress, label }) => {
      state.loadProgress.llm = progress;
      state.llmLabel = label;
      renderStackInfo();
    });
    if (info) {
      state.llmReady = true;
      state.loadProgress.llm = 100;
      state.llmLabel = info.label;
      renderStackInfo();
      if (state.sttReady && !state.isListening && !state.isProcessing) {
        setStatus('idle', 'Tap to speak');
      }
    }
  } catch (err) {
    console.error('[Nadha] LLM load failed:', err);
    state.loadProgress.llm = 100;
    state.llmLabel = 'LLM unavailable';
    setStatus('idle', err?.message || 'LLM failed to load');
    renderStackInfo();
  } finally {
    if (elements.llmSelect) elements.llmSelect.disabled = false;
  }
}

if (elements.llmSelect) {
  elements.llmSelect.addEventListener('change', async () => {
    stopPlayback();
    if (isListening()) {
      stopContinuousListening();
      state.isListening = false;
    }
    await loadSelectedLlm(elements.llmSelect.value);
  });
}

async function init() {
  const initialMode = elements.llmSelect?.value || 'auto';
  setStatus('idle', 'Loading models...');
  renderStackInfo();

  const llmTask = loadSelectedLlm(initialMode);

  const sttTask = initWhisperSTT((pct) => {
    state.loadProgress.stt = pct;
    state.sttLabel = pct >= 100 ? 'TinyASR' : `TinyASR (${pct}%)`;
    renderStackInfo();
  })
    .then(() => {
      state.sttReady = true;
      state.loadProgress.stt = 100;
      state.sttLabel = 'TinyASR';
      renderStackInfo();
      if (state.llmReady && !state.isListening && !state.isProcessing) {
        setStatus('idle', 'Tap to speak');
      }
    })
    .catch((err) => {
      console.error('[Nadha] TinyASR failed:', err);
      state.loadProgress.stt = 100;
      state.sttLabel = 'STT error';
      renderStackInfo();
    });

  const ttsTask = initNinadaTTS((pct, label) => {
    state.loadProgress.tts = pct;
    state.ttsLabel = pct >= 100 ? 'Ninada 24k' : label;
    renderStackInfo();
  })
    .then((ok) => {
      state.ttsReady = ok;
      state.loadProgress.tts = 100;
      state.ttsLabel = ok ? 'Ninada 24k' : 'Browser voice';
      renderStackInfo();
    })
    .catch(() => {
      state.loadProgress.tts = 100;
      state.ttsLabel = 'Browser voice';
      renderStackInfo();
    });

  await Promise.allSettled([llmTask, sttTask, ttsTask]);
  if (state.llmReady && state.sttReady && !state.isListening && !state.isProcessing) {
    setStatus('idle', 'Tap to speak');
  }
}

init();
