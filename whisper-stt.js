/**
 * Nadha STT backed by TinyASR (Apache-2.0, 865 KB Rust WASM + 33.4 MB INT4 Zipformer + Silero VAD).
 * Replaces the >50 MB local Whisper ONNX files and Chrome-only SpeechRecognition.
 * Preserves the exact exported API expected by app.js.
 */

import { createTinyAsrClient, wordsToText } from './tinyasr.js';

const tinyAsr = createTinyAsrClient();
let isModelLoading = false;
let isReady = false;
let usingFallback = false;

let continuousRecognition = null;
let isListeningContinuous = false;
let silenceTimer = null;
let committedWords = [];
let openWords = [];
let tailWords = [];

function currentText() {
  return wordsToText([...committedWords, ...openWords, ...tailWords]);
}

export async function initWhisperSTT(onProgress) {
  if (isReady) return true;
  if (isModelLoading) return false;

  isModelLoading = true;
  console.log('[TinyASR] Loading WASM engine + INT4 Zipformer model...');

  try {
    await tinyAsr.init((p) => {
      if (onProgress) onProgress(Math.min(30, Math.round((p.progress || 0) * 0.3)), p.file || 'silero_vad.onnx');
    });
    await tinyAsr.ensureLanguage('en', (p) => {
      if (onProgress) onProgress(30 + Math.round((p.progress || 0) * 0.7), p.file || 'en-ru-uk.tzf');
    });
    if (onProgress) onProgress(100, 'done');
    isReady = true;
    usingFallback = false;
    console.log('[TinyASR] Ready (100% offline WASM)');
    return true;
  } catch (err) {
    console.warn('[TinyASR] Failed to initialize, falling back to Web Speech API:', err);
    if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
      usingFallback = true;
      isReady = true;
      if (onProgress) onProgress(100, 'fallback');
      return true;
    }
    throw err;
  } finally {
    isModelLoading = false;
  }
}

function startSpeechRecognitionFallback({ onInterim, onFinal, onError }) {
  if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
    if (onError) onError(new Error('Speech recognition not supported'));
    return;
  }

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  continuousRecognition = new SpeechRecognition();
  continuousRecognition.continuous = true;
  continuousRecognition.interimResults = true;
  continuousRecognition.lang = 'en-US';
  let lastInterim = '';

  continuousRecognition.onresult = (event) => {
    let interimTranscript = '';
    let finalTranscript = '';
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const transcript = event.results[i][0].transcript;
      if (event.results[i].isFinal) finalTranscript += transcript;
      else interimTranscript += transcript;
    }
    if (interimTranscript && interimTranscript !== lastInterim) {
      lastInterim = interimTranscript;
      if (onInterim) onInterim(interimTranscript);
    }
    if (finalTranscript.trim()) {
      lastInterim = '';
      if (onFinal) onFinal(finalTranscript.trim());
    }
  };

  continuousRecognition.onerror = (event) => {
    if (event.error === 'no-speech' || event.error === 'aborted') {
      if (isListeningContinuous) {
        setTimeout(() => {
          if (isListeningContinuous && continuousRecognition) {
            try { continuousRecognition.start(); } catch {}
          }
        }, 100);
      }
    } else if (onError) {
      onError(new Error(event.error));
    }
  };

  continuousRecognition.onend = () => {
    if (isListeningContinuous && continuousRecognition) {
      setTimeout(() => {
        try { continuousRecognition.start(); } catch {}
      }, 100);
    }
  };

  isListeningContinuous = true;
  continuousRecognition.start();
}

export function startContinuousListening({ onInterim, onFinal, onError }) {
  if (isListeningContinuous) return;

  if (usingFallback) {
    startSpeechRecognitionFallback({ onInterim, onFinal, onError });
    return;
  }

  isListeningContinuous = true;
  committedWords = [];
  openWords = [];
  tailWords = [];
  clearTimeout(silenceTimer);
  silenceTimer = null;

  const scheduleFinalize = () => {
    clearTimeout(silenceTimer);
    silenceTimer = setTimeout(() => {
      if (!isListeningContinuous) return;
      const text = currentText();
      if (text) {
        committedWords = [];
        openWords = [];
        tailWords = [];
        if (onFinal) onFinal(text);
      }
    }, 1150);
  };

  const emitUpdate = () => {
    const text = currentText();
    if (text) {
      if (onInterim) onInterim(text);
      scheduleFinalize();
    }
  };

  tinyAsr
    .startMic({
      lang: 'en',
      onCommit: (words) => {
        committedWords = committedWords.concat(words);
        openWords = [];
        tailWords = [];
        emitUpdate();
      },
      onReplace: (words) => {
        committedWords = words;
        openWords = [];
        tailWords = [];
        emitUpdate();
      },
      onPartial: (open, tail) => {
        openWords = open;
        tailWords = tail;
        emitUpdate();
      },
      onError: (err) => {
        if (onError) onError(err);
      },
    })
    .catch((err) => {
      console.warn('[TinyASR] Mic start failed:', err);
      isListeningContinuous = false;
      if (err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError')) {
        if (onError) onError(err);
        return;
      }
      if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
        usingFallback = true;
        startSpeechRecognitionFallback({ onInterim, onFinal, onError });
      } else if (onError) {
        onError(err);
      }
    });
}

export function stopContinuousListening() {
  isListeningContinuous = false;
  clearTimeout(silenceTimer);
  silenceTimer = null;
  if (continuousRecognition) {
    try { continuousRecognition.stop(); } catch {}
    continuousRecognition = null;
  }
  if (!usingFallback) {
    void tinyAsr.stopMic().catch(() => {});
  }
}

export function isListening() {
  return isListeningContinuous;
}

export function isWhisperReady() {
  return isReady;
}
