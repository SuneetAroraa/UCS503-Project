/**
 * Readable - Web Text Simplifier
 * Background Service Worker (background.js)
 */

chrome.runtime.onInstalled.addListener(() => {
  // Create context menu for right-clicking selected text
  chrome.contextMenus.create({
    id: "readable-simplify-selection",
    title: "Simplify '%s' with Readable",
    contexts: ["selection"],
  });
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId === "readable-simplify-selection" && tab && tab.id) {
    try {
      await chrome.tabs.sendMessage(tab.id, {
        action: "SIMPLIFY_SELECTION",
        selectedText: info.selectionText,
      });
    } catch (err) {
      // Content script may not be injected yet into pre-existing tab
      try {
        if (chrome?.scripting) {
          await chrome.scripting.executeScript({
            target: { tabId: tab.id },
            files: ["content.js"],
          });
          await chrome.scripting.insertCSS({
            target: { tabId: tab.id },
            files: ["content.css"],
          });
          await chrome.tabs.sendMessage(tab.id, {
            action: "SIMPLIFY_SELECTION",
            selectedText: info.selectionText,
          });
        }
      } catch (injectErr) {
        console.warn("[Readable Background] Could not send message to tab:", injectErr);
      }
    }
  }
});

// =========================================================================
// Background Text-to-Speech (TTS) Controller
// =========================================================================

const ttsState = {
  items: [],
  currentIndex: 0,
  charOffset: 0,
  lastWordOffset: 0,
  isPlaying: false,
  isPaused: false,
  rate: 1.0,
  voiceName: "",
  source: "page",
  tabId: null,
  lastError: "",
  utteranceToken: 0,
};

function clampTtsRate(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return 1.0;
  return Math.min(2.0, Math.max(0.5, Math.round(num * 100) / 100));
}

function getPublicTtsState() {
  const total = ttsState.items.length;
  const currentText =
    total > 0 && ttsState.currentIndex >= 0 && ttsState.currentIndex < total
      ? ttsState.items[ttsState.currentIndex]
      : "";
  return {
    isPlaying: ttsState.isPlaying,
    isPaused: ttsState.isPaused,
    currentIndex: ttsState.currentIndex,
    totalItems: total,
    charOffset: ttsState.lastWordOffset,
    rate: ttsState.rate,
    voiceName: ttsState.voiceName,
    source: ttsState.source,
    tabId: ttsState.tabId,
    currentText,
    lastError: ttsState.lastError,
  };
}

function broadcastTtsState() {
  try {
    const res = chrome.runtime.sendMessage({
      action: "TTS_STATE_CHANGED",
      state: getPublicTtsState(),
    });
    if (res && typeof res.catch === "function") {
      res.catch(() => {});
    }
  } catch (e) {}
}

function syncTabTtsHighlight(active) {
  if (ttsState.source !== "page" || !ttsState.tabId || !chrome?.tabs?.sendMessage) {
    return;
  }
  const index = active ? ttsState.currentIndex : -1;
  try {
    const res = chrome.tabs.sendMessage(ttsState.tabId, {
      action: "HIGHLIGHT_TTS_PARAGRAPH",
      index,
    });
    if (res && typeof res.catch === "function") {
      res.catch(() => {});
    }
  } catch (e) {}
}

function stopTtsEngineOnly() {
  ttsState.utteranceToken += 1;
  if (chrome?.tts?.stop) {
    try {
      chrome.tts.stop();
    } catch (e) {}
  }
}

function speakCurrentChunk() {
  if (!chrome?.tts?.speak) {
    ttsState.isPlaying = false;
    ttsState.isPaused = false;
    ttsState.lastError = "chrome.tts API is unavailable.";
    broadcastTtsState();
    return;
  }

  if (ttsState.currentIndex < 0 || ttsState.currentIndex >= ttsState.items.length) {
    ttsState.isPlaying = false;
    ttsState.isPaused = false;
    ttsState.currentIndex = 0;
    ttsState.charOffset = 0;
    ttsState.lastWordOffset = 0;
    syncTabTtsHighlight(false);
    broadcastTtsState();
    return;
  }

  const fullText = String(ttsState.items[ttsState.currentIndex] || "");
  const safeOffset = Math.min(Math.max(0, ttsState.charOffset), fullText.length);
  const remainingText = fullText.slice(safeOffset);

  if (!remainingText.trim()) {
    // Advance past empty/whitespace tail
    if (ttsState.currentIndex + 1 < ttsState.items.length) {
      ttsState.currentIndex += 1;
      ttsState.charOffset = 0;
      ttsState.lastWordOffset = 0;
      speakCurrentChunk();
    } else {
      ttsState.isPlaying = false;
      ttsState.isPaused = false;
      ttsState.currentIndex = 0;
      ttsState.charOffset = 0;
      ttsState.lastWordOffset = 0;
      syncTabTtsHighlight(false);
      broadcastTtsState();
    }
    return;
  }

  const token = ++ttsState.utteranceToken;
  ttsState.lastError = "";
  ttsState.lastWordOffset = safeOffset;
  ttsState.isPlaying = true;
  ttsState.isPaused = false;

  syncTabTtsHighlight(true);
  broadcastTtsState();

  const options = {
    rate: ttsState.rate,
    onEvent: (event) => {
      if (token !== ttsState.utteranceToken) return;

      if (event.type === "word" || event.type === "sentence") {
        if (typeof event.charIndex === "number" && event.charIndex >= 0) {
          const absOffset = Math.min(fullText.length, safeOffset + event.charIndex);
          ttsState.lastWordOffset = absOffset;
        }
      } else if (event.type === "end") {
        if (ttsState.currentIndex + 1 < ttsState.items.length) {
          ttsState.currentIndex += 1;
          ttsState.charOffset = 0;
          ttsState.lastWordOffset = 0;
          speakCurrentChunk();
        } else {
          ttsState.isPlaying = false;
          ttsState.isPaused = false;
          ttsState.currentIndex = 0;
          ttsState.charOffset = 0;
          ttsState.lastWordOffset = 0;
          syncTabTtsHighlight(false);
          broadcastTtsState();
        }
      } else if (event.type === "error") {
        ttsState.isPlaying = false;
        ttsState.isPaused = false;
        ttsState.lastError = event.errorMessage || "Speech synthesis error.";
        syncTabTtsHighlight(false);
        broadcastTtsState();
      } else if (event.type === "interrupted" || event.type === "cancelled") {
        ttsState.isPlaying = false;
        ttsState.isPaused = false;
        syncTabTtsHighlight(false);
        broadcastTtsState();
      }
    },
  };

  if (ttsState.voiceName) {
    options.voiceName = ttsState.voiceName;
  }

  try {
    chrome.tts.speak(remainingText, options);
  } catch (err) {
    ttsState.isPlaying = false;
    ttsState.isPaused = false;
    ttsState.lastError = err?.message || "Failed to start speech.";
    syncTabTtsHighlight(false);
    broadcastTtsState();
  }
}

function rankAndFilterVoices(rawVoices) {
  const list = Array.isArray(rawVoices) ? rawVoices.filter((v) => v && v.voiceName) : [];
  const english = list.filter((v) => !v.lang || v.lang.toLowerCase().startsWith("en"));
  const pool = english.length > 0 ? english : list;

  const preferredKeywords = ["natural", "samantha", "daniel", "karen", "alex", "google", "enhanced", "premium"];
  const scoreVoice = (v) => {
    const name = (v.voiceName || "").toLowerCase();
    let score = v.remote ? 0 : 10;
    if ((v.lang || "").toLowerCase().startsWith("en-us")) score += 4;
    else if ((v.lang || "").toLowerCase().startsWith("en-gb")) score += 3;
    preferredKeywords.forEach((kw) => {
      if (name.includes(kw)) score += 5;
    });
    return score;
  };

  const sorted = [...pool].sort(
    (a, b) => scoreVoice(b) - scoreVoice(a) || a.voiceName.localeCompare(b.voiceName)
  );
  const seen = new Set();
  const deduped = [];
  for (const v of sorted) {
    if (seen.has(v.voiceName)) continue;
    seen.add(v.voiceName);
    deduped.push({
      voiceName: v.voiceName,
      lang: v.lang || "",
      remote: Boolean(v.remote),
    });
  }
  return deduped;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || !message.action) return false;

  switch (message.action) {
    case "TTS_GET_VOICES": {
      if (!chrome?.tts?.getVoices) {
        sendResponse({ voices: [] });
        return false;
      }
      chrome.tts.getVoices((voices) => {
        sendResponse({ voices: rankAndFilterVoices(voices) });
      });
      return true;
    }

    case "TTS_GET_STATE": {
      sendResponse({ state: getPublicTtsState() });
      return false;
    }

    case "TTS_PLAY": {
      const items = Array.isArray(message.items)
        ? message.items.map((t) => String(t || "").trim()).filter(Boolean)
        : [];
      if (items.length === 0) {
        sendResponse({ success: false, error: "No text available to read.", state: getPublicTtsState() });
        return false;
      }

      stopTtsEngineOnly();
      ttsState.items = items;
      const requestedIdx = Number.isInteger(message.startIndex) ? message.startIndex : 0;
      ttsState.currentIndex = Math.min(Math.max(0, requestedIdx), items.length - 1);
      ttsState.charOffset = 0;
      ttsState.lastWordOffset = 0;
      if (message.rate !== undefined) ttsState.rate = clampTtsRate(message.rate);
      if (typeof message.voiceName === "string") ttsState.voiceName = message.voiceName;
      ttsState.source = message.source === "scratchpad" ? "scratchpad" : "page";
      ttsState.tabId = typeof message.tabId === "number" ? message.tabId : null;

      speakCurrentChunk();
      sendResponse({ success: true, state: getPublicTtsState() });
      return false;
    }

    case "TTS_PAUSE": {
      if (ttsState.isPlaying) {
        ttsState.charOffset = ttsState.lastWordOffset;
        ttsState.isPlaying = false;
        ttsState.isPaused = true;
        stopTtsEngineOnly();
        syncTabTtsHighlight(true);
        broadcastTtsState();
      }
      sendResponse({ success: true, state: getPublicTtsState() });
      return false;
    }

    case "TTS_RESUME": {
      if (ttsState.isPaused && ttsState.items.length > 0) {
        ttsState.isPaused = false;
        speakCurrentChunk();
      }
      sendResponse({ success: true, state: getPublicTtsState() });
      return false;
    }

    case "TTS_STOP": {
      stopTtsEngineOnly();
      ttsState.isPlaying = false;
      ttsState.isPaused = false;
      ttsState.currentIndex = 0;
      ttsState.charOffset = 0;
      ttsState.lastWordOffset = 0;
      ttsState.lastError = "";
      syncTabTtsHighlight(false);
      broadcastTtsState();
      sendResponse({ success: true, state: getPublicTtsState() });
      return false;
    }

    case "TTS_NEXT": {
      if (ttsState.items.length > 0 && ttsState.currentIndex + 1 < ttsState.items.length) {
        const wasPlaying = ttsState.isPlaying;
        stopTtsEngineOnly();
        ttsState.currentIndex += 1;
        ttsState.charOffset = 0;
        ttsState.lastWordOffset = 0;
        if (wasPlaying) {
          speakCurrentChunk();
        } else {
          syncTabTtsHighlight(ttsState.isPaused);
          broadcastTtsState();
        }
      }
      sendResponse({ success: true, state: getPublicTtsState() });
      return false;
    }

    case "TTS_PREV": {
      if (ttsState.items.length > 0) {
        const wasPlaying = ttsState.isPlaying;
        stopTtsEngineOnly();
        ttsState.currentIndex = Math.max(0, ttsState.currentIndex - 1);
        ttsState.charOffset = 0;
        ttsState.lastWordOffset = 0;
        if (wasPlaying) {
          speakCurrentChunk();
        } else {
          syncTabTtsHighlight(ttsState.isPaused);
          broadcastTtsState();
        }
      }
      sendResponse({ success: true, state: getPublicTtsState() });
      return false;
    }

    case "TTS_SET_RATE": {
      ttsState.rate = clampTtsRate(message.rate);
      if (ttsState.isPlaying && ttsState.items.length > 0) {
        ttsState.charOffset = ttsState.lastWordOffset;
        stopTtsEngineOnly();
        speakCurrentChunk();
      } else {
        broadcastTtsState();
      }
      sendResponse({ success: true, state: getPublicTtsState() });
      return false;
    }

    case "TTS_SET_VOICE": {
      ttsState.voiceName = typeof message.voiceName === "string" ? message.voiceName : "";
      if (ttsState.isPlaying && ttsState.items.length > 0) {
        ttsState.charOffset = ttsState.lastWordOffset;
        stopTtsEngineOnly();
        speakCurrentChunk();
      } else {
        broadcastTtsState();
      }
      sendResponse({ success: true, state: getPublicTtsState() });
      return false;
    }

    default:
      return false;
  }
});
