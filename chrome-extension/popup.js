/**
 * Readable - Web Text Simplifier
 * Popup Controller (popup.js)
 *
 * Implements two-tab interface:
 * Tab 1: Page Simplifier with live progressive batching progress bar.
 * Tab 2: In-Popup Scratchpad ("Paste & Simplify") with before/after comparison
 *        and 1-click clipboard copy.
 */

const API_BASE_URL = "http://127.0.0.1:8000";

// DOM Elements - Navigation Tabs
const tabBtnPage = document.getElementById("tab-btn-page");
const tabBtnScratchpad = document.getElementById("tab-btn-scratchpad");
const tabBtnAppearance = document.getElementById("tab-btn-appearance");
const tabBtnTts = document.getElementById("tab-btn-tts");
const tabPage = document.getElementById("tab-page");
const tabScratchpad = document.getElementById("tab-scratchpad");
const tabAppearance = document.getElementById("tab-appearance");
const tabTts = document.getElementById("tab-tts");

// DOM Elements - Tab 4 (Text-to-Speech)
const ttsSourcePageBtn = document.getElementById("tts-source-page");
const ttsSourceScratchpadBtn = document.getElementById("tts-source-scratchpad");
const ttsStatusBadge = document.getElementById("tts-status-badge");
const ttsStatusTitle = document.getElementById("tts-status-title");
const ttsStatusPreview = document.getElementById("tts-status-preview");
const btnTtsPrev = document.getElementById("btn-tts-prev");
const btnTtsPlayPause = document.getElementById("btn-tts-play-pause");
const ttsPlayIcon = document.getElementById("tts-play-icon");
const ttsPlayLabel = document.getElementById("tts-play-label");
const btnTtsStop = document.getElementById("btn-tts-stop");
const btnTtsNext = document.getElementById("btn-tts-next");
const ttsSpeedSlider = document.getElementById("tts-speed-slider");
const ttsSpeedVal = document.getElementById("tts-speed-val");
const ttsSpeedPills = Array.from(document.querySelectorAll ? document.querySelectorAll(".tts-speed-pill") : []);
const ttsVoiceSelect = document.getElementById("tts-voice-select");

// DOM Elements - Tab 3 (Page Appearance)
const presetButtons = Array.from(document.querySelectorAll ? document.querySelectorAll(".preset-btn") : []);
const appearanceFontSelect = document.getElementById("appearance-font");
const appearanceFontSizeInput = document.getElementById("appearance-font-size");
const appearanceFontSizeVal = document.getElementById("appearance-font-size-val");
const btnAutoFontSize = document.getElementById("btn-auto-font-size");
const appearanceLineHeightInput = document.getElementById("appearance-line-height");
const appearanceLineHeightVal = document.getElementById("appearance-line-height-val");
const btnAutoLineHeight = document.getElementById("btn-auto-line-height");
const appearanceTextColorInput = document.getElementById("appearance-text-color");
const appearanceTextColorVal = document.getElementById("appearance-text-color-val");
const btnAutoTextColor = document.getElementById("btn-auto-text-color");
const appearanceBgColorInput = document.getElementById("appearance-bg-color");
const appearanceBgColorVal = document.getElementById("appearance-bg-color-val");
const btnAutoBgColor = document.getElementById("btn-auto-bg-color");
const appearancePreview = document.getElementById("appearance-preview");
const btnResetAppearance = document.getElementById("btn-reset-appearance");

// DOM Elements - Header & API
const apiStatusBadge = document.getElementById("api-status-badge");
const apiStatusText = document.getElementById("api-status-text");
const btnToggleDebug = document.getElementById("btn-toggle-debug");
const debugPanel = document.getElementById("debug-panel");
const linkBenchmark = document.getElementById("link-benchmark");

// DOM Elements - Tab 1 (Page Simplifier)
const modeSelect = document.getElementById("mode-select");
const modeCards = Array.from(document.querySelectorAll ? document.querySelectorAll(".mode-card") : []);
const levelCards = Array.from(document.querySelectorAll ? document.querySelectorAll(".level-card") : []);
const toggleHighlight = document.getElementById("toggle-highlight");
const btnToggleSimplification = document.getElementById("btn-toggle-simplification");
const btnText = document.getElementById("btn-text");
const btnIcon = document.getElementById("btn-icon");

const progressContainer = document.getElementById("progress-container");
const progressBarFill = document.getElementById("progress-bar-fill");
const progressStatusText = document.getElementById("progress-status-text");
const progressPercentage = document.getElementById("progress-percentage");
const progressDetail = document.getElementById("progress-detail");

const statusContainer = document.getElementById("status-container");
const statusSpinner = document.getElementById("status-spinner");
const statusMessage = document.getElementById("status-message");
const statEngineBadge = document.getElementById("stat-engine-badge");
const impactSummaryBanner = document.getElementById("impact-summary-banner");
const impactSummaryText = document.getElementById("impact-summary-text");

const statElements = {
  processed: document.getElementById("stat-processed"),
  changed: document.getElementById("stat-changed"),
  unchanged: document.getElementById("stat-unchanged"),
  skipped: document.getElementById("stat-skipped"),
  kept: document.getElementById("stat-kept"),
  fallback: document.getElementById("stat-fallback"),
};

// DOM Elements - Tab 2 (Paste & Simplify Scratchpad)
const scratchpadInput = document.getElementById("scratchpad-input");
const scratchpadCharCount = document.getElementById("scratchpad-char-count");
const btnClearScratchpad = document.getElementById("btn-clear-scratchpad");
const btnPasteSelection = document.getElementById("btn-paste-selection");
const scratchpadModeSelect = document.getElementById("scratchpad-mode-select");
const btnScratchpadSimplify = document.getElementById("btn-scratchpad-simplify");

const scratchpadStatus = document.getElementById("scratchpad-status");
const scratchpadSpinner = document.getElementById("scratchpad-spinner");
const scratchpadStatusText = document.getElementById("scratchpad-status-text");

const scratchpadOutputCard = document.getElementById("scratchpad-output-card");
const btnViewSimplified = document.getElementById("btn-view-simplified");
const btnViewOriginal = document.getElementById("btn-view-original");
const btnViewDiff = document.getElementById("btn-view-diff");
const btnCopySimplified = document.getElementById("btn-copy-simplified");
const copyIcon = document.getElementById("copy-icon");
const copyLabel = document.getElementById("copy-label");

const metricGrade = document.getElementById("metric-grade");
const metricReadingEase = document.getElementById("metric-reading-ease");
const metricReduction = document.getElementById("metric-reduction");
const metricChange = document.getElementById("metric-change");

const outputSimplifiedPanel = document.getElementById("output-simplified-panel");
const outputOriginalPanel = document.getElementById("output-original-panel");
const outputDiffPanel = document.getElementById("output-diff-panel");
const outputSimplifiedText = document.getElementById("output-simplified-text");
const outputOriginalText = document.getElementById("output-original-text");
const diffOriginalContent = document.getElementById("diff-original-content");
const diffSimplifiedContent = document.getElementById("diff-simplified-content");

// State
const VALID_MODES = new Set(["llm", "hybrid", "rules"]);
const SIMPLIFICATION_TIERS = {
  light: { level: "balanced", sensitivity: "noticeable" },
  standard: { level: "balanced", sensitivity: "subtle" },
  ultra_easy: { level: "ultra_easy", sensitivity: "noticeable" },
};
const DEFAULT_TIER = "ultra_easy";
const LOCKED_SPEED = "fast";
const ENGINE_LABELS = {
  llm: "AI (LLM)",
  hybrid: "Hybrid",
  rules: "Rules",
};

function formatEngineLabel(mode) {
  const key = (mode || "llm").toLowerCase();
  return ENGINE_LABELS[key] || key.toUpperCase();
}

let currentTabId = null;
let currentTier = DEFAULT_TIER;
let isSimplified = false;
let currentSimplifiedResult = "";
let statusHideTimer = null;
let scratchpadStatusHideTimer = null;
let progressHideTimer = null;

const DEFAULT_APPEARANCE = {
  preset: "default",
  fontFamily: "default",
  fontSize: null,
  lineHeight: null,
  textColor: "",
  backgroundColor: "",
};

const APPEARANCE_PRESETS = {
  default: { ...DEFAULT_APPEARANCE },
  dyslexia: {
    preset: "dyslexia",
    fontFamily: "opendyslexic",
    fontSize: 18,
    lineHeight: 1.6,
    textColor: "#1e293b",
    backgroundColor: "#fdf6e3",
  },
  warm: {
    preset: "warm",
    fontFamily: "georgia",
    fontSize: 18,
    lineHeight: 1.6,
    textColor: "#292524",
    backgroundColor: "#fef9ef",
  },
  dark: {
    preset: "dark",
    fontFamily: "verdana",
    fontSize: 17,
    lineHeight: 1.6,
    textColor: "#f1f5f9",
    backgroundColor: "#0f172a",
  },
};

const APPEARANCE_FONT_MAP = {
  default: "",
  opendyslexic: '"OpenDyslexic", sans-serif',
  verdana: "Verdana, Geneva, sans-serif",
  georgia: 'Georgia, "Times New Roman", serif',
  arial: 'Arial, "Helvetica Neue", Helvetica, sans-serif',
  system: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
};

let currentAppearance = { ...DEFAULT_APPEARANCE };

function resolveTierConfig(tierKey) {
  const key = Object.prototype.hasOwnProperty.call(SIMPLIFICATION_TIERS, tierKey)
    ? tierKey
    : DEFAULT_TIER;
  return { key, ...SIMPLIFICATION_TIERS[key] };
}

function setActiveTier(tierKey, persist = false) {
  const resolved = resolveTierConfig(tierKey);
  currentTier = resolved.key;

  levelCards.forEach((card) => {
    const cardTier = card.getAttribute("data-tier");
    const isActive = cardTier === currentTier;
    card.classList.toggle("active", isActive);
    card.setAttribute("aria-pressed", isActive ? "true" : "false");
  });

  if (persist && chrome?.storage?.local) {
    chrome.storage.local.set({
      readable_tier: currentTier,
      readable_level: resolved.level,
      readable_sensitivity: resolved.sensitivity,
      readable_speed: LOCKED_SPEED,
    });
  }
}

function setActiveMode(modeKey, persist = false) {
  const normalized = VALID_MODES.has(modeKey) ? modeKey : "llm";
  if (modeSelect) modeSelect.value = normalized;
  if (scratchpadModeSelect) scratchpadModeSelect.value = normalized;

  modeCards.forEach((card) => {
    const cardMode = card.getAttribute("data-mode");
    const isActive = cardMode === normalized;
    card.classList.toggle("active", isActive);
    card.setAttribute("aria-pressed", isActive ? "true" : "false");
  });

  if (persist && chrome?.storage?.local) {
    chrome.storage.local.set({ readable_mode: normalized });
  }
}

// Initialize Popup
document.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  setupModeCards();
  setupLevelCards();
  setupScratchpad();
  setupAppearance();
  setupTTS();
  await loadStoredSettings();
  await Promise.all([
    checkApiHealth(),
    queryActiveTabStatus().then(() => prefillScratchpadFromTabSelection()),
    loadTtsVoices().then(() => syncTtsStateFromBackground()),
  ]);
});

function setupModeCards() {
  modeCards.forEach((card) => {
    card.addEventListener("click", () => {
      const selectedMode = card.getAttribute("data-mode");
      setActiveMode(selectedMode, true);
    });
  });
}

function setupLevelCards() {
  levelCards.forEach((card) => {
    card.addEventListener("click", () => {
      const tier = card.getAttribute("data-tier");
      setActiveTier(tier, true);
    });
  });
}

// Setup Tab Navigation
function activateTab(tabName, persist = true) {
  const target =
    tabName === "tab-scratchpad" || tabName === "tab-appearance" || tabName === "tab-tts"
      ? tabName
      : "tab-page";

  if (tabBtnPage) tabBtnPage.classList.toggle("active", target === "tab-page");
  if (tabBtnScratchpad) tabBtnScratchpad.classList.toggle("active", target === "tab-scratchpad");
  if (tabBtnAppearance) tabBtnAppearance.classList.toggle("active", target === "tab-appearance");
  if (tabBtnTts) tabBtnTts.classList.toggle("active", target === "tab-tts");

  if (tabPage) tabPage.classList.toggle("hidden", target !== "tab-page");
  if (tabScratchpad) tabScratchpad.classList.toggle("hidden", target !== "tab-scratchpad");
  if (tabAppearance) tabAppearance.classList.toggle("hidden", target !== "tab-appearance");
  if (tabTts) tabTts.classList.toggle("hidden", target !== "tab-tts");

  if (target === "tab-scratchpad" && scratchpadInput && persist) {
    scratchpadInput.focus();
  }

  if (persist && chrome?.storage?.local) {
    chrome.storage.local.set({ readable_active_tab: target });
  }
}

function setupTabs() {
  if (tabBtnPage) tabBtnPage.addEventListener("click", () => activateTab("tab-page", true));
  if (tabBtnScratchpad) tabBtnScratchpad.addEventListener("click", () => activateTab("tab-scratchpad", true));
  if (tabBtnAppearance) tabBtnAppearance.addEventListener("click", () => activateTab("tab-appearance", true));
  if (tabBtnTts) tabBtnTts.addEventListener("click", () => activateTab("tab-tts", true));
}

// Load settings from chrome.storage
async function loadStoredSettings() {
  return new Promise((resolve) => {
    if (!chrome?.storage?.local) {
      resolve();
      return;
    }
    chrome.storage.local.get(
      [
        "readable_mode",
        "readable_tier",
        "readable_level",
        "readable_sensitivity",
        "readable_speed",
        "readable_highlight",
        "readable_active_tab",
        "readable_appearance",
        "readable_tts",
        "scratchpad_input",
        "scratchpad_output",
      ],
      (data) => {
        const storedMode = VALID_MODES.has(data.readable_mode) ? data.readable_mode : "llm";
        setActiveMode(storedMode, false);
        const storedTier = Object.prototype.hasOwnProperty.call(SIMPLIFICATION_TIERS, data.readable_tier)
          ? data.readable_tier
          : DEFAULT_TIER;
        const resolvedTier = resolveTierConfig(storedTier);
        const needsTierSync =
          data.readable_tier !== resolvedTier.key ||
          data.readable_level !== resolvedTier.level ||
          data.readable_sensitivity !== resolvedTier.sensitivity ||
          data.readable_speed !== LOCKED_SPEED;
        setActiveTier(storedTier, needsTierSync);
        if (typeof data.readable_highlight === "boolean" && toggleHighlight) {
          toggleHighlight.checked = data.readable_highlight;
        } else if (toggleHighlight) {
          toggleHighlight.checked = false;
        }
        if (
          data.readable_active_tab === "tab-scratchpad" ||
          data.readable_active_tab === "tab-appearance" ||
          data.readable_active_tab === "tab-tts"
        ) {
          activateTab(data.readable_active_tab, false);
        }
        loadAppearanceSettings(data.readable_appearance);
        loadTtsSettings(data.readable_tts);
        if (data.scratchpad_input && scratchpadInput && !scratchpadInput.value.trim()) {
          scratchpadInput.value = data.scratchpad_input;
          updateScratchpadCounts();
        }
        if (data.scratchpad_output && data.scratchpad_output.simplified_text) {
          displayScratchpadResults(data.scratchpad_input, data.scratchpad_output);
        }
        resolve();
      }
    );
  });
}

// Check Backend API Health
async function checkApiHealth() {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 2000);
    const response = await fetch(`${API_BASE_URL}/health`, { signal: controller.signal });
    clearTimeout(timeoutId);

    if (response.ok) {
      await response.json();
      setApiBadge("online", "Connected");
    } else {
      setApiBadge("offline", "API Error");
    }
  } catch (err) {
    setApiBadge("offline", "Backend Offline");
  }
}

function setApiBadge(status, text) {
  apiStatusBadge.className = `badge badge-${status}`;
  apiStatusText.textContent = text;
}

// Ensure content script is injected into the active tab
async function ensureContentScript(tabId) {
  try {
    await chrome.tabs.sendMessage(tabId, { action: "GET_STATUS" });
    return true;
  } catch (err) {
    if (!chrome?.scripting) return false;
    try {
      await chrome.scripting.executeScript({
        target: { tabId: tabId },
        files: ["content.js"],
      });
      await chrome.scripting.insertCSS({
        target: { tabId: tabId },
        files: ["content.css"],
      });
      return true;
    } catch (injectErr) {
      console.debug("Could not inject content script:", injectErr.message);
      return false;
    }
  }
}

// Query Active Tab for current simplification state
async function queryActiveTabStatus() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tabs || tabs.length === 0) return;
  currentTabId = tabs[0].id;

  await ensureContentScript(currentTabId);

  try {
    const response = await chrome.tabs.sendMessage(currentTabId, { action: "GET_STATUS" });
    if (response) {
      isSimplified = !!response.isSimplified;
      if (response.stats) {
        updateStats(response.stats);
      }
      if (response.isBatching) {
        btnToggleSimplification.disabled = true;
        if (btnIcon) btnIcon.textContent = "";
        btnText.textContent = "Simplifying Page...";
        if (response.progress) {
          updateProgressBar(response.progress.current, response.progress.total, false, !!response.error);
        }
        if (response.error) {
          showStatus(`Warning: ${response.error}`, true, "warning");
        }
      } else {
        updateButtonState();
        if (response.error) {
          showStatus(`Error: ${response.error}`, false, "error");
        } else if (
          response.stats &&
          (response.stats.mode || "").toLowerCase() === "llm" &&
          (response.stats.fallback || 0) > 0
        ) {
          showStatus(
            `Warning: AI mode triggered fallback on ${response.stats.fallback} paragraph(s).`,
            false,
            "warning"
          );
        }
      }
    }
  } catch (err) {
    console.debug("Could not connect to content script:", err.message);
  }
}

// Update Primary Button State
function updateButtonState() {
  if (isSimplified) {
    btnToggleSimplification.className = "btn btn-restore";
    if (btnIcon) btnIcon.textContent = "";
    btnText.textContent = "Restore Original";
  } else {
    btnToggleSimplification.className = "btn btn-primary";
    if (btnIcon) btnIcon.textContent = "";
    btnText.textContent = "Simplify Page";
  }
  btnToggleSimplification.disabled = false;
}

// Update Live Statistics Display
function updateStats(stats) {
  if (!stats) return;
  for (const [key, el] of Object.entries(statElements)) {
    if (el && typeof stats[key] !== "undefined") {
      el.textContent = stats[key];
    }
  }
  if (stats.mode && statEngineBadge) {
    statEngineBadge.textContent = formatEngineLabel(stats.mode);
    statEngineBadge.classList.remove("hidden");
    statEngineBadge.classList.toggle(
      "engine-badge-warning",
      stats.mode.toLowerCase() === "llm" && (stats.fallback || 0) > 0
    );
  }
  if (impactSummaryBanner && impactSummaryText) {
    if (typeof stats.word_reduction_pct === "number" && stats.word_reduction_pct > 0 && (stats.changed || 0) > 0) {
      impactSummaryText.textContent = `${Math.round(stats.word_reduction_pct)}% shorter`;
      impactSummaryBanner.classList.remove("hidden");
    } else {
      impactSummaryBanner.classList.add("hidden");
      impactSummaryText.textContent = "";
    }
  }
  const statShorter = document.getElementById("stat-shorter");
  if (statShorter) {
    if (typeof stats.word_reduction_pct === "number" && stats.word_reduction_pct > 0 && (stats.changed || 0) > 0) {
      statShorter.textContent = `${Math.round(stats.word_reduction_pct)}%`;
    } else {
      statShorter.textContent = "—";
    }
  }
}

// Update Live Batch Progress Bar
function updateProgressBar(current, total, isComplete = false, hasError = false) {
  if (!progressContainer) return;

  if (progressHideTimer) {
    clearTimeout(progressHideTimer);
    progressHideTimer = null;
  }

  if (total <= 0 || isComplete) {
    if (isComplete && hasError) {
      progressContainer.classList.add("hidden");
    } else if (isComplete && total > 0) {
      progressBarFill.style.width = "100%";
      progressPercentage.textContent = "100%";
      progressStatusText.textContent = "Simplification complete!";
      progressDetail.textContent = `${total} / ${total} paragraphs processed`;
      progressHideTimer = setTimeout(() => {
        progressContainer.classList.add("hidden");
        progressHideTimer = null;
      }, 2500);
    } else {
      progressContainer.classList.add("hidden");
    }
    return;
  }

  progressContainer.classList.remove("hidden");
  const pct = Math.min(100, Math.round((current / total) * 100));
  progressBarFill.style.width = `${pct}%`;
  progressPercentage.textContent = `${pct}%`;
  progressStatusText.textContent = `Simplifying batch (${current}/${total})...`;
  progressDetail.textContent = `${current} of ${total} paragraphs processed`;
}

// Show/Hide Page Status Messages
function showStatus(message, isWorking = false, level = "info") {
  if (statusHideTimer) {
    clearTimeout(statusHideTimer);
    statusHideTimer = null;
  }
  statusContainer.classList.remove("hidden", "status-error", "status-warning");
  if (level === "error") {
    statusContainer.classList.add("status-error");
  } else if (level === "warning") {
    statusContainer.classList.add("status-warning");
  }
  statusMessage.textContent = message;
  if (isWorking) {
    statusSpinner.classList.remove("hidden");
  } else {
    statusSpinner.classList.add("hidden");
  }
}

function hideStatus() {
  if (statusHideTimer) {
    clearTimeout(statusHideTimer);
    statusHideTimer = null;
  }
  statusContainer.classList.add("hidden");
  statusContainer.classList.remove("status-error", "status-warning");
}

// Listen for progressive batching events from content script & TTS state from background
chrome.runtime.onMessage.addListener((message) => {
  if (message.action === "TTS_STATE_CHANGED" && message.state) {
    applyTtsState(message.state);
    return;
  }
  if (message.action === "SIMPLIFY_PROGRESS") {
    updateProgressBar(message.current, message.total, message.isComplete, !!message.error);
    if (message.stats) {
      updateStats(message.stats);
    }
    if (message.error && !message.isComplete) {
      showStatus(`Warning: ${message.error}`, true, "warning");
    }
    if (message.isComplete) {
      isSimplified = (message.changed ?? message.stats?.changed ?? 0) > 0;
      updateButtonState();
      if (message.error) {
        showStatus(`Error: ${message.error}`, false, "error");
      } else if (message.warning) {
        showStatus(message.warning, false, "warning");
      } else if (
        message.stats &&
        (message.stats.mode || "").toLowerCase() === "llm" &&
        (message.stats.fallback || 0) > 0
      ) {
        showStatus(
          `Warning: AI mode triggered fallback on ${message.stats.fallback} paragraph(s).`,
          false,
          "warning"
        );
      } else if (message.stats && (message.stats.skipped || 0) > 0) {
        showStatus(
          `Warning: ${message.stats.skipped} paragraph(s) skipped due to errors.`,
          false,
          "warning"
        );
      }
    }
  }
});

// Mode Select Sync
modeSelect.addEventListener("change", () => {
  setActiveMode(modeSelect.value, true);
});

scratchpadModeSelect.addEventListener("change", () => {
  setActiveMode(scratchpadModeSelect.value, true);
});

// Highlight Toggle Change
toggleHighlight.addEventListener("change", async () => {
  const enabled = toggleHighlight.checked;
  if (chrome?.storage?.local) {
    chrome.storage.local.set({ readable_highlight: enabled });
  }
  if (currentTabId) {
    try {
      await chrome.tabs.sendMessage(currentTabId, {
        action: "SET_HIGHLIGHT",
        enabled: enabled,
      });
    } catch (err) {
      console.debug("Highlight message failed:", err.message);
    }
  }
});

// Page Simplifier Action Button Click
btnToggleSimplification.addEventListener("click", async () => {
  if (!currentTabId) {
    const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tabs || tabs.length === 0) return;
    currentTabId = tabs[0].id;
  }

  btnToggleSimplification.disabled = true;
  await ensureContentScript(currentTabId);

  if (isSimplified) {
    showStatus("Restoring original text...", true, "info");
    try {
      const response = await chrome.tabs.sendMessage(currentTabId, { action: "RESTORE_PAGE" });
      isSimplified = false;
      updateButtonState();
      updateProgressBar(0, 0, true);
      if (response && response.stats) {
        updateStats(response.stats);
      }
      showStatus("Original text restored.", false, "info");
      statusHideTimer = setTimeout(hideStatus, 2500);
    } catch (err) {
      showStatus(`Error restoring: ${err.message}`, false, "error");
      updateButtonState();
    }
  } else {
    const mode = VALID_MODES.has(modeSelect?.value) ? modeSelect.value : "llm";
    const { level, sensitivity } = resolveTierConfig(currentTier);
    const speed = LOCKED_SPEED;
    const packed = mode !== "rules";
    const highlight = toggleHighlight.checked;
    showStatus(`Scanning and simplifying with ${formatEngineLabel(mode)}...`, true, "info");

    try {
      const response = await chrome.tabs.sendMessage(currentTabId, {
        action: "SIMPLIFY_PAGE",
        mode: mode,
        sensitivity: sensitivity,
        level: level,
        speed: speed,
        packed: packed,
        highlight: highlight,
        apiUrl: API_BASE_URL,
      });

      if (response?.stats) {
        updateStats(response.stats);
      }

      if (response && response.success) {
        const changed = response.stats?.changed ?? 0;
        isSimplified = changed > 0;
        updateButtonState();

        const effectiveMode = (response.stats?.mode || mode || "llm").toLowerCase();
        const fallbackCount = response.stats?.fallback ?? 0;
        const skippedCount = response.stats?.skipped ?? 0;

        if (response.error) {
          showStatus(
            `Partial error: ${response.error} (simplified ${changed} paragraph${changed === 1 ? "" : "s"}).`,
            false,
            "warning"
          );
        } else if (response.warning) {
          showStatus(`Warning: ${response.warning}`, false, "warning");
        } else if (effectiveMode === "llm" && fallbackCount > 0) {
          showStatus(
            `Warning: ${fallbackCount} paragraph${fallbackCount === 1 ? "" : "s"} triggered fallback in AI (LLM) mode. Simplified ${changed}.`,
            false,
            "warning"
          );
        } else if (skippedCount > 0) {
          showStatus(
            `Warning: ${skippedCount} paragraph${skippedCount === 1 ? "" : "s"} skipped. Simplified ${changed}.`,
            false,
            "warning"
          );
        } else {
          showStatus(`Simplified ${changed} paragraph${changed === 1 ? "" : "s"}.`, false, "info");
          statusHideTimer = setTimeout(hideStatus, 3000);
        }
      } else {
        const changed = response?.stats?.changed ?? 0;
        isSimplified = changed > 0;
        updateButtonState();
        const errMsg = response?.error || "Unknown simplification error.";
        showStatus(`Error: ${errMsg}`, false, "error");
      }
    } catch (err) {
      showStatus(`Failed to connect to page: ${err.message}`, false, "error");
      updateButtonState();
    }
  }
});

// Settings / Debug drawer toggle
if (btnToggleDebug && debugPanel) {
  btnToggleDebug.addEventListener("click", () => {
    const isHidden = debugPanel.classList.toggle("hidden");
    btnToggleDebug.setAttribute("aria-expanded", isHidden ? "false" : "true");
  });
}

// Benchmark summary link
linkBenchmark.addEventListener("click", (e) => {
  e.preventDefault();
  chrome.tabs.create({ url: `${API_BASE_URL}/benchmark/summary` });
});

// ==========================================
// Tab 2: In-Popup Scratchpad Implementation
// ==========================================

function setupScratchpad() {
  // Input word and char count
  scratchpadInput.addEventListener("input", () => {
    updateScratchpadCounts();
    if (chrome?.storage?.local) {
      chrome.storage.local.set({ scratchpad_input: scratchpadInput.value });
    }
  });

  // Clear button
  btnClearScratchpad.addEventListener("click", () => {
    scratchpadInput.value = "";
    currentSimplifiedResult = "";
    if (outputSimplifiedText) outputSimplifiedText.textContent = "";
    if (outputOriginalText) outputOriginalText.textContent = "";
    updateScratchpadCounts();
    scratchpadOutputCard.classList.add("hidden");
    hideScratchpadStatus();
    if (chrome?.storage?.local) {
      chrome.storage.local.remove(["scratchpad_input", "scratchpad_output"]);
    }
    scratchpadInput.focus();
  });

  // Paste selection from active tab
  btnPasteSelection.addEventListener("click", async () => {
    await prefillScratchpadFromTabSelection(true);
  });

  // View mode toggles (optional if removed from compact UI)
  if (btnViewSimplified) btnViewSimplified.addEventListener("click", () => switchScratchpadView("simplified"));
  if (btnViewOriginal) btnViewOriginal.addEventListener("click", () => switchScratchpadView("original"));
  if (btnViewDiff) btnViewDiff.addEventListener("click", () => switchScratchpadView("diff"));

  // 1-Click Copy Button
  btnCopySimplified.addEventListener("click", copySimplifiedText);

  // Simplify button
  btnScratchpadSimplify.addEventListener("click", runScratchpadSimplify);
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function computeWordDiff(origStr, simpStr) {
  const origTokens = origStr.split(/(\s+)/);
  const simpTokens = simpStr.split(/(\s+)/);

  const origWords = [];
  origTokens.forEach((t, idx) => {
    if (!/^\s+$/.test(t) && t.length > 0) {
      origWords.push({ token: t, idx });
    }
  });

  const simpWords = [];
  simpTokens.forEach((t, idx) => {
    if (!/^\s+$/.test(t) && t.length > 0) {
      simpWords.push({ token: t, idx });
    }
  });

  const N = origWords.length;
  const M = simpWords.length;

  if (N === 0 || M === 0 || N * M > 250000) {
    return {
      beforeHtml: escapeHtml(origStr),
      afterHtml: escapeHtml(simpStr),
    };
  }

  const dp = Array.from({ length: N + 1 }, () => new Uint16Array(M + 1));
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < M; j++) {
      if (origWords[i].token.toLowerCase() === simpWords[j].token.toLowerCase()) {
        dp[i + 1][j + 1] = dp[i][j] + 1;
      } else {
        dp[i + 1][j + 1] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const matchedOrig = new Set();
  const matchedSimp = new Set();

  let i = N, j = M;
  while (i > 0 && j > 0) {
    if (origWords[i - 1].token.toLowerCase() === simpWords[j - 1].token.toLowerCase()) {
      matchedOrig.add(origWords[i - 1].idx);
      matchedSimp.add(simpWords[j - 1].idx);
      i--;
      j--;
    } else if (dp[i - 1][j] >= dp[i][j - 1]) {
      i--;
    } else {
      j--;
    }
  }

  let beforeHtml = "";
  origTokens.forEach((t, idx) => {
    if (/^\s+$/.test(t)) {
      beforeHtml += escapeHtml(t);
    } else if (matchedOrig.has(idx)) {
      beforeHtml += escapeHtml(t);
    } else {
      beforeHtml += `<span class="diff-del">${escapeHtml(t)}</span>`;
    }
  });

  let afterHtml = "";
  simpTokens.forEach((t, idx) => {
    if (/^\s+$/.test(t)) {
      afterHtml += escapeHtml(t);
    } else if (matchedSimp.has(idx)) {
      afterHtml += escapeHtml(t);
    } else {
      afterHtml += `<span class="diff-ins">${escapeHtml(t)}</span>`;
    }
  });

  return { beforeHtml, afterHtml };
}

function displayScratchpadResults(inputText, data) {
  currentSimplifiedResult = data.simplified_text || inputText;

  // Fill simplified output text
  outputSimplifiedText.textContent = currentSimplifiedResult;
  if (outputOriginalText) outputOriginalText.textContent = inputText;

  if (diffOriginalContent && diffSimplifiedContent) {
    const { beforeHtml, afterHtml } = computeWordDiff(inputText, currentSimplifiedResult);
    diffOriginalContent.innerHTML = beforeHtml;
    diffSimplifiedContent.innerHTML = afterHtml;
  }

  if (data.changed) {
    outputSimplifiedText.classList.add("readable-page-changed");
  } else {
    outputSimplifiedText.classList.remove("readable-page-changed");
  }

  // Default to simplified view
  switchScratchpadView("simplified");
  scratchpadOutputCard.classList.remove("hidden");
  hideScratchpadStatus();

  // Persist result in chrome storage
  if (chrome?.storage?.local) {
    chrome.storage.local.set({
      scratchpad_input: inputText,
      scratchpad_output: data,
    });
  }
}

function updateScratchpadCounts() {
  const text = scratchpadInput.value || "";
  const chars = text.length;
  const words = text.trim() ? text.trim().split(/\s+/).filter(Boolean).length : 0;
  scratchpadCharCount.textContent = `${chars} characters • ${words} words`;
}

async function prefillScratchpadFromTabSelection(explicitClick = false) {
  if (!currentTabId) {
    const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tabs || tabs.length === 0) return;
    currentTabId = tabs[0].id;
  }

  try {
    const res = await chrome.tabs.sendMessage(currentTabId, { action: "GET_SELECTION" });
    if (res && res.selectedText && res.selectedText.trim()) {
      if (explicitClick || !scratchpadInput.value.trim()) {
        scratchpadInput.value = res.selectedText.trim();
        updateScratchpadCounts();
        if (explicitClick) {
          showScratchpadStatus("Selection loaded from active tab!", false, "info");
          scratchpadStatusHideTimer = setTimeout(hideScratchpadStatus, 2000);
        }
      }
    } else if (explicitClick) {
      showScratchpadStatus("No text currently highlighted on the page.", false, "info");
      scratchpadStatusHideTimer = setTimeout(hideScratchpadStatus, 2000);
    }
  } catch (err) {
    if (explicitClick) {
      showScratchpadStatus("Could not query tab selection.", false, "warning");
      scratchpadStatusHideTimer = setTimeout(hideScratchpadStatus, 2000);
    }
  }
}

function showScratchpadStatus(message, isWorking = false, level = "info") {
  if (scratchpadStatusHideTimer) {
    clearTimeout(scratchpadStatusHideTimer);
    scratchpadStatusHideTimer = null;
  }
  scratchpadStatus.classList.remove("hidden", "status-error", "status-warning");
  if (level === "error") {
    scratchpadStatus.classList.add("status-error");
  } else if (level === "warning") {
    scratchpadStatus.classList.add("status-warning");
  }
  scratchpadStatusText.textContent = message;
  if (isWorking) {
    scratchpadSpinner.classList.remove("hidden");
  } else {
    scratchpadSpinner.classList.add("hidden");
  }
}

function hideScratchpadStatus() {
  if (scratchpadStatusHideTimer) {
    clearTimeout(scratchpadStatusHideTimer);
    scratchpadStatusHideTimer = null;
  }
  scratchpadStatus.classList.add("hidden");
  scratchpadStatus.classList.remove("status-error", "status-warning");
}

function switchScratchpadView(view) {
  if (btnViewSimplified) btnViewSimplified.classList.toggle("active", view === "simplified");
  if (btnViewOriginal) btnViewOriginal.classList.toggle("active", view === "original");
  if (btnViewDiff) btnViewDiff.classList.toggle("active", view === "diff");

  if (outputSimplifiedPanel) outputSimplifiedPanel.classList.toggle("hidden", view !== "simplified");
  if (outputOriginalPanel) outputOriginalPanel.classList.toggle("hidden", view !== "original");
  if (outputDiffPanel) outputDiffPanel.classList.toggle("hidden", view !== "diff");
}

async function copySimplifiedText() {
  if (!currentSimplifiedResult) return;

  try {
    await navigator.clipboard.writeText(currentSimplifiedResult);
    btnCopySimplified.classList.add("copied");
    if (copyIcon) copyIcon.textContent = "";
    copyLabel.textContent = "Copied!";

    setTimeout(() => {
      btnCopySimplified.classList.remove("copied");
      if (copyIcon) copyIcon.textContent = "";
      copyLabel.textContent = "Copy";
    }, 2000);
  } catch (err) {
    // Fallback for clipboard copy
    const textarea = document.createElement("textarea");
    textarea.value = currentSimplifiedResult;
    document.body.appendChild(textarea);
    textarea.select();
    document.execCommand("copy");
    textarea.remove();

    btnCopySimplified.classList.add("copied");
    if (copyIcon) copyIcon.textContent = "";
    copyLabel.textContent = "Copied!";
    setTimeout(() => {
      btnCopySimplified.classList.remove("copied");
      if (copyIcon) copyIcon.textContent = "";
      copyLabel.textContent = "Copy";
    }, 2000);
  }
}

async function parseHttpErrorDetail(response) {
  const fallback = `Server returned HTTP ${response.status}`;
  try {
    const rawText = await response.text();
    if (!rawText) return fallback;
    try {
      const errData = JSON.parse(rawText);
      if (typeof errData?.detail === "string" && errData.detail.trim()) {
        return errData.detail.trim();
      }
      if (Array.isArray(errData?.detail) && errData.detail.length > 0) {
        const msgs = errData.detail.map((d) => d?.msg || JSON.stringify(d)).filter(Boolean);
        if (msgs.length > 0) return msgs.join("; ");
      }
      if (errData?.detail && typeof errData.detail === "object") {
        return JSON.stringify(errData.detail);
      }
    } catch (jsonErr) {
      return rawText.trim().slice(0, 300) || fallback;
    }
    return fallback;
  } catch (readErr) {
    return fallback;
  }
}

async function runScratchpadSimplify() {
  const inputText = (scratchpadInput.value || "").trim();
  if (!inputText) {
    showScratchpadStatus("Please enter or paste text to simplify.", false, "warning");
    scratchpadInput.focus();
    return;
  }

  const mode = VALID_MODES.has(scratchpadModeSelect?.value) ? scratchpadModeSelect.value : "llm";
  const { level, sensitivity } = resolveTierConfig(currentTier);
  const speed = LOCKED_SPEED;
  btnScratchpadSimplify.disabled = true;
  showScratchpadStatus(`Simplifying text with ${formatEngineLabel(mode)}...`, true, "info");

  try {
    const response = await fetch(`${API_BASE_URL}/simplify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: inputText,
        mode: mode,
        sensitivity: sensitivity,
        level: level,
        speed: speed,
      }),
    });

    if (!response.ok) {
      throw new Error(await parseHttpErrorDetail(response));
    }

    const data = await response.json();
    displayScratchpadResults(inputText, data);

    if (mode === "llm" && (data.fallback_used || data.selected_engine === "rules")) {
      const reason = data.fallback_reason ? ` (${data.fallback_reason})` : "";
      showScratchpadStatus(
        `Warning: AI mode triggered fallback/original preservation${reason}.`,
        false,
        "warning"
      );
    }
  } catch (err) {
    showScratchpadStatus(`Error: ${err.message}`, false, "error");
  } finally {
    btnScratchpadSimplify.disabled = false;
  }
}

// =========================================================================
// Tab 3: Page Appearance (Reading Comfort Customization)
// =========================================================================

function normalizeAppearance(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const fontFamily = Object.prototype.hasOwnProperty.call(APPEARANCE_FONT_MAP, src.fontFamily)
    ? src.fontFamily
    : "default";

  let fontSize = null;
  if (typeof src.fontSize === "number" && Number.isFinite(src.fontSize)) {
    fontSize = Math.min(26, Math.max(14, Math.round(src.fontSize)));
  }

  let lineHeight = null;
  if (typeof src.lineHeight === "number" && Number.isFinite(src.lineHeight)) {
    lineHeight = Math.min(2.2, Math.max(1.2, Math.round(src.lineHeight * 10) / 10));
  }

  const hexRegex = /^#[0-9a-fA-F]{6}$/;
  const textColor = typeof src.textColor === "string" && hexRegex.test(src.textColor.trim())
    ? src.textColor.trim().toLowerCase()
    : "";
  const backgroundColor = typeof src.backgroundColor === "string" && hexRegex.test(src.backgroundColor.trim())
    ? src.backgroundColor.trim().toLowerCase()
    : "";

  let preset = "custom";
  for (const [key, p] of Object.entries(APPEARANCE_PRESETS)) {
    if (
      p.fontFamily === fontFamily &&
      p.fontSize === fontSize &&
      p.lineHeight === lineHeight &&
      p.textColor === textColor &&
      p.backgroundColor === backgroundColor
    ) {
      preset = key;
      break;
    }
  }

  return {
    preset,
    fontFamily,
    fontSize,
    lineHeight,
    textColor,
    backgroundColor,
  };
}

function loadAppearanceSettings(rawAppearance) {
  currentAppearance = normalizeAppearance(rawAppearance);
  applyAppearanceToControls(currentAppearance);
  updateAppearancePreview(currentAppearance);
}

function applyAppearanceToControls(appearance) {
  presetButtons.forEach((btn) => {
    const isActive = btn.getAttribute("data-preset") === appearance.preset;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-pressed", isActive ? "true" : "false");
  });

  if (appearanceFontSelect) {
    appearanceFontSelect.value = appearance.fontFamily;
  }

  if (appearanceFontSizeInput && appearanceFontSizeVal && btnAutoFontSize) {
    const isAutoSize = appearance.fontSize === null;
    appearanceFontSizeInput.value = isAutoSize ? "18" : String(appearance.fontSize);
    appearanceFontSizeVal.textContent = isAutoSize ? "Auto" : `${appearance.fontSize}px`;
    btnAutoFontSize.classList.toggle("active", isAutoSize);
  }

  if (appearanceLineHeightInput && appearanceLineHeightVal && btnAutoLineHeight) {
    const isAutoLine = appearance.lineHeight === null;
    appearanceLineHeightInput.value = isAutoLine ? "1.6" : String(appearance.lineHeight);
    appearanceLineHeightVal.textContent = isAutoLine ? "Auto" : appearance.lineHeight.toFixed(1);
    btnAutoLineHeight.classList.toggle("active", isAutoLine);
  }

  if (appearanceTextColorInput && appearanceTextColorVal && btnAutoTextColor) {
    const isAutoText = !appearance.textColor;
    appearanceTextColorInput.value = isAutoText ? "#0f172a" : appearance.textColor;
    appearanceTextColorVal.textContent = isAutoText ? "Default" : appearance.textColor;
    btnAutoTextColor.classList.toggle("active", isAutoText);
  }

  if (appearanceBgColorInput && appearanceBgColorVal && btnAutoBgColor) {
    const isAutoBg = !appearance.backgroundColor;
    appearanceBgColorInput.value = isAutoBg ? "#ffffff" : appearance.backgroundColor;
    appearanceBgColorVal.textContent = isAutoBg ? "Default" : appearance.backgroundColor;
    btnAutoBgColor.classList.toggle("active", isAutoBg);
  }
}

function updateAppearancePreview(appearance) {
  if (!appearancePreview) return;
  const cssFont = APPEARANCE_FONT_MAP[appearance.fontFamily] || "";
  appearancePreview.style.fontFamily = cssFont || "";
  appearancePreview.style.fontSize = appearance.fontSize ? `${appearance.fontSize}px` : "13px";
  appearancePreview.style.lineHeight = appearance.lineHeight ? String(appearance.lineHeight) : "1.5";
  appearancePreview.style.color = appearance.textColor || "";
  appearancePreview.style.backgroundColor = appearance.backgroundColor || "";
}

async function saveAndApplyAppearance(nextAppearance) {
  currentAppearance = normalizeAppearance(nextAppearance);
  applyAppearanceToControls(currentAppearance);
  updateAppearancePreview(currentAppearance);

  if (chrome?.storage?.local) {
    chrome.storage.local.set({ readable_appearance: currentAppearance });
  }

  let targetTabId = currentTabId;
  if (!targetTabId && chrome?.tabs?.query) {
    try {
      const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tabs && tabs.length > 0) {
        targetTabId = tabs[0].id;
        currentTabId = targetTabId;
      }
    } catch (e) {}
  }

  if (targetTabId && chrome?.tabs?.sendMessage) {
    try {
      await chrome.tabs.sendMessage(targetTabId, {
        action: "APPLY_APPEARANCE",
        appearance: currentAppearance,
      });
    } catch (err) {
      console.debug("Appearance sync message skipped:", err.message);
    }
  }
}

function setupAppearance() {
  presetButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const presetKey = btn.getAttribute("data-preset");
      const preset = APPEARANCE_PRESETS[presetKey] || DEFAULT_APPEARANCE;
      saveAndApplyAppearance({ ...preset });
    });
  });

  if (appearanceFontSelect) {
    appearanceFontSelect.addEventListener("change", () => {
      saveAndApplyAppearance({
        ...currentAppearance,
        fontFamily: appearanceFontSelect.value,
      });
    });
  }

  if (appearanceFontSizeInput) {
    appearanceFontSizeInput.addEventListener("input", () => {
      const val = parseInt(appearanceFontSizeInput.value, 10);
      saveAndApplyAppearance({
        ...currentAppearance,
        fontSize: Number.isFinite(val) ? val : 18,
      });
    });
  }

  if (btnAutoFontSize) {
    btnAutoFontSize.addEventListener("click", () => {
      saveAndApplyAppearance({
        ...currentAppearance,
        fontSize: null,
      });
    });
  }

  if (appearanceLineHeightInput) {
    appearanceLineHeightInput.addEventListener("input", () => {
      const val = parseFloat(appearanceLineHeightInput.value);
      saveAndApplyAppearance({
        ...currentAppearance,
        lineHeight: Number.isFinite(val) ? val : 1.6,
      });
    });
  }

  if (btnAutoLineHeight) {
    btnAutoLineHeight.addEventListener("click", () => {
      saveAndApplyAppearance({
        ...currentAppearance,
        lineHeight: null,
      });
    });
  }

  if (appearanceTextColorInput) {
    appearanceTextColorInput.addEventListener("input", () => {
      saveAndApplyAppearance({
        ...currentAppearance,
        textColor: appearanceTextColorInput.value,
      });
    });
  }

  if (btnAutoTextColor) {
    btnAutoTextColor.addEventListener("click", () => {
      saveAndApplyAppearance({
        ...currentAppearance,
        textColor: "",
      });
    });
  }

  if (appearanceBgColorInput) {
    appearanceBgColorInput.addEventListener("input", () => {
      saveAndApplyAppearance({
        ...currentAppearance,
        backgroundColor: appearanceBgColorInput.value,
      });
    });
  }

  if (btnAutoBgColor) {
    btnAutoBgColor.addEventListener("click", () => {
      saveAndApplyAppearance({
        ...currentAppearance,
        backgroundColor: "",
      });
    });
  }

  if (btnResetAppearance) {
    btnResetAppearance.addEventListener("click", () => {
      saveAndApplyAppearance({ ...DEFAULT_APPEARANCE });
    });
  }
}

// =========================================================================
// Tab 4: Text-to-Speech (Speech)
// =========================================================================

const TTS_PLAY_SVG = '<svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor" stroke="none"><polygon points="6 4 20 12 6 20 6 4"/></svg>';
const TTS_PAUSE_SVG = '<svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor" stroke="none"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>';

let ttsPrefs = {
  rate: 1.0,
  voiceName: "",
  source: "page",
};

let ttsLiveState = {
  isPlaying: false,
  isPaused: false,
  currentIndex: 0,
  totalItems: 0,
  rate: 1.0,
  voiceName: "",
  source: "page",
  currentText: "",
  lastError: "",
};

let ttsRateThrottleTimer = null;
let pendingTtsRate = null;

function clampTtsRatePopup(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return 1.0;
  return Math.min(2.0, Math.max(0.5, Math.round(num * 100) / 100));
}

function persistTtsPrefs() {
  if (chrome?.storage?.local) {
    chrome.storage.local.set({ readable_tts: { ...ttsPrefs } });
  }
}

function updateTtsSourceButtons(source) {
  const normalized = source === "scratchpad" ? "scratchpad" : "page";
  ttsPrefs.source = normalized;
  if (ttsSourcePageBtn) {
    const active = normalized === "page";
    ttsSourcePageBtn.classList.toggle("active", active);
    ttsSourcePageBtn.setAttribute("aria-pressed", active ? "true" : "false");
  }
  if (ttsSourceScratchpadBtn) {
    const active = normalized === "scratchpad";
    ttsSourceScratchpadBtn.classList.toggle("active", active);
    ttsSourceScratchpadBtn.setAttribute("aria-pressed", active ? "true" : "false");
  }
}

function updateTtsSpeedControls(rate) {
  const clamped = clampTtsRatePopup(rate);
  ttsPrefs.rate = clamped;
  if (ttsSpeedSlider) ttsSpeedSlider.value = String(clamped);
  if (ttsSpeedVal) {
    const formatted = Number.isInteger(clamped * 10) ? `${clamped.toFixed(1)}x` : `${clamped}x`;
    ttsSpeedVal.textContent = formatted;
  }
  ttsSpeedPills.forEach((pill) => {
    const pillRate = clampTtsRatePopup(pill.getAttribute("data-rate"));
    pill.classList.toggle("active", Math.abs(pillRate - clamped) < 0.01);
  });
}

function applyTtsState(state) {
  if (!state || typeof state !== "object") return;
  ttsLiveState = { ...ttsLiveState, ...state };

  const isPlaying = Boolean(state.isPlaying);
  const isPaused = Boolean(state.isPaused);
  const total = Number(state.totalItems || 0);
  const idx = Number(state.currentIndex || 0);

  if (ttsPlayIcon) {
    ttsPlayIcon.innerHTML = isPlaying ? TTS_PAUSE_SVG : TTS_PLAY_SVG;
  }
  if (ttsPlayLabel) {
    ttsPlayLabel.textContent = isPlaying ? "Pause" : isPaused ? "Resume" : "Play";
  }

  if (btnTtsStop) btnTtsStop.disabled = !isPlaying && !isPaused;
  if (btnTtsPrev) btnTtsPrev.disabled = (!isPlaying && !isPaused) || idx <= 0;
  if (btnTtsNext) btnTtsNext.disabled = (!isPlaying && !isPaused) || idx + 1 >= total;

  if (ttsStatusBadge) {
    ttsStatusBadge.classList.remove("playing", "paused", "error");
    if (state.lastError) {
      ttsStatusBadge.textContent = "Error";
      ttsStatusBadge.classList.add("error");
    } else if (isPlaying) {
      ttsStatusBadge.textContent = "Speaking";
      ttsStatusBadge.classList.add("playing");
    } else if (isPaused) {
      ttsStatusBadge.textContent = "Paused";
      ttsStatusBadge.classList.add("paused");
    } else {
      ttsStatusBadge.textContent = "Idle";
    }
  }

  if (ttsStatusTitle) {
    if (state.lastError) {
      ttsStatusTitle.textContent = "Playback error";
    } else if (isPlaying && total > 0) {
      ttsStatusTitle.textContent = `Reading paragraph ${idx + 1} of ${total}`;
    } else if (isPaused && total > 0) {
      ttsStatusTitle.textContent = `Paused at paragraph ${idx + 1} of ${total}`;
    } else {
      ttsStatusTitle.textContent = "Ready to read simplified text";
    }
  }

  if (ttsStatusPreview) {
    if (state.lastError) {
      ttsStatusPreview.textContent = state.lastError;
    } else if ((isPlaying || isPaused) && state.currentText) {
      ttsStatusPreview.textContent = state.currentText;
    } else {
      ttsStatusPreview.textContent = "Press Play to listen to the simplified page or pasted text.";
    }
  }

  if (typeof state.rate === "number" && (isPlaying || isPaused)) {
    updateTtsSpeedControls(state.rate);
  }
  if (typeof state.voiceName === "string" && ttsVoiceSelect && (isPlaying || isPaused)) {
    ttsVoiceSelect.value = state.voiceName;
  }
}

function loadTtsSettings(rawTts) {
  const src = rawTts && typeof rawTts === "object" ? rawTts : {};
  const rate = clampTtsRatePopup(src.rate !== undefined ? src.rate : 1.0);
  const voiceName = typeof src.voiceName === "string" ? src.voiceName : "";
  const source = src.source === "scratchpad" ? "scratchpad" : "page";

  ttsPrefs = { rate, voiceName, source };
  updateTtsSourceButtons(source);
  updateTtsSpeedControls(rate);
  if (ttsVoiceSelect && voiceName) {
    ttsVoiceSelect.value = voiceName;
  }
}

async function sendRuntimeMessage(payload) {
  if (!chrome?.runtime?.sendMessage) return null;
  try {
    return await chrome.runtime.sendMessage(payload);
  } catch (err) {
    return null;
  }
}

async function loadTtsVoices() {
  if (!ttsVoiceSelect) return;
  const res = await sendRuntimeMessage({ action: "TTS_GET_VOICES" });
  const voices = res && Array.isArray(res.voices) ? res.voices : [];

  ttsVoiceSelect.innerHTML = "";
  const defaultOpt = document.createElement("option");
  defaultOpt.value = "";
  defaultOpt.textContent = "System Default";
  ttsVoiceSelect.appendChild(defaultOpt);

  voices.forEach((v) => {
    if (!v || !v.voiceName) return;
    const opt = document.createElement("option");
    opt.value = v.voiceName;
    opt.textContent = v.lang ? `${v.voiceName} (${v.lang})` : v.voiceName;
    ttsVoiceSelect.appendChild(opt);
  });

  if (ttsPrefs.voiceName) {
    const hasMatch = voices.some((v) => v.voiceName === ttsPrefs.voiceName);
    ttsVoiceSelect.value = hasMatch ? ttsPrefs.voiceName : "";
  }
}

async function syncTtsStateFromBackground() {
  const res = await sendRuntimeMessage({ action: "TTS_GET_STATE" });
  if (res && res.state) {
    applyTtsState(res.state);
  }
}

async function sendTtsRateUpdate(rate, immediate = false) {
  const clamped = clampTtsRatePopup(rate);
  updateTtsSpeedControls(clamped);
  persistTtsPrefs();

  if (immediate) {
    if (ttsRateThrottleTimer) {
      clearTimeout(ttsRateThrottleTimer);
      ttsRateThrottleTimer = null;
    }
    pendingTtsRate = null;
    const res = await sendRuntimeMessage({ action: "TTS_SET_RATE", rate: clamped });
    if (res && res.state) applyTtsState(res.state);
    return;
  }

  pendingTtsRate = clamped;
  if (!ttsRateThrottleTimer) {
    ttsRateThrottleTimer = setTimeout(async () => {
      ttsRateThrottleTimer = null;
      if (pendingTtsRate !== null) {
        const rateToSend = pendingTtsRate;
        pendingTtsRate = null;
        const res = await sendRuntimeMessage({ action: "TTS_SET_RATE", rate: rateToSend });
        if (res && res.state) applyTtsState(res.state);
      }
    }, 80);
  }
}

async function collectTtsItemsForSource(source) {
  if (source === "scratchpad") {
    const text = (
      currentSimplifiedResult ||
      (outputSimplifiedText ? outputSimplifiedText.textContent : "") ||
      (scratchpadInput ? scratchpadInput.value : "") ||
      ""
    ).trim();
    if (!text) {
      return { items: [], emptyMessage: "Simplify or paste text in the Paste tab first." };
    }
    const items = text
      .split(/\n+/)
      .map((s) => s.trim())
      .filter(Boolean);
    return { items, emptyMessage: "" };
  }

  // Page source
  let targetTabId = currentTabId;
  if (!targetTabId && chrome?.tabs?.query) {
    try {
      const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tabs && tabs.length > 0) {
        targetTabId = tabs[0].id;
        currentTabId = targetTabId;
      }
    } catch (e) {}
  }

  if (!targetTabId || !chrome?.tabs?.sendMessage) {
    return { items: [], emptyMessage: "No active webpage tab found." };
  }

  try {
    const res = await chrome.tabs.sendMessage(targetTabId, { action: "GET_SIMPLIFIED_TEXTS" });
    const items = res && Array.isArray(res.texts) ? res.texts.filter(Boolean) : [];
    if (items.length === 0) {
      return { items: [], emptyMessage: "Simplify the page first to read it aloud." };
    }
    return { items, tabId: targetTabId, emptyMessage: "" };
  } catch (err) {
    return { items: [], emptyMessage: "Simplify the page first to read it aloud." };
  }
}

function setupTTS() {
  const handleSourceSwitch = async (nextSource) => {
    const prevSource = ttsPrefs.source;
    updateTtsSourceButtons(nextSource);
    persistTtsPrefs();
    if (prevSource !== ttsPrefs.source && (ttsLiveState.isPlaying || ttsLiveState.isPaused)) {
      const res = await sendRuntimeMessage({ action: "TTS_STOP" });
      if (res && res.state) applyTtsState(res.state);
    }
  };

  if (ttsSourcePageBtn) {
    ttsSourcePageBtn.addEventListener("click", () => {
      handleSourceSwitch("page");
    });
  }

  if (ttsSourceScratchpadBtn) {
    ttsSourceScratchpadBtn.addEventListener("click", () => {
      handleSourceSwitch("scratchpad");
    });
  }

  if (btnTtsPlayPause) {
    btnTtsPlayPause.addEventListener("click", async () => {
      if (ttsLiveState.isPlaying) {
        const res = await sendRuntimeMessage({ action: "TTS_PAUSE" });
        if (res && res.state) applyTtsState(res.state);
        return;
      }
      if (ttsLiveState.isPaused) {
        const res = await sendRuntimeMessage({ action: "TTS_RESUME" });
        if (res && res.state) applyTtsState(res.state);
        return;
      }

      const { items, tabId, emptyMessage } = await collectTtsItemsForSource(ttsPrefs.source);
      if (items.length === 0) {
        if (ttsStatusTitle) ttsStatusTitle.textContent = "Nothing to read yet";
        if (ttsStatusPreview) ttsStatusPreview.textContent = emptyMessage;
        return;
      }

      const res = await sendRuntimeMessage({
        action: "TTS_PLAY",
        items,
        startIndex: 0,
        rate: ttsPrefs.rate,
        voiceName: ttsPrefs.voiceName,
        source: ttsPrefs.source,
        tabId: tabId || currentTabId || null,
      });
      if (res && res.state) applyTtsState(res.state);
    });
  }

  if (btnTtsStop) {
    btnTtsStop.addEventListener("click", async () => {
      const res = await sendRuntimeMessage({ action: "TTS_STOP" });
      if (res && res.state) applyTtsState(res.state);
    });
  }

  if (btnTtsPrev) {
    btnTtsPrev.addEventListener("click", async () => {
      const res = await sendRuntimeMessage({ action: "TTS_PREV" });
      if (res && res.state) applyTtsState(res.state);
    });
  }

  if (btnTtsNext) {
    btnTtsNext.addEventListener("click", async () => {
      const res = await sendRuntimeMessage({ action: "TTS_NEXT" });
      if (res && res.state) applyTtsState(res.state);
    });
  }

  if (ttsSpeedSlider) {
    ttsSpeedSlider.addEventListener("input", () => {
      sendTtsRateUpdate(ttsSpeedSlider.value, false);
    });
    ttsSpeedSlider.addEventListener("change", () => {
      sendTtsRateUpdate(ttsSpeedSlider.value, true);
    });
  }

  ttsSpeedPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      const rate = pill.getAttribute("data-rate");
      sendTtsRateUpdate(rate, true);
    });
  });

  if (ttsVoiceSelect) {
    ttsVoiceSelect.addEventListener("change", async () => {
      ttsPrefs.voiceName = ttsVoiceSelect.value || "";
      persistTtsPrefs();
      const res = await sendRuntimeMessage({
        action: "TTS_SET_VOICE",
        voiceName: ttsPrefs.voiceName,
      });
      if (res && res.state) applyTtsState(res.state);
    });
  }
}
