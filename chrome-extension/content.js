/**
 * Readable - Web Text Simplifier
 * Content Script (content.js)
 *
 * Implements article detection, Wikipedia and site chrome filtering,
 * chunked progressive batching (5 items per chunk, cap 50),
 * DOM token masking ([[R1X]]), seamless in-place replacement,
 * inline/floating selection simplification, and restoration.
 */

(function () {
  // Prevent duplicate execution if injected multiple times
  if (window.__readableInitialized) return;
  window.__readableInitialized = true;

  const DEFAULT_API_URL = "http://127.0.0.1:8000";
  const VALID_MODES = new Set(["llm", "hybrid", "rules"]);
  const VALID_SENSITIVITIES = new Set(["noticeable", "aggressive", "subtle"]);
  const VALID_LEVELS = new Set(["ultra_easy", "balanced"]);
  const VALID_SPEEDS = new Set(["fast", "standard"]);
  const DOM_TOKEN_REGEX = /\[\[R\d+X\]\]/g;
  const MAX_PARAGRAPHS = 50;
  const HERO_CHUNK_SIZE = 2;
  const CHUNK_SIZE = 5;
  const PIPELINE_DEPTH = 2;

  // Selectors for Wikipedia and site chrome elements that must be strictly excluded
  const EXCLUDED_SELECTORS = [
    ".mw-empty-elt",
    ".mw-editsection",
    ".reflist",
    ".references",
    ".mw-references-wrap",
    ".navbox",
    ".infobox",
    ".sidebar",
    ".vector-toc",
    "#toc",
    ".toc",
    ".hatnote",
    ".noprint",
    "#catlinks",
    ".catlinks",
    "table",
    ".reference",
    "figure",
    "figcaption",
    "nav",
    "header",
    "footer",
    "aside",
    "[aria-hidden='true']",
    ".metadata",
    ".gallery",
    ".gallerycaption",
    ".thumb",
    ".thumbcaption",
    ".mwe-math-element",
    ".mwe-math-fallback-image-inline",
    ".math",
    ".ambox",
    ".ombox",
    ".tmbox",
    ".mw-jump-link",
    ".shortdescription",
    ".sistersitebox",
    "[hidden]",
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    "[role='complementary']",
    "[role='dialog']",
    ".breadcrumb",
    ".breadcrumbs",
    ".comments",
    "#comments",
  ].join(", ");

  const PROHIBITED_TAGS = new Set([
    "NAV", "HEADER", "FOOTER", "ASIDE", "SCRIPT", "STYLE",
    "BUTTON", "FORM", "INPUT", "TEXTAREA", "SELECT", "NOSCRIPT",
    "PRE", "CODE", "FIGURE", "FIGCAPTION", "TABLE", "THEAD",
    "TBODY", "TFOOT", "TR", "TH", "TD"
  ]);

  // Global State for active tab
  let isPageSimplified = false;
  let isBatchingInProgress = false;
  let batchProgress = { current: 0, total: 0, changed: 0 };
  let highlightEnabled = false;
  let activeStats = {
    processed: 0,
    changed: 0,
    unchanged: 0,
    skipped: 0,
    kept: 0,
    fallback: 0,
    mode: "llm",
    orig_words_total: 0,
    simp_words_total: 0,
    word_reduction_pct: 0,
    avg_grade_before: null,
    avg_grade_after: null,
  };
  let lastErrorMessage = "";

  // Map of elements modified: element -> { originalHtml: string, tokens: Map }
  const modifiedElementsMap = new Map();

  // Selection tracking
  let savedSelectionRange = null;
  let savedSelectionText = "";
  let floatingBubbleElement = null;

  // Appearance customization state
  const DEFAULT_APPEARANCE = {
    fontFamily: "default",
    fontSize: null,
    lineHeight: null,
    textColor: "",
    backgroundColor: "",
  };

  const APPEARANCE_FONT_MAP = {
    default: "",
    opendyslexic: '"OpenDyslexic", sans-serif',
    verdana: "Verdana, Geneva, sans-serif",
    georgia: 'Georgia, "Times New Roman", serif',
    arial: 'Arial, "Helvetica Neue", Helvetica, sans-serif',
    system: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
  };

  let activeAppearance = { ...DEFAULT_APPEARANCE };
  let appearanceLoaded = false;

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

    return { fontFamily, fontSize, lineHeight, textColor, backgroundColor };
  }

  function ensureOpenDyslexicFontLoaded() {
    if (typeof document === "undefined" || typeof document.createElement !== "function") return;
    if (document.getElementById("readable-font-style")) return;
    const host = document.head || document.documentElement || document.body;
    if (!host || typeof host.appendChild !== "function") return;

    const regUrl = (typeof chrome !== "undefined" && chrome?.runtime?.getURL)
      ? chrome.runtime.getURL("fonts/OpenDyslexic-Regular.woff2")
      : "fonts/OpenDyslexic-Regular.woff2";
    const boldUrl = (typeof chrome !== "undefined" && chrome?.runtime?.getURL)
      ? chrome.runtime.getURL("fonts/OpenDyslexic-Bold.woff2")
      : "fonts/OpenDyslexic-Bold.woff2";

    const styleEl = document.createElement("style");
    styleEl.id = "readable-font-style";
    styleEl.textContent = [
      `@font-face { font-family: "OpenDyslexic"; src: url("${regUrl}") format("woff2"); font-weight: 400; font-style: normal; font-display: swap; }`,
      `@font-face { font-family: "OpenDyslexic"; src: url("${boldUrl}") format("woff2"); font-weight: 700; font-style: normal; font-display: swap; }`,
    ].join("\n");
    host.appendChild(styleEl);
  }

  function applyAppearanceStyles(rawAppearance) {
    activeAppearance = normalizeAppearance(rawAppearance);
    if (typeof document === "undefined" || typeof document.createElement !== "function") return;

    if (activeAppearance.fontFamily === "opendyslexic") {
      ensureOpenDyslexicFontLoaded();
    }

    const decls = [];
    const cssFont = APPEARANCE_FONT_MAP[activeAppearance.fontFamily] || "";
    if (cssFont) decls.push(`font-family: ${cssFont} !important;`);
    if (activeAppearance.fontSize !== null) decls.push(`font-size: ${activeAppearance.fontSize}px !important;`);
    if (activeAppearance.lineHeight !== null) decls.push(`line-height: ${activeAppearance.lineHeight} !important;`);
    if (activeAppearance.textColor) decls.push(`color: ${activeAppearance.textColor} !important;`);
    if (activeAppearance.backgroundColor) decls.push(`background-color: ${activeAppearance.backgroundColor} !important;`);

    let styleEl = document.getElementById("readable-appearance-style");
    if (decls.length === 0) {
      if (styleEl && styleEl.parentNode) {
        styleEl.textContent = "";
      }
      return;
    }

    if (!styleEl) {
      const host = document.head || document.documentElement || document.body;
      if (!host || typeof host.appendChild !== "function") return;
      styleEl = document.createElement("style");
      styleEl.id = "readable-appearance-style";
      host.appendChild(styleEl);
    }

    const rules = [
      `.readable-page-changed[data-readable-view="simplified"], .readable-page-changed[data-readable-view="simplified"]:hover, .readable-page-changed[data-readable-view="simplified"].readable-highlight-off, .readable-page-changed[data-readable-view="simplified"].readable-highlight-off:hover { ${decls.join(" ")} }`,
    ];
    if (activeAppearance.textColor) {
      rules.push(
        `.readable-page-changed[data-readable-view="simplified"] a, .readable-page-changed[data-readable-view="simplified"] a:visited { color: ${activeAppearance.textColor} !important; text-decoration: underline !important; }`
      );
    }
    if (activeAppearance.backgroundColor) {
      rules.push(
        `.readable-page-changed[data-readable-view="simplified"]:not(span), .readable-page-changed[data-readable-view="simplified"].readable-highlight-off:not(span) { padding: 6px 10px !important; border-radius: 6px !important; }`,
        `span.readable-page-changed[data-readable-view="simplified"], span.readable-page-changed[data-readable-view="simplified"].readable-highlight-off { padding: 1px 4px !important; border-radius: 3px !important; }`
      );
    }
    styleEl.textContent = rules.join("\n");
  }

  async function loadStoredAppearance(force = false) {
    if (appearanceLoaded && !force) return activeAppearance;
    if (typeof chrome !== "undefined" && chrome?.storage?.local) {
      try {
        const stored = await chrome.storage.local.get(["readable_appearance"]);
        applyAppearanceStyles(stored && stored.readable_appearance ? stored.readable_appearance : DEFAULT_APPEARANCE);
        appearanceLoaded = true;
      } catch (e) {}
    }
    return activeAppearance;
  }

  loadStoredAppearance();

  if (typeof chrome !== "undefined" && chrome?.storage?.onChanged?.addListener) {
    chrome.storage.onChanged.addListener((changes, areaName) => {
      if (areaName === "local" && Object.prototype.hasOwnProperty.call(changes, "readable_appearance")) {
        applyAppearanceStyles(changes.readable_appearance.newValue || DEFAULT_APPEARANCE);
      }
    });
  }

  /**
   * 1. ARTICLE DETECTION & VISIBILITY
   * Checks element and ancestor visibility via attributes, computed styles, and layout dimensions.
   */
  function isVisibleElement(node) {
    if (!node || node.nodeType !== Node.ELEMENT_NODE) return false;

    let curr = node;
    while (curr && curr.nodeType === Node.ELEMENT_NODE) {
      if (curr.hasAttribute && (curr.hasAttribute("hidden") || curr.getAttribute("aria-hidden") === "true")) {
        return false;
      }
      if (typeof window !== "undefined" && typeof window.getComputedStyle === "function") {
        const style = window.getComputedStyle(curr);
        if (
          style &&
          (style.display === "none" ||
            style.visibility === "hidden" ||
            style.opacity === "0" ||
            parseFloat(style.opacity) === 0)
        ) {
          return false;
        }
      }
      curr = curr.parentElement;
    }

    if (
      !node.offsetParent &&
      node.tagName !== "BODY" &&
      node.tagName !== "HTML" &&
      node.offsetWidth === 0 &&
      node.offsetHeight === 0
    ) {
      return false;
    }

    return true;
  }

  /**
   * Locates the primary reading/content container on the page.
   * Prioritizes visible Wikipedia containers, then picks the largest valid visible prose container.
   */
  function findArticleContainer() {
    const wikiSelectors = [
      "#mw-content-text > .mw-parser-output",
      "#mw-content-text .mw-parser-output",
      ".mw-parser-output",
      "#mw-content-text",
      "#bodyContent",
    ];
    const genericSelectors = [
      "article",
      "main",
      "[itemprop='articleBody']",
      "[role='main']",
      ".post-content",
      ".entry-content",
      ".story-body",
      ".article-content",
      ".article-body",
      "#article-body",
      "#content",
      "#main-content",
    ];

    for (const selector of wikiSelectors) {
      const matches = document.querySelectorAll(selector);
      let bestWikiEl = null;
      let bestWikiLen = 150;
      matches.forEach((el) => {
        if (!isVisibleElement(el)) return;
        const text = (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();
        if (text.length > bestWikiLen) {
          bestWikiLen = text.length;
          bestWikiEl = el;
        }
      });
      if (bestWikiEl) {
        return bestWikiEl;
      }
    }

    const seen = new Set();
    const candidates = [];
    for (const selector of genericSelectors) {
      const matches = document.querySelectorAll(selector);
      matches.forEach((el) => {
        if (seen.has(el)) return;
        seen.add(el);
        if (!isVisibleElement(el)) return;
        if ((el.matches && el.matches(EXCLUDED_SELECTORS)) || (el.closest && el.closest(EXCLUDED_SELECTORS))) {
          return;
        }
        const textLen = (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim().length;
        if (textLen <= 150) return;
        const eligibleNodes = scanParagraphElements(el);
        const proseScore = eligibleNodes.reduce(
          (sum, node) => sum + (node.textContent || "").replace(/\s+/g, " ").trim().length,
          0
        );
        candidates.push({ el, proseScore, textLen });
      });
    }

    if (candidates.length > 0) {
      let best = candidates[0];
      for (let i = 1; i < candidates.length; i++) {
        const cand = candidates[i];
        const candHasProse = cand.proseScore > 0;
        const bestHasProse = best.proseScore > 0;
        if (candHasProse && !bestHasProse) {
          best = cand;
        } else if (candHasProse === bestHasProse) {
          const candScore = candHasProse ? cand.proseScore : cand.textLen;
          const bestScore = bestHasProse ? best.proseScore : best.textLen;
          if (candScore > bestScore) {
            best = cand;
          }
        }
      }
      return best.el;
    }

    return document.body;
  }

  /**
   * 2. PARAGRAPH SCANNING & QUALITY PROFILING
   * Scans suitable prose elements within the article container.
   * Strictly filters out Wikipedia/site chrome and applies quality filters.
   */
  function scanParagraphElements(container) {
    const candidateNodes = container.querySelectorAll("p, li, blockquote");
    const eligibleElements = [];

    candidateNodes.forEach((node) => {
      // Exclude hidden elements or elements inside hidden ancestors
      if (!isVisibleElement(node)) return;
      if (node.isContentEditable) return;

      // Avoid container block if it contains nested paragraph-level or list-item candidate nodes
      if (node.querySelector && node.querySelector("p, blockquote, li")) return;

      // Strictly filter out Wikipedia and site chrome elements
      if ((node.matches && node.matches(EXCLUDED_SELECTORS)) || (node.closest && node.closest(EXCLUDED_SELECTORS))) {
        return;
      }

      // Prohibited parent tags traversal up to container
      let parent = node.parentElement;
      let insideProhibited = false;
      while (parent && parent !== container) {
        if (PROHIBITED_TAGS.has(parent.tagName)) {
          insideProhibited = true;
          break;
        }
        parent = parent.parentElement;
      }
      if (insideProhibited) return;

      const normalizedText = (node.textContent || "").replace(/\s+/g, " ").trim();
      const words = normalizedText.split(/\s+/).filter(Boolean);
      const alphaWords = words.filter((w) => /[a-zA-Z]/.test(w));

      // Prose quality filters:
      // Paragraph length >= 60 characters and word count >= 10 words, with >= 8 real prose words.
      if (normalizedText.length < 60 || words.length < 10 || alphaWords.length < 8) {
        return;
      }

      // Reject link-heavy / token-heavy nodes with negligible unmasked prose
      const { maskedText } = maskElementContent(node);
      const unmaskedProse = maskedText.replace(/\[\[R\d+X\]\]/g, " ").replace(/\s+/g, " ").trim();
      const unmaskedAlphaWords = unmaskedProse.split(/\s+/).filter((w) => /[a-zA-Z]/.test(w));
      if (unmaskedProse.length < 25 || unmaskedAlphaWords.length < 5) {
        return;
      }

      eligibleElements.push(node);
    });

    return eligibleElements;
  }

  const ATOMIC_TAGS = new Set([
    "A", "SUP", "SUB", "CODE", "KBD", "VAR", "SAMP",
    "IMG", "SVG", "CANVAS", "AUDIO", "VIDEO",
    "INPUT", "BUTTON", "SELECT", "TEXTAREA"
  ]);

  const ATOMIC_SELECTORS = [
    "a", "sup", "sub", "code", "kbd", "var", "samp",
    "img", "svg", "canvas", "audio", "video",
    ".reference", ".mwe-math-element", "[role='img']"
  ].join(", ");

  const NON_TEXT_ATOMIC_TAGS = new Set([
    "CODE", "KBD", "VAR", "SAMP",
    "IMG", "SVG", "CANVAS", "AUDIO", "VIDEO", "MATH",
    "INPUT", "BUTTON", "SELECT", "TEXTAREA"
  ]);

  const NON_TEXT_ATOMIC_SELECTORS = [
    "code", "kbd", "var", "samp",
    "img", "svg", "canvas", "audio", "video", "math",
    ".mwe-math-element", "[role='img']"
  ].join(", ");

  function isCitationSupNode(node) {
    if (!node || node.nodeType !== Node.ELEMENT_NODE) return false;
    if (node.matches && node.matches(".reference")) return true;
    if (node.tagName === "SUP") {
      const txt = (node.textContent || "").trim();
      if (/^\[[^\]]+\]$/.test(txt)) return true;
      if (node.querySelector && node.querySelector("a[href^='#cite'], a[href*='cite_note']")) {
        return true;
      }
    }
    return false;
  }

  /**
   * 3. DOM TOKEN MASKING ([[R1X]], [[R2X]])
   * Extracts text while replacing atomic inline child elements (links, citations, code)
   * with unique tokens, while recursively processing transparent inline containers (<span>, etc.)
   * so that prose within styling wrappers is fully preserved and simplified.
   * When options.unmaskLinksAndCitations is true (Super Easy mode), extracts <a> link text
   * as normal readable words and strips noisy .reference / sup footnote citations ([57]),
   * keeping only non-text inline tags (img, svg, code, math) atomic.
   */
  function maskElementContent(element, options = {}) {
    const tokenMap = new Map();
    let tokenIndex = 1;
    const unmaskLinksAndCitations = Boolean(options.unmaskLinksAndCitations);

    function processNode(node) {
      if (node.nodeType === Node.TEXT_NODE) {
        return node.textContent;
      }

      if (node.nodeType === Node.ELEMENT_NODE) {
        if (node.tagName === "BR") {
          return " ";
        }
        // Strip or ignore unwanted inline chrome like edit links or noprint tags
        if (node.matches && node.matches(".mw-editsection, .noprint")) {
          return "";
        }

        if (unmaskLinksAndCitations) {
          // Strip noisy Wikipedia/academic footnote citations ([1], [57], .reference)
          if (isCitationSupNode(node)) {
            return "";
          }
          // Keep only non-text inline elements (code, images, svg, math) atomic
          const isNonTextAtomic =
            NON_TEXT_ATOMIC_TAGS.has(node.tagName) ||
            (node.matches && node.matches(NON_TEXT_ATOMIC_SELECTORS));
          if (isNonTextAtomic) {
            const token = `[[R${tokenIndex}X]]`;
            tokenIndex++;
            tokenMap.set(token, node.outerHTML);
            return token;
          }
          // Unwrap <a> links and phrasing tags so LLM sees full natural prose
          let innerUnmasked = "";
          node.childNodes.forEach((child) => {
            innerUnmasked += processNode(child);
          });
          return innerUnmasked;
        }

        // Check if node should be treated as an atomic token
        const isAtomic =
          ATOMIC_TAGS.has(node.tagName) ||
          (node.matches && node.matches(ATOMIC_SELECTORS));

        // Short inline phrasing elements (e.g., <strong>technical phrase</strong>)
        // If it's a styling element (B, STRONG, I, EM, MARK, ABBR) with <= 5 words and < 50 chars,
        // treat it as atomic to preserve the formatting tag around the phrase.
        const isShortStyling =
          node.matches &&
          node.matches("b, strong, i, em, mark, abbr, cite") &&
          node.textContent.trim().split(/\s+/).filter(Boolean).length <= 5 &&
          node.textContent.trim().length < 50;

        if (isAtomic || isShortStyling) {
          const token = `[[R${tokenIndex}X]]`;
          tokenIndex++;
          tokenMap.set(token, node.outerHTML);
          return token;
        }

        // Otherwise, it's a transparent wrapper (like <span>, <div>, or long formatted clause):
        // traverse inside its childNodes to preserve all inner prose and mask leaf atomic elements.
        let innerMasked = "";
        node.childNodes.forEach((child) => {
          innerMasked += processNode(child);
        });
        return innerMasked;
      }

      return "";
    }

    let maskedText = "";
    element.childNodes.forEach((child) => {
      maskedText += processNode(child);
    });

    return {
      maskedText: maskedText.replace(/\s+/g, " ").trim(),
      tokenMap: tokenMap,
    };
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  /**
   * Builds inline HTML with <mark class="readable-word-diff" title="Original: ...">
   * around exact modified words, keeping unchanged words and DOM tokens intact.
   */
  function buildInlineDiffHtml(origText, simpText, includeTitle = true) {
    if (!origText || !simpText) return escapeHtml(simpText || "");
    if (origText.trim() === simpText.trim()) return escapeHtml(simpText);

    const regex = /(\[\[R\d+X\]\]|[a-zA-Z0-9_\u00C0-\u024F]+(?:['\u2019-][a-zA-Z0-9_\u00C0-\u024F]+)*|\s+|[^\s\w]+)/g;

    function tokenize(text) {
      const tokens = [];
      let match;
      regex.lastIndex = 0;
      while ((match = regex.exec(text)) !== null) {
        if (match[0]) tokens.push(match[0]);
      }
      return tokens;
    }

    const isWord = (t) => /^\[\[R\d+X\]\]$/.test(t) || /[a-zA-Z0-9_\u00C0-\u024F]/.test(t);

    const origTokens = tokenize(origText);
    const simpTokens = tokenize(simpText);

    const origWords = [];
    origTokens.forEach((t, i) => {
      if (isWord(t)) origWords.push({ text: t, tokenIdx: i });
    });

    const simpWords = [];
    simpTokens.forEach((t, i) => {
      if (isWord(t)) simpWords.push({ text: t, tokenIdx: i });
    });

    const N = origWords.length;
    const M = simpWords.length;

    if (N === 0 || M === 0 || N * M > 250000) {
      return escapeHtml(simpText);
    }

    // Longest Common Subsequence DP table
    const dp = Array.from({ length: N + 1 }, () => new Uint16Array(M + 1));
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < M; j++) {
        if (origWords[i].text.toLowerCase() === simpWords[j].text.toLowerCase()) {
          dp[i + 1][j + 1] = dp[i][j] + 1;
        } else {
          dp[i + 1][j + 1] = Math.max(dp[i + 1][j], dp[i][j + 1]);
        }
      }
    }

    // Backtrack to get aligned matches
    const matchedPairs = [];
    let i = N, j = M;
    while (i > 0 && j > 0) {
      if (origWords[i - 1].text.toLowerCase() === simpWords[j - 1].text.toLowerCase()) {
        matchedPairs.push({ origWordIdx: i - 1, simpWordIdx: j - 1 });
        i--;
        j--;
      } else if (dp[i - 1][j] >= dp[i][j - 1]) {
        i--;
      } else {
        j--;
      }
    }
    matchedPairs.reverse();

    let origCursor = 0;
    let simpWordPtr = 0;
    const diffMap = new Map(); // simpWordIdx -> origTitle

    matchedPairs.forEach((pair) => {
      const origReplacedWords = [];
      while (origCursor < pair.origWordIdx) {
        origReplacedWords.push(origWords[origCursor].text);
        origCursor++;
      }
      const origTitle = origReplacedWords.length > 0 ? origReplacedWords.join(" ") : "";

      while (simpWordPtr < pair.simpWordIdx) {
        diffMap.set(simpWordPtr, origTitle);
        simpWordPtr++;
      }

      origCursor = pair.origWordIdx + 1;
      simpWordPtr = pair.simpWordIdx + 1;
    });

    const trailingOrig = [];
    while (origCursor < N) {
      trailingOrig.push(origWords[origCursor].text);
      origCursor++;
    }
    const trailingTitle = trailingOrig.length > 0 ? trailingOrig.join(" ") : "";
    while (simpWordPtr < M) {
      diffMap.set(simpWordPtr, trailingTitle);
      simpWordPtr++;
    }

    let html = "";
    let currentSimpWordIdx = 0;
    let inMark = false;
    let currentMarkTitle = "";

    for (let tIdx = 0; tIdx < simpTokens.length; tIdx++) {
      const token = simpTokens[tIdx];
      if (isWord(token)) {
        if (diffMap.has(currentSimpWordIdx)) {
          const title = diffMap.get(currentSimpWordIdx);
          if (inMark && currentMarkTitle !== title) {
            html += "</mark>";
            inMark = false;
          }
          if (!inMark) {
            const titleAttr = includeTitle
              ? (title ? ` title="Original: ${escapeHtml(title)}"` : ` title="Added for readability"`)
              : "";
            html += `<mark class="readable-word-diff"${titleAttr}>`;
            inMark = true;
            currentMarkTitle = title;
          }
          html += escapeHtml(token);
        } else {
          if (inMark) {
            html += "</mark>";
            inMark = false;
            currentMarkTitle = "";
          }
          html += escapeHtml(token);
        }
        currentSimpWordIdx++;
      } else {
        if (inMark) {
          if (currentSimpWordIdx < M && diffMap.has(currentSimpWordIdx) && diffMap.get(currentSimpWordIdx) === currentMarkTitle) {
            html += escapeHtml(token);
          } else {
            html += "</mark>";
            inMark = false;
            currentMarkTitle = "";
            html += escapeHtml(token);
          }
        } else {
          html += escapeHtml(token);
        }
      }
    }

    if (inMark) {
      html += "</mark>";
    }

    return html;
  }

  /**
   * 4. DOM RESTORATION FROM TOKENS
   * Replaces tokens back with their original child element outerHTML.
   */
  function restoreTokensToHtml(simplifiedText, tokenMap) {
    let restored = simplifiedText;
    tokenMap.forEach((outerHtml, token) => {
      restored = restored.split(token).join(outerHtml);
    });
    return restored;
  }

  /**
   * Parse FastAPI / HTTP error detail cleanly from a non-2xx response.
   */
  async function parseApiErrorDetail(response, fallbackLabel = "Request") {
    const fallbackMsg = `${fallbackLabel} returned HTTP ${response.status}`;
    try {
      let rawText = "";
      let parsedData = null;
      if (typeof response.text === "function") {
        rawText = await response.text();
        if (rawText) {
          try {
            parsedData = JSON.parse(rawText);
          } catch (e) {
            return rawText.trim().slice(0, 300) || fallbackMsg;
          }
        }
      } else if (typeof response.json === "function") {
        parsedData = await response.json().catch(() => null);
      }

      if (parsedData && typeof parsedData.detail === "string" && parsedData.detail.trim()) {
        return parsedData.detail.trim();
      }
      if (parsedData && Array.isArray(parsedData.detail) && parsedData.detail.length > 0) {
        const msgs = parsedData.detail
          .map((entry) => entry?.msg || JSON.stringify(entry))
          .filter(Boolean);
        if (msgs.length > 0) return msgs.join("; ");
      }
      if (parsedData && parsedData.detail && typeof parsedData.detail === "object") {
        return JSON.stringify(parsedData.detail);
      }
      return fallbackMsg;
    } catch (err) {
      return fallbackMsg;
    }
  }

  /**
   * Report batching progress to extension popup and background.
   */
  function reportBatchProgress(current, total, isComplete = false, extra = {}) {
    try {
      chrome.runtime.sendMessage({
        action: "SIMPLIFY_PROGRESS",
        current: current,
        total: total,
        changed: activeStats.changed,
        stats: activeStats,
        isComplete: isComplete,
        error: extra.error || null,
        warning: extra.warning || null,
      }).catch(() => {});
    } catch (e) {
      // Popup might be closed
    }
  }

  function orderElementsHeroFirst(elements) {
    if (!elements || elements.length <= 2) return elements;
    if (typeof window === "undefined" || typeof elements[0].getBoundingClientRect !== "function") {
      return elements;
    }
    const viewportTop = 0;
    const withPos = elements.map((el, domIdx) => {
      let rect = null;
      try {
        rect = el.getBoundingClientRect();
      } catch (e) {
        rect = null;
      }
      const bottom = rect ? rect.bottom : (domIdx * 100 + 50);
      return { el, isAboveViewport: bottom < viewportTop };
    });
    const fromViewportDown = withPos.filter((x) => !x.isAboveViewport).map((x) => x.el);
    const aboveViewport = withPos.filter((x) => x.isAboveViewport).map((x) => x.el);
    return fromViewportDown.concat(aboveViewport);
  }

  function applyParagraphCleanReadingState(el, info) {
    if (!el || !info) return;
    el.classList.add("readable-page-changed");
    if (highlightEnabled) {
      el.innerHTML = info.highlightedHtml;
      el.classList.remove("readable-highlight-off");
      el.setAttribute("title", "Simplified by Readable (Click to toggle original)");
      el.onclick = (e) => {
        if (e.target && e.target.closest && e.target.closest("a")) return;
        toggleSingleParagraph(el);
      };
    } else {
      el.innerHTML = info.cleanHtml;
      el.classList.add("readable-highlight-off");
      el.removeAttribute("title");
      el.onclick = null;
    }
  }

  /**
   * 5. CHUNKED PROGRESSIVE SIMPLIFY PAGE ACTION
   * Scans eligible prose, orders hero-first in fast/ultra_easy mode (2 -> 5 pipelined),
   * progressively updates DOM with clean normal reading defaults, and reports status incrementally.
   */
  async function simplifyPage(options = {}) {
    if (isBatchingInProgress) {
      showToast("Simplification is already in progress.", "error");
      return { success: false, error: "Simplification is already in progress." };
    }

    const rawMode = typeof options.mode === "string" ? options.mode.trim().toLowerCase() : (options.mode || "llm");
    const normalizedMode = rawMode === "ai" ? "llm" : rawMode;
    const mode = VALID_MODES.has(normalizedMode) ? normalizedMode : "llm";
    const rawSensitivity = typeof options.sensitivity === "string" ? options.sensitivity.trim().toLowerCase() : "";
    const sensitivity = VALID_SENSITIVITIES.has(rawSensitivity) ? rawSensitivity : "noticeable";
    const rawLevel = typeof options.level === "string" ? options.level.trim().toLowerCase() : "";
    const level = VALID_LEVELS.has(rawLevel) ? rawLevel : "balanced";
    const rawSpeed = typeof options.speed === "string" ? options.speed.trim().toLowerCase() : "";
    const speed = VALID_SPEEDS.has(rawSpeed) ? rawSpeed : "fast";
    const hasModernOptions = Boolean(
      options.packed !== undefined || options.level !== undefined || options.speed !== undefined
    );
    const packed = typeof options.packed === "boolean"
      ? options.packed
      : (hasModernOptions && mode !== "rules");
    const usePipelinedFast = Boolean(
      options.packed === true || level === "ultra_easy" || (hasModernOptions && speed === "fast")
    );
    const unmaskLinksAndCitations = level === "ultra_easy";
    const apiUrl = options.apiUrl || DEFAULT_API_URL;
    highlightEnabled = typeof options.highlight === "boolean" ? options.highlight : highlightEnabled;
    lastErrorMessage = "";

    // If page is already simplified, restore original DOM first before re-scanning
    if (isPageSimplified) {
      restorePage();
    }

    await loadStoredAppearance(true);

    const container = findArticleContainer();
    let elements = scanParagraphElements(container);

    if (elements.length === 0) {
      lastErrorMessage = "No eligible prose paragraphs found.";
      showToast("No eligible prose paragraphs found to simplify.", "error");
      return { success: false, error: lastErrorMessage };
    }

    if (usePipelinedFast) {
      elements = orderElementsHeroFirst(elements);
    }

    // Cap maximum paragraphs per full-page run (prioritizing visible/hero content)
    if (elements.length > MAX_PARAGRAPHS) {
      elements = elements.slice(0, MAX_PARAGRAPHS);
    }

    const totalParagraphs = elements.length;
    isBatchingInProgress = true;
    batchProgress = { current: 0, total: totalParagraphs, changed: 0 };
    activeStats = {
      processed: 0,
      changed: 0,
      unchanged: 0,
      skipped: 0,
      kept: 0,
      fallback: 0,
      mode: mode,
      orig_words_total: 0,
      simp_words_total: 0,
      word_reduction_pct: 0,
      avg_grade_before: null,
      avg_grade_after: null,
    };

    let origWordsTotal = 0;
    let simpWordsTotal = 0;
    let gradeBeforeSum = 0;
    let gradeAfterSum = 0;
    let gradeCount = 0;

    const elementsData = elements.map((el) => {
      const { maskedText, tokenMap } = maskElementContent(el, { unmaskLinksAndCitations });
      return {
        element: el,
        tokenMap: tokenMap,
        originalHtml: el.innerHTML,
        maskedText: maskedText,
      };
    });

    showToast(`Simplifying ${totalParagraphs} paragraphs...`, "success");
    reportBatchProgress(0, totalParagraphs, false);

    let hadFetchError = false;
    let hadHttpError = false;
    let sawUnexpectedRulesFallback = false;
    let lastFallbackReason = "";

    async function processChunk(chunk, chunkStartIdx) {
      if (!isBatchingInProgress) return;
      const payloadTexts = chunk.map((item) => item.maskedText);
      const reqBody = usePipelinedFast || hasModernOptions
        ? {
            texts: payloadTexts,
            mode: mode,
            sensitivity: sensitivity,
            level: level,
            speed: speed,
            packed: packed,
          }
        : {
            texts: payloadTexts,
            mode: mode,
            sensitivity: sensitivity,
          };

      try {
        const response = await fetch(`${apiUrl}/simplify/batch`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(reqBody),
        });

        if (!isBatchingInProgress || (mode === "llm" && (hadHttpError || hadFetchError))) return;

        if (!response.ok) {
          const detail = await parseApiErrorDetail(response, "Batch request");
          const httpErr = new Error(detail);
          httpErr.isHttpError = true;
          httpErr.status = response.status;
          throw httpErr;
        }

        const batchResult = await response.json();
        if (!isBatchingInProgress || (mode === "llm" && (hadHttpError || hadFetchError))) return;

        const resultsList = batchResult.results || [];
        let skippedInChunk = 0;

        resultsList.forEach((item, relIdx) => {
          const data = chunk[relIdx];
          if (!data) return;

          if (item.status === "skipped") {
            skippedInChunk++;
            return;
          }

          activeStats.processed++;
          const oRead = item.original_readability || {};
          const sRead = item.simplified_readability || {};
          if (typeof oRead.word_count === "number" && typeof sRead.word_count === "number") {
            origWordsTotal += oRead.word_count;
            simpWordsTotal += sRead.word_count;
          }
          if (
            typeof oRead.flesch_kincaid_grade === "number" &&
            typeof sRead.flesch_kincaid_grade === "number"
          ) {
            gradeBeforeSum += oRead.flesch_kincaid_grade;
            gradeAfterSum += sRead.flesch_kincaid_grade;
            gradeCount++;
          }

          if (item.changed && item.simplified_text) {
            activeStats.changed++;
            const cleanDiffHtml = buildInlineDiffHtml(data.maskedText, item.simplified_text, false);
            const fullDiffHtml = buildInlineDiffHtml(data.maskedText, item.simplified_text, true);
            const cleanHtml = restoreTokensToHtml(cleanDiffHtml, data.tokenMap);
            const highlightedHtml = restoreTokensToHtml(fullDiffHtml, data.tokenMap);

            const info = {
              originalHtml: data.originalHtml,
              simplifiedHtml: highlightEnabled ? highlightedHtml : cleanHtml,
              cleanHtml: cleanHtml,
              highlightedHtml: highlightedHtml,
            };
            modifiedElementsMap.set(data.element, info);

            applyParagraphCleanReadingState(data.element, info);
            data.element.classList.add("readable-just-simplified");
            setTimeout(() => {
              data.element.classList.remove("readable-just-simplified");
            }, 450);

            data.element.setAttribute("data-readable-simplified", "true");
            data.element.setAttribute("data-readable-view", "simplified");
          } else {
            activeStats.unchanged++;
          }

          if (item.fallback_used) {
            activeStats.fallback++;
            if (!lastFallbackReason && item.fallback_reason) {
              lastFallbackReason = item.fallback_reason;
            }
          }
          if (mode === "llm" && item.selected_engine === "rules") {
            sawUnexpectedRulesFallback = true;
            if (!lastFallbackReason && item.fallback_reason) {
              lastFallbackReason = item.fallback_reason;
            }
          }
        });

        activeStats.orig_words_total = origWordsTotal;
        activeStats.simp_words_total = simpWordsTotal;
        activeStats.word_reduction_pct = origWordsTotal > 0
          ? Math.round(((origWordsTotal - simpWordsTotal) / origWordsTotal) * 100)
          : 0;
        activeStats.avg_grade_before = gradeCount > 0 ? Math.round((gradeBeforeSum / gradeCount) * 10) / 10 : null;
        activeStats.avg_grade_after = gradeCount > 0 ? Math.round((gradeAfterSum / gradeCount) * 10) / 10 : null;

        const chunkSkipped = typeof batchResult.skipped === "number" ? batchResult.skipped : skippedInChunk;
        if (chunkSkipped) activeStats.skipped += chunkSkipped;
        if (batchResult.kept) activeStats.kept += batchResult.kept;
      } catch (chunkErr) {
        hadFetchError = true;
        if (chunkErr && chunkErr.isHttpError) {
          hadHttpError = true;
        }
        lastErrorMessage = (chunkErr && chunkErr.message) ? chunkErr.message : "Backend request failed.";
        console.warn(`[Readable] Chunk starting at index ${chunkStartIdx} failed:`, chunkErr);
        activeStats.processed += chunk.length;
        activeStats.skipped += chunk.length;

        if (mode === "llm") {
          batchProgress = {
            current: activeStats.processed,
            total: totalParagraphs,
            changed: activeStats.changed,
          };
          reportBatchProgress(activeStats.processed, totalParagraphs, false, { error: lastErrorMessage });
          return;
        }
      }

      if (!isBatchingInProgress) return;

      batchProgress = {
        current: activeStats.processed,
        total: totalParagraphs,
        changed: activeStats.changed,
      };
      reportBatchProgress(activeStats.processed, totalParagraphs, false);
    }

    try {
      if (usePipelinedFast) {
        // Hero-first progressive ramp-up:
        // Chunk 1 = HERO_CHUNK_SIZE (2 paragraphs) for immediate < 0.8s render
        // Chunks 2..N = CHUNK_SIZE (5 paragraphs) with PIPELINE_DEPTH (2) concurrent in-flight requests
        const chunks = [];
        const heroEnd = Math.min(HERO_CHUNK_SIZE, elementsData.length);
        chunks.push({ startIdx: 0, items: elementsData.slice(0, heroEnd) });
        for (let i = heroEnd; i < elementsData.length; i += CHUNK_SIZE) {
          chunks.push({ startIdx: i, items: elementsData.slice(i, i + CHUNK_SIZE) });
        }

        await processChunk(chunks[0].items, chunks[0].startIdx);

        if (isBatchingInProgress && !(mode === "llm" && (hadHttpError || hadFetchError)) && chunks.length > 1) {
          let nextChunkPtr = 1;
          const workerCount = Math.min(PIPELINE_DEPTH, chunks.length - 1);
          const workers = [];
          for (let w = 0; w < workerCount; w++) {
            workers.push((async () => {
              while (isBatchingInProgress && !(mode === "llm" && (hadHttpError || hadFetchError))) {
                const idx = nextChunkPtr;
                nextChunkPtr++;
                if (idx >= chunks.length) break;
                await processChunk(chunks[idx].items, chunks[idx].startIdx);
              }
            })());
          }
          await Promise.all(workers);
        }
      } else {
        // Legacy sequential chunks of CHUNK_SIZE (5 paragraphs at a time)
        for (let i = 0; i < elementsData.length; i += CHUNK_SIZE) {
          if (!isBatchingInProgress) break;

          const chunk = elementsData.slice(i, i + CHUNK_SIZE);
          await processChunk(chunk, i);

          if (!isBatchingInProgress || (mode === "llm" && (hadHttpError || hadFetchError))) break;

          // Inter-chunk pacing (avoid Groq burst rate limits in LLM mode; skip after final chunk)
          if (i + CHUNK_SIZE < elementsData.length) {
            const pacingMs = mode === "llm" ? 200 : 40;
            await new Promise((r) => setTimeout(r, pacingMs));
          }
        }
      }

      const completedRun = isBatchingInProgress;
      isBatchingInProgress = false;

      if (!completedRun) {
        return { success: false, error: "Simplification was cancelled." };
      }

      isPageSimplified = activeStats.changed > 0;

      if (hadHttpError || hadFetchError) {
        const errMsg = hadHttpError
          ? (lastErrorMessage || "AI simplification request failed.")
          : (lastErrorMessage && !/failed to fetch/i.test(lastErrorMessage)
              ? lastErrorMessage
              : "Backend connection failed. Make sure API server is running on port 8000.");
        lastErrorMessage = errMsg;
        reportBatchProgress(activeStats.processed, totalParagraphs, true, { error: errMsg });
        showToast(errMsg, "error");
        return { success: false, error: errMsg, stats: activeStats };
      } else if (mode === "llm" && (sawUnexpectedRulesFallback || activeStats.fallback > 0)) {
        const reasonSuffix = lastFallbackReason ? ` (${lastFallbackReason})` : "";
        const warnMsg = sawUnexpectedRulesFallback
          ? `AI mode unexpectedly fell back to rules${reasonSuffix}.`
          : `AI mode could not simplify ${activeStats.fallback} paragraph${activeStats.fallback === 1 ? "" : "s"}${reasonSuffix}.`;
        if (sawUnexpectedRulesFallback || activeStats.changed === 0) {
          lastErrorMessage = warnMsg;
          reportBatchProgress(activeStats.processed, totalParagraphs, true, { error: warnMsg });
          showToast(warnMsg, "error");
          return { success: false, error: warnMsg, warning: warnMsg, stats: activeStats };
        } else {
          reportBatchProgress(activeStats.processed, totalParagraphs, true, { warning: warnMsg });
          showToast(warnMsg, "error");
          return { success: true, warning: warnMsg, stats: activeStats };
        }
      } else if (activeStats.changed > 0) {
        reportBatchProgress(activeStats.processed, totalParagraphs, true);
        showToast(`Simplified ${activeStats.changed} of ${totalParagraphs} paragraphs!`, "success");
        return { success: true, stats: activeStats };
      } else {
        reportBatchProgress(activeStats.processed, totalParagraphs, true);
        showToast(`Analyzed ${totalParagraphs} paragraphs: already simple or unchanged.`, "success");
        return { success: true, stats: activeStats };
      }
    } catch (err) {
      isBatchingInProgress = false;
      lastErrorMessage = err.message || "Simplification failed.";
      console.error("[Readable] Simplification failed:", err);
      reportBatchProgress(activeStats.processed, totalParagraphs, true, { error: lastErrorMessage });
      showToast(`Simplification failed: ${lastErrorMessage}`, "error");
      return { success: false, error: lastErrorMessage, stats: activeStats };
    }
  }

  /**
   * 6. RESTORE PAGE ACTION
   * Reverts all modified elements to their exact original HTML.
   */
  function restorePage() {
    isBatchingInProgress = false;

    // Restore modified paragraph elements
    modifiedElementsMap.forEach((info, el) => {
      if (document.contains(el)) {
        el.innerHTML = info.originalHtml;
        el.classList.remove("readable-page-changed", "readable-highlight-off", "readable-just-simplified", "readable-tts-active");
        el.removeAttribute("data-readable-simplified");
        el.removeAttribute("data-readable-view");
        el.removeAttribute("title");
        el.onclick = null;
      }
    });

    modifiedElementsMap.clear();
    clearTtsParagraphHighlight();

    // Restore inline selection simplified spans
    document.querySelectorAll("span[data-readable-original]").forEach((span) => {
      const origText = span.getAttribute("data-readable-original");
      const textNode = document.createTextNode(origText);
      if (span.parentNode) {
        span.parentNode.replaceChild(textNode, span);
      }
    });

    isPageSimplified = false;
    lastErrorMessage = "";
    const appearanceStyleEl = document.getElementById("readable-appearance-style");
    if (appearanceStyleEl) {
      appearanceStyleEl.textContent = "";
    }
    batchProgress = { current: 0, total: 0, changed: 0 };
    activeStats = {
      processed: 0,
      changed: 0,
      unchanged: 0,
      skipped: 0,
      kept: 0,
      fallback: 0,
      mode: activeStats.mode,
      orig_words_total: 0,
      simp_words_total: 0,
      word_reduction_pct: 0,
      avg_grade_before: null,
      avg_grade_after: null,
    };

    reportBatchProgress(0, 0, true);
    showToast("Page restored to original text.", "success");
    return { success: true, stats: activeStats };
  }

  /**
   * Toggle individual paragraph between original and simplified.
   */
  function toggleSingleParagraph(el) {
    const info = modifiedElementsMap.get(el);
    if (!info) return;

    if (el.getAttribute("data-readable-view") === "original") {
      el.setAttribute("data-readable-view", "simplified");
      applyParagraphCleanReadingState(el, info);
    } else {
      el.innerHTML = info.originalHtml;
      el.setAttribute("data-readable-view", "original");
      el.classList.remove("readable-page-changed", "readable-highlight-off", "readable-just-simplified");
    }
  }

  function attachInlineSpanToggleHandler(span, origText, simpText) {
    span.onclick = (e) => {
      e.stopPropagation();
      if (span.getAttribute("data-readable-view") === "simplified") {
        span.textContent = origText;
        span.setAttribute("data-readable-view", "original");
        span.classList.remove("readable-page-changed", "readable-highlight-off");
      } else {
        span.innerHTML = buildInlineDiffHtml(origText, simpText, highlightEnabled);
        span.setAttribute("data-readable-view", "simplified");
        span.classList.add("readable-page-changed");
        if (!highlightEnabled) {
          span.classList.add("readable-highlight-off");
        }
      }
    };
  }

  /**
   * 7. SET HIGHLIGHT VISIBILITY
   */
  function setHighlight(enabled) {
    highlightEnabled = Boolean(enabled);
    modifiedElementsMap.forEach((info, el) => {
      if (document.contains(el) && el.getAttribute("data-readable-view") === "simplified") {
        info.simplifiedHtml = highlightEnabled ? info.highlightedHtml : info.cleanHtml;
        applyParagraphCleanReadingState(el, info);
      }
    });
    document.querySelectorAll("span[data-readable-original].readable-page-changed").forEach((span) => {
      const origText = span.getAttribute("data-readable-original") || "";
      const simpText = span.getAttribute("data-readable-simplified") || "";
      if (origText && simpText && span.getAttribute("data-readable-view") === "simplified") {
        span.innerHTML = buildInlineDiffHtml(origText, simpText, highlightEnabled);
      }
      if (highlightEnabled) {
        span.classList.remove("readable-highlight-off");
        span.setAttribute("title", "Simplified inline by Readable (Click to toggle original)");
        if (origText && simpText) {
          attachInlineSpanToggleHandler(span, origText, simpText);
        }
      } else {
        span.classList.add("readable-highlight-off");
        span.removeAttribute("title");
        span.onclick = null;
      }
    });
  }

  /**
   * 8. TOAST NOTIFICATION
   */
  function showToast(message, type = "success") {
    const existing = document.getElementById("readable-toast-banner");
    if (existing) existing.remove();

    const toast = document.createElement("div");
    toast.id = "readable-toast-banner";
    toast.className = `readable-toast readable-toast-${type}`;

    const safeMessage = escapeHtml(String(message || ""));
    toast.innerHTML = `
      <span>${safeMessage}</span>
      <button class="readable-toast-btn" id="readable-toast-close">Close</button>
    `;

    document.body.appendChild(toast);
    const closeBtn = document.getElementById("readable-toast-close");
    if (closeBtn) {
      closeBtn.onclick = () => toast.remove();
    }

    setTimeout(() => {
      if (document.body.contains(toast)) {
        toast.remove();
      }
    }, 4000);
  }

  /**
   * 9. SELECTION SIMPLIFICATION (INLINE & CONTEXT MENU)
   */
  async function simplifySelectedText(text, targetRange = null) {
    const queryText = (text || savedSelectionText || "").trim();
    if (!queryText) return;

    showToast("Simplifying selected text...", "success");
    await loadStoredAppearance(true);

    const SELECTION_TIERS = {
      light: { level: "balanced", sensitivity: "noticeable" },
      standard: { level: "balanced", sensitivity: "subtle" },
      ultra_easy: { level: "ultra_easy", sensitivity: "noticeable" },
    };
    let preferredMode = "llm";
    let preferredSensitivity = "noticeable";
    let preferredLevel = "ultra_easy";
    let preferredSpeed = "fast";
    let apiUrl = DEFAULT_API_URL;
    if (chrome?.storage?.local) {
      try {
        const stored = await chrome.storage.local.get([
          "readable_mode",
          "readable_api_url",
          "readable_tier",
          "readable_sensitivity",
          "readable_level",
        ]);
        if (typeof stored?.readable_mode === "string") {
          const candidateMode = stored.readable_mode.trim().toLowerCase();
          const normalizedStoredMode = candidateMode === "ai" ? "llm" : candidateMode;
          if (VALID_MODES.has(normalizedStoredMode)) {
            preferredMode = normalizedStoredMode;
          }
        }
        const rawTier = typeof stored?.readable_tier === "string"
          ? stored.readable_tier.trim().toLowerCase()
          : "";
        if (Object.prototype.hasOwnProperty.call(SELECTION_TIERS, rawTier)) {
          preferredLevel = SELECTION_TIERS[rawTier].level;
          preferredSensitivity = SELECTION_TIERS[rawTier].sensitivity;
        } else {
          if (typeof stored?.readable_sensitivity === "string") {
            const candidateSensitivity = stored.readable_sensitivity.trim().toLowerCase();
            if (VALID_SENSITIVITIES.has(candidateSensitivity)) {
              preferredSensitivity = candidateSensitivity;
            }
          }
          if (typeof stored?.readable_level === "string") {
            const candidateLevel = stored.readable_level.trim().toLowerCase();
            if (VALID_LEVELS.has(candidateLevel)) {
              preferredLevel = candidateLevel;
            }
          }
        }
        if (stored?.readable_api_url) apiUrl = stored.readable_api_url;
      } catch (e) {}
    }

    try {
      const selPayload = {
        text: queryText,
        mode: preferredMode,
        sensitivity: preferredSensitivity,
        level: preferredLevel,
        speed: preferredSpeed,
      };
      const response = await fetch(`${apiUrl}/simplify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(selPayload),
      });

      if (!response.ok) {
        const detail = await parseApiErrorDetail(response, "Selection simplification");
        throw new Error(detail);
      }

      const data = await response.json();
      const simpText = data.simplified_text || queryText;

      if (preferredMode === "llm" && (data.selected_engine === "rules" || data.fallback_used)) {
        const reason = data.fallback_reason ? ` (${data.fallback_reason})` : "";
        if (data.selected_engine === "rules" || !data.changed) {
          showToast(`AI simplification could not be applied${reason}.`, "error");
          return;
        }
      }

      if (!data.changed || queryText.trim() === simpText.trim()) {
        showToast("Selected text is already simple or unchanged.", "success");
        return;
      }

      const usedFallbackInLlm = preferredMode === "llm" && Boolean(data.fallback_used);

      const sel = window.getSelection();
      let range = targetRange;
      if (!range && sel && sel.rangeCount > 0 && !sel.isCollapsed) {
        const selStr = sel.toString().trim();
        if (selStr === queryText) {
          range = sel.getRangeAt(0);
        }
      }
      if (!range && savedSelectionRange && savedSelectionText === queryText) {
        range = savedSelectionRange;
      }

      if (range) {
        range.deleteContents();
        const span = document.createElement("span");
        span.className = "readable-page-changed readable-just-simplified";
        const diffHtml = buildInlineDiffHtml(queryText, simpText, highlightEnabled);
        span.innerHTML = diffHtml;
        span.setAttribute("data-readable-original", queryText);
        span.setAttribute("data-readable-simplified", simpText);
        span.setAttribute("data-readable-view", "simplified");
        if (highlightEnabled) {
          span.setAttribute("title", "Simplified inline by Readable (Click to toggle original)");
          attachInlineSpanToggleHandler(span, queryText, simpText);
        } else {
          span.classList.add("readable-highlight-off");
          span.onclick = null;
        }
        setTimeout(() => {
          span.classList.remove("readable-just-simplified");
        }, 450);

        range.insertNode(span);
        showToast(
          usedFallbackInLlm
            ? "Selected text simplified with AI fallback warning."
            : "Selected text simplified inline!",
          usedFallbackInLlm ? "error" : "success"
        );
      } else {
        showToast(
          usedFallbackInLlm ? `Fallback warning: ${simpText}` : `Simplified: ${simpText}`,
          usedFallbackInLlm ? "error" : "success"
        );
      }
    } catch (err) {
      showToast(`Selection simplification failed: ${err.message}`, "error");
    }
  }

  /**
   * 10. FLOATING QUICK-ACTION BUBBLE FOR TEXT SELECTION
   */
  function removeFloatingBubble() {
    if (floatingBubbleElement && floatingBubbleElement.parentNode) {
      floatingBubbleElement.remove();
    }
    floatingBubbleElement = null;
  }

  function createFloatingBubble(range, text) {
    removeFloatingBubble();
    if (!text || text.length < 15) return;

    const rect = range.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) return;

    floatingBubbleElement = document.createElement("div");
    floatingBubbleElement.id = "readable-selection-bubble";
    floatingBubbleElement.className = "readable-selection-bubble";
    floatingBubbleElement.innerHTML = `<span>Simplify Selection</span>`;

    const top = rect.top + window.scrollY - 38;
    const maxLeft = Math.max(12, (window.innerWidth || 1024) - 180);
    const calculatedLeft = rect.left + window.scrollX + (rect.width / 2) - 75;
    const left = Math.min(maxLeft, Math.max(12, calculatedLeft));

    floatingBubbleElement.style.top = `${top < 10 ? rect.bottom + window.scrollY + 8 : top}px`;
    floatingBubbleElement.style.left = `${left}px`;

    floatingBubbleElement.addEventListener("mousedown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      removeFloatingBubble();
      simplifySelectedText(text, range);
    });

    document.body.appendChild(floatingBubbleElement);
  }

  // Track selection changes and manage floating bubble
  document.addEventListener("selectionchange", () => {
    const sel = window.getSelection();
    if (sel && sel.rangeCount > 0 && !sel.isCollapsed) {
      const text = sel.toString().trim();
      if (text.length >= 15) {
        savedSelectionRange = sel.getRangeAt(0).cloneRange();
        savedSelectionText = text;
      }
    }
  });

  document.addEventListener("mouseup", (e) => {
    if (e.target.closest("#readable-selection-bubble")) return;

    setTimeout(() => {
      const sel = window.getSelection();
      if (sel && sel.rangeCount > 0 && !sel.isCollapsed) {
        const text = sel.toString().trim();
        if (text.length >= 15) {
          savedSelectionRange = sel.getRangeAt(0).cloneRange();
          savedSelectionText = text;
          createFloatingBubble(savedSelectionRange, text);
          return;
        }
      }
      removeFloatingBubble();
    }, 15);
  });

  document.addEventListener("mousedown", (e) => {
    if (floatingBubbleElement && !floatingBubbleElement.contains(e.target)) {
      removeFloatingBubble();
    }
  });

  /**
   * 10B. TTS PARAGRAPH FEED & ACTIVE HIGHLIGHTING
   */
  function getOrderedSimplifiedElements() {
    const entries = [];
    modifiedElementsMap.forEach((info, el) => {
      if (document.contains(el)) {
        entries.push({ el, info });
      }
    });
    entries.sort((a, b) => {
      if (a.el === b.el) return 0;
      if (typeof a.el.compareDocumentPosition === "function" && typeof Node !== "undefined" && Node.DOCUMENT_POSITION_FOLLOWING) {
        const pos = a.el.compareDocumentPosition(b.el);
        if (pos & Node.DOCUMENT_POSITION_FOLLOWING) return -1;
        if (pos & Node.DOCUMENT_POSITION_PRECEDING) return 1;
      }
      return 0;
    });
    return entries;
  }

  function extractReadableElementText(el) {
    const raw = (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();
    if (raw) return raw;
    const attrText = el.getAttribute ? el.getAttribute("data-readable-simplified") : "";
    return attrText && attrText !== "true" ? attrText.replace(/\s+/g, " ").trim() : "";
  }

  function getSimplifiedTextsForTts() {
    const ordered = getOrderedSimplifiedElements();
    const texts = [];
    ordered.forEach(({ el }) => {
      const rawText = extractReadableElementText(el);
      if (rawText) {
        texts.push(rawText);
      }
    });
    return texts;
  }

  function clearTtsParagraphHighlight() {
    if (typeof document !== "undefined" && typeof document.querySelectorAll === "function") {
      document.querySelectorAll(".readable-tts-active").forEach((el) => {
        el.classList.remove("readable-tts-active");
      });
    }
    modifiedElementsMap.forEach((_info, el) => {
      if (el && el.classList) {
        el.classList.remove("readable-tts-active");
      }
    });
  }

  function highlightTtsParagraph(index) {
    clearTtsParagraphHighlight();
    if (typeof index !== "number" || index < 0) return;
    const ordered = getOrderedSimplifiedElements().filter(({ el }) => {
      return Boolean(extractReadableElementText(el));
    });
    const target = ordered[index];
    if (target && target.el && target.el.classList) {
      target.el.classList.add("readable-tts-active");
      if (typeof target.el.scrollIntoView === "function") {
        try {
          target.el.scrollIntoView({ behavior: "smooth", block: "nearest" });
        } catch (e) {}
      }
    }
  }

  /**
   * 11. RUNTIME MESSAGE LISTENER
   */
  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    switch (message.action) {
      case "GET_STATUS": {
        sendResponse({
          isSimplified: isPageSimplified,
          isBatching: isBatchingInProgress,
          progress: batchProgress,
          highlight: highlightEnabled,
          stats: activeStats,
          error: lastErrorMessage || null,
        });
        break;
      }

      case "GET_SELECTION": {
        const currentSelection = window.getSelection() ? window.getSelection().toString().trim() : "";
        sendResponse({
          selectedText: currentSelection || savedSelectionText || "",
        });
        break;
      }

      case "SIMPLIFY_PAGE": {
        simplifyPage(message).then((result) => sendResponse(result));
        return true; // Keep channel open for async response
      }

      case "RESTORE_PAGE": {
        const restoreResult = restorePage();
        sendResponse(restoreResult);
        break;
      }

      case "SET_HIGHLIGHT": {
        setHighlight(message.enabled);
        sendResponse({ success: true, highlight: message.enabled });
        break;
      }

      case "APPLY_APPEARANCE": {
        applyAppearanceStyles(message.appearance);
        sendResponse({ success: true, appearance: activeAppearance });
        break;
      }

      case "SIMPLIFY_SELECTION": {
        simplifySelectedText(message.selectedText);
        sendResponse({ success: true });
        break;
      }

      case "GET_SIMPLIFIED_TEXTS": {
        const texts = getSimplifiedTextsForTts();
        sendResponse({
          texts,
          count: texts.length,
          isSimplified: isPageSimplified,
        });
        break;
      }

      case "HIGHLIGHT_TTS_PARAGRAPH": {
        highlightTtsParagraph(message.index);
        sendResponse({ success: true });
        break;
      }

      default: {
        sendResponse({ status: "ignored" });
        break;
      }
    }
  });
})();
