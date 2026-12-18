// Content script — auto-injected into every page.
// Guard prevents double-execution on re-inject.
if (!window.__gibbermaContentLoaded) {
  window.__gibbermaContentLoaded = true;

  const FONT_URL     = chrome.runtime.getURL("AlienAlphabet.woff2");
  const FONT_URL_TTF = chrome.runtime.getURL("AlienAlphabet.ttf");
  const STYLE_ID     = "gibberma-style";
  const ATTR         = "data-gibberma-original";

  function injectFont() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
      @font-face {
        font-family: "AlienAlphabet";
        src: url("${FONT_URL}") format("woff2"),
             url("${FONT_URL_TTF}") format("truetype");
        font-display: swap;
      }
      [${ATTR}] {
        font-family: "AlienAlphabet", monospace !important;
        letter-spacing: 0.04em;
      }
    `;
    (document.head || document.documentElement).appendChild(style);
  }

  function removeFont() {
    const el = document.getElementById(STYLE_ID);
    if (el) el.remove();
  }

  const SKIP_TAGS = new Set([
    "SCRIPT","STYLE","NOSCRIPT","IFRAME","OBJECT","EMBED",
    "CODE","PRE","KBD","SAMP","VAR","INPUT","TEXTAREA","SELECT"
  ]);

  function getTextNodes(root) {
    if (!root || !root.nodeType) return [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        const p = node.parentElement;
        if (!p) return NodeFilter.FILTER_REJECT;
        if (SKIP_TAGS.has(p.tagName)) return NodeFilter.FILTER_REJECT;
        if (p.isContentEditable) return NodeFilter.FILTER_REJECT;
        if (p.hasAttribute(ATTR)) return NodeFilter.FILTER_REJECT;
        if (!node.nodeValue.trim()) return NodeFilter.FILTER_SKIP;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    const nodes = [];
    let n;
    while ((n = walker.nextNode())) nodes.push(n);
    return nodes;
  }

  function translateNode(node) {
    // Guard: node must still be in the DOM with a live parent
    if (!node.parentNode) return;
    const original = node.nodeValue;
    const translated = window.textToPua(original);
    if (translated === original) return;
    const span = document.createElement("span");
    span.setAttribute(ATTR, original);
    span.textContent = translated;
    // Check parent is still live right before replacing
    if (node.parentNode) {
      node.parentNode.replaceChild(span, node);
    }
  }

  function translateAll() {
    injectFont();
    getTextNodes(document.body).forEach(translateNode);
  }

  function restoreAll() {
    stopObserver();
    document.querySelectorAll(`[${ATTR}]`).forEach(span => {
      if (span.parentNode) {
        span.parentNode.replaceChild(document.createTextNode(span.getAttribute(ATTR)), span);
      }
    });
    removeFont();
  }

  let observer = null;

  function startObserver() {
    if (observer) return;
    observer = new MutationObserver((mutations) => {
      for (const m of mutations) {
        for (const node of m.addedNodes) {
          // Skip nodes that are already gone from the DOM
          if (!node.isConnected) continue;
          if (node.nodeType === Node.TEXT_NODE) {
            translateNode(node);
          } else if (node.nodeType === Node.ELEMENT_NODE) {
            getTextNodes(node).forEach(translateNode);
          }
        }
      }
    });
    observer.observe(document.documentElement, { childList: true, subtree: true });
  }

  function stopObserver() {
    if (observer) { observer.disconnect(); observer = null; }
  }

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg.action === "translate") { translateAll(); startObserver(); }
    if (msg.action === "restore")   { restoreAll(); }
  });

  // Apply on load if already enabled
  chrome.storage.local.get("enabled", ({ enabled }) => {
    if (enabled) { translateAll(); startObserver(); }
  });
}
