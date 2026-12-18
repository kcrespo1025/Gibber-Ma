// Background service worker — receives toggle from popup, broadcasts to all tabs.

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.action !== "toggle") return;

  chrome.storage.local.get("enabled", async ({ enabled }) => {
    const next = !enabled;
    await chrome.storage.local.set({ enabled: next });

    const tabs = await chrome.tabs.query({});
    for (const tab of tabs) {
      if (!tab.id || !tab.url) continue;
      if (
        tab.url.startsWith("chrome://") ||
        tab.url.startsWith("chrome-extension://") ||
        tab.url.startsWith("about:") ||
        tab.url.startsWith("edge://")
      ) continue;

      try {
        // Inject scripts first — executeScript resolves once the scripts have run.
        await chrome.scripting.executeScript({
          target: { tabId: tab.id, allFrames: true },
          files: ["codec.js", "content.js"],
        });
        // Scripts are now live — safe to message.
        await chrome.tabs.sendMessage(tab.id, { action: next ? "translate" : "restore" });
      } catch (_) {
        // Restricted page or tab still loading — skip silently.
      }
    }

    sendResponse({ enabled: next });
  });

  return true; // keep channel open for async sendResponse
});
