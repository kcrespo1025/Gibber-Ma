const btn = document.getElementById("toggle");
const hint = document.getElementById("hint");
const titleAlien = document.getElementById("title-alien");

// Show a sample in the alien font in the title
titleAlien.textContent = textToPua("gibber");

// Read current state on open
chrome.storage.local.get("enabled", ({ enabled }) => {
  setUI(!!enabled);
});

btn.addEventListener("click", () => {
  btn.disabled = true;
  hint.textContent = "Applying to all tabs…";

  // Tell background worker to toggle — it handles all tabs.
  chrome.runtime.sendMessage({ action: "toggle" }, (response) => {
    btn.disabled = false;
    if (response) setUI(response.enabled);
  });
});

function setUI(enabled) {
  if (enabled) {
    btn.textContent = "Disable Translation";
    btn.className = "btn on";
    hint.textContent = "All tabs are showing the Alien Alphabet.";
  } else {
    btn.textContent = "Enable Translation";
    btn.className = "btn off";
    hint.textContent = "Click to translate every open tab into the Alien Alphabet.";
  }
}
