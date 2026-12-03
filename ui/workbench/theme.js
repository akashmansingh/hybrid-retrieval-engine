"use strict";
/* Applies the saved theme before first paint, then wires the switch. The only thing stored is the word
   "light" or "dark" under one key; with nothing stored the page follows the system setting. */
(() => {
  const KEY = "hre-theme";
  const root = document.documentElement;
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const read = () => { try { const v = localStorage.getItem(KEY); return v === "light" || v === "dark" ? v : null; } catch { return null; } };
  const write = (v) => { try { localStorage.setItem(KEY, v); } catch { /* storage blocked: the choice lasts until reload */ } };
  const current = () => root.dataset.theme ?? (dark.matches ? "dark" : "light");

  const saved = read();
  if (saved) root.dataset.theme = saved;

  function label() {
    const button = document.getElementById("theme");
    if (!button) return;
    const text = current() === "dark" ? "Switch to light theme" : "Switch to dark theme";
    button.setAttribute("aria-label", text);
    button.title = text;
  }

  document.addEventListener("DOMContentLoaded", () => {
    label();
    document.getElementById("theme")?.addEventListener("click", () => {
      const next = current() === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      write(next);
      label();
    });
    dark.addEventListener("change", label);
  });
})();
