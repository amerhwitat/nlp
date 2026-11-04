/* Browser utilities: clipboard, text-to-speech, client-side downloads, and
 * exports of a result payload as JSON / Markdown / TXT. */

import type { TranslatePayload } from "./types";

export function copyText(text: string, notify: (msg: string) => void): void {
  if (!text) {
    notify("Nothing to copy.");
    return;
  }
  const fallback = () => {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      notify("Copied to clipboard.");
    } catch {
      notify("Copy failed.");
    }
    ta.remove();
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => notify("Copied to clipboard.")).catch(fallback);
  } else {
    fallback();
  }
}

export function speak(text: string, lang: string, notify: (msg: string) => void): void {
  if (!text) {
    notify("Nothing to speak.");
    return;
  }
  if (!("speechSynthesis" in window)) {
    notify("Text-to-speech not available.");
    return;
  }
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = lang || "en";
  window.speechSynthesis.speak(utterance);
}

export function downloadBlob(content: string, mime: string, filename: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function flatten(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function titleize(key: string): string {
  return key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function payloadToJson(payload: TranslatePayload): string {
  return JSON.stringify(payload, null, 2);
}

export function payloadToTxt(payload: TranslatePayload): string {
  const title = payload.title || "NLP / Ancient Script Studio";
  const lines = [`${title} — report`, ""];
  for (const [k, v] of Object.entries(payload)) lines.push(`${k}: ${flatten(v)}`);
  return lines.join("\n") + "\n";
}

export function payloadToMd(payload: TranslatePayload): string {
  const title = payload.title || "NLP / Ancient Script Studio";
  const lines = [`# ${title} — report`, ""];
  for (const [k, v] of Object.entries(payload)) {
    lines.push(`- **${titleize(k)}**: ${flatten(v)}`);
  }
  return lines.join("\n") + "\n";
}

/* ---------- translation history (localStorage) ---------- */

import type { HistoryRecord } from "./types";

const HISTORY_KEY = "nlp-studio-history-v1";
const HISTORY_LIMIT = 50;

export function loadHistory(): HistoryRecord[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? (parsed as HistoryRecord[]) : [];
  } catch {
    return [];
  }
}

export function appendHistory(record: HistoryRecord): HistoryRecord[] {
  const all = [...loadHistory(), record].slice(-HISTORY_LIMIT);
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(all));
  } catch {
    /* history is non-critical */
  }
  return all;
}

export function clearHistory(): HistoryRecord[] {
  try {
    localStorage.removeItem(HISTORY_KEY);
  } catch {
    /* ignore */
  }
  return [];
}
