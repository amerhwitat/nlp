/* Worker API client (the frontend always talks to the Worker). */

import type {
  HealthResponse,
  LanguageProfileInfo,
  LanguagesResponse,
  ScriptSummary,
  TranslatePayload,
} from "./types";

export const DEFAULT_ONA_SCRIPTS = [
  "Dadanitic",
  "Safaitic",
  "Hismaic",
  "Taymanitic",
  "Minaic",
  "Thamudic B",
];

export const DEFAULT_SOURCE_LANGUAGES: LanguageProfileInfo[] = [
  { id: "ancient-north-arabian", name: "Ancient North Arabian", original_script: [], writing_direction: null },
];

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body && body.detail) detail = body.detail;
    } catch {
      /* keep statusText */
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return jsonFetch<HealthResponse>("/api/health");
}

export function fetchLanguages(): Promise<LanguagesResponse> {
  return jsonFetch<LanguagesResponse>("/api/languages");
}

export function fetchScriptSummary(language: string): Promise<ScriptSummary> {
  return jsonFetch<ScriptSummary>(`/api/script-summary/${encodeURIComponent(language)}`);
}

export interface TranslateRequest {
  text: string;
  script: string;
  source_language: string;
  target_language: string;
}

export function postTranslate(req: TranslateRequest): Promise<TranslatePayload> {
  return jsonFetch<TranslatePayload>("/api/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}
