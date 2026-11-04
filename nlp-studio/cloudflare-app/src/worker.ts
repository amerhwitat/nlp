/* NLP / Ancient Script Studio — Cloudflare Worker entry.
 *
 * API surface (ported from the nlp-studio FastAPI backend):
 *   GET  /api/health                      service + capability status
 *   POST /api/translate                    text -> transliteration + corpus translation
 *   GET  /api/languages                    supported scripts / languages / targets
 *   GET  /api/script-summary/{language}    script metadata
 * Everything else is served from the static assets (Vite build).
 */

import {
  APP_NAME,
  APP_VERSION,
  SUPPORTED_TARGET_LANGUAGES,
  buildScriptSummary,
  resolveLanguageId,
  scanText,
  supportedLanguages,
  translateText,
} from "./nlp/engine";

interface Env {
  ASSETS: Fetcher;
  REBYTE_PUBLIC_INTEGRATIONS: string;
  REBYTE_AGENT_API_URL: string;
  REBYTE_AGENT_TOKEN: string;
}

const jsonHeaders = { "Content-Type": "application/json; charset=utf-8" };

function errorResponse(status: number, detail: string): Response {
  return new Response(JSON.stringify({ detail }), { status, headers: jsonHeaders });
}

async function handleTranslate(request: Request): Promise<Response> {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return errorResponse(400, "request body must be JSON");
  }
  const record = (body ?? {}) as Record<string, unknown>;
  const text = String(record.text ?? "").trim();
  if (!text) return errorResponse(400, "text is required");
  const script = String(record.script ?? "Dadanitic");
  const sourceLanguage = String(record.source_language ?? "ancient-north-arabian");
  const targetLanguage = String(record.target_language ?? "en");

  const languageId = resolveLanguageId(sourceLanguage);
  if (!languageId) {
    return errorResponse(400, `unsupported source language '${sourceLanguage}'`);
  }

  const summary = buildScriptSummary(languageId);
  const result = translateText(text, script, languageId, targetLanguage);
  const scan = scanText(text);

  const payload = {
    title: APP_NAME,
    result_id: crypto.randomUUID().replace(/-/g, ""),
    created_at: new Date().toISOString(),
    script,
    source_language: languageId,
    target_language: result.target_language,
    scan,
    translation: result,
    script_information: summary,
    workflow: "text -> scan -> transliterate -> translate",
  };
  return new Response(JSON.stringify(payload), {
    status: 200,
    headers: jsonHeaders,
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const { pathname } = url;

    if (request.method === "GET" && pathname === "/api/health") {
      return new Response(
        JSON.stringify({
          status: "ok",
          app: APP_NAME,
          version: APP_VERSION,
          capabilities: [
            "transliteration (Old North Arabian)",
            "script detection",
            "corpus translation",
            "script summaries",
          ],
          ocr: { available: true, engine: "client-side (Tesseract.js, lazy-loaded from CDN)" },
          translation_provider_enabled: false,
          target_languages: SUPPORTED_TARGET_LANGUAGES,
        }),
        { headers: jsonHeaders },
      );
    }

    if (request.method === "GET" && pathname === "/api/languages") {
      return new Response(JSON.stringify(supportedLanguages()), { headers: jsonHeaders });
    }

    if (request.method === "POST" && pathname === "/api/translate") {
      return handleTranslate(request);
    }

    const summaryMatch = pathname.match(/^\/api\/script-summary\/([^/]+)$/);
    if (request.method === "GET" && summaryMatch) {
      const languageId = resolveLanguageId(decodeURIComponent(summaryMatch[1]));
      if (!languageId) {
        return errorResponse(400, `unsupported language '${summaryMatch[1]}'`);
      }
      return new Response(JSON.stringify(buildScriptSummary(languageId)), { headers: jsonHeaders });
    }

    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<Env>;
