/* NLP / Ancient Script Studio — lookup engine.
 *
 * Ported from the repository's static-mode implementation (nlp-studio/web/app.js):
 * transliteration, script detection, corpus translation, and script summaries,
 * backed by the generated JSON tables exported from the Python registry.
 */

import onaRaw from "../data/ona_chars.json";
import registryRaw from "../data/alphabet_registry.json";
import profilesRaw from "../data/source_language_profiles.json";
import corpusRaw from "../data/translation_corpus.json";
import type {
  CorpusEntry,
  LanguageProfile,
  OnaCharacter,
  OnaData,
  RegistryProfile,
  ScanResult,
  ScannedCharacter,
  ScriptSummary,
  TranslationResult,
} from "../types";

export const ona = onaRaw as unknown as OnaData;
export const registry = registryRaw as unknown as Record<string, RegistryProfile>;
export const languageProfiles = profilesRaw as unknown as Record<string, LanguageProfile>;
export const corpus = corpusRaw as unknown as CorpusEntry[];

export const APP_NAME = "NLP / Ancient Script Studio";
export const APP_VERSION = "1.0.0";
export const SUPPORTED_TARGET_LANGUAGES = ["en", "ar"];

/* ---------- transliteration ---------- */

export function transliterate(text: string): string {
  return Array.from(text)
    .map((ch) => (ch in ona.by_character ? ona.by_character[ch] : ch))
    .join("");
}

/* ---------- script detection ---------- */

let cachedRanges: Record<string, { start: number; end: number }[]> | null = null;
let cachedOnaInfo: Record<string, OnaCharacter> | null = null;

function profileRanges(): Record<string, { start: number; end: number }[]> {
  if (!cachedRanges) {
    cachedRanges = {};
    for (const [id, profile] of Object.entries(languageProfiles)) {
      cachedRanges[id] = (profile.ranges || []).map((r) => {
        const parts = r.replace(/^U\+/, "").split("-U+");
        return { start: parseInt(parts[0], 16), end: parseInt(parts[1], 16) };
      });
    }
  }
  return cachedRanges;
}

function onaInfo(): Record<string, OnaCharacter> {
  if (!cachedOnaInfo) {
    cachedOnaInfo = {};
    for (const c of ona.characters) cachedOnaInfo[c.character] = c;
  }
  return cachedOnaInfo;
}

export function scanText(text: string): ScanResult {
  const ids = Object.keys(languageProfiles);
  const ranges = profileRanges();
  const info = onaInfo();
  const counts: Record<string, number> = {};
  ids.forEach((id) => {
    counts[id] = 0;
  });
  const characters: ScannedCharacter[] = [];
  Array.from(text).forEach((ch, index) => {
    const cp = ch.codePointAt(0) ?? 0;
    const matches = ids.filter((id) => ranges[id].some((r) => r.start <= cp && cp <= r.end));
    if (matches.length) {
      matches.forEach((id) => {
        counts[id] += 1;
      });
      const c = info[ch];
      characters.push({
        index,
        character: ch,
        codepoint: "U+" + cp.toString(16).toUpperCase().padStart(4, "0"),
        name: c ? c.name : "",
        transliteration: c ? c.transliteration : transliterate(ch),
        matches,
      });
    }
  });
  const detected = ids.filter((id) => counts[id] > 0);
  return {
    text,
    encoding: "UTF-8",
    detected_languages: detected,
    counts,
    characters,
    matched_character_count: characters.length,
  };
}

/* ---------- corpus translation ---------- */

function latinize(value: string): string {
  return value.replace(/[–—]/g, "-").toLowerCase().replace(/\s+/g, " ").trim();
}

export function translateText(
  text: string,
  script: string,
  sourceLanguage: string,
  targetLanguage: string,
): TranslationResult {
  const transliteration = transliterate(text);
  const key = latinize(transliteration);
  let entry = corpus.find(
    (e) => latinize(e.transliteration) === key && e.script.toLowerCase() === script.toLowerCase(),
  );
  if (!entry) {
    const candidates = corpus.filter((e) => latinize(e.transliteration) === key);
    if (candidates.length === 1) entry = candidates[0];
  }
  const targetLang = targetLanguage.startsWith("ar") ? "ar" : "en";
  const translation = entry ? entry.translations[targetLang] || null : null;
  return {
    source_text: text,
    script,
    transliteration,
    target_language: targetLang,
    translation,
    // Unmatched readings are never fabricated — they report not_available.
    translation_status: translation ? "corpus_match" : "not_available",
    confidence: entry ? entry.confidence : "unknown",
    corpus_id: entry ? entry.identifier : null,
    provenance: entry ? entry.source_url : null,
    provider: entry ? "corpus" : "none",
    source_language: sourceLanguage,
  };
}

/* ---------- script summary ---------- */

/** Resolve a request string (language id, script name, or variation) to a registry id. */
export function resolveLanguageId(input: string): string | null {
  const needle = input.trim().toLowerCase();
  if (!needle) return null;
  if (registry[needle]) return needle;
  for (const [id, p] of Object.entries(registry)) {
    if ((p.variations || []).some((v) => v.toLowerCase() === needle)) return id;
    if ((p.scripts || []).some((s) => s.toLowerCase() === needle)) return id;
  }
  return null;
}

export function buildScriptSummary(languageId: string): ScriptSummary {
  const p: RegistryProfile = registry[languageId] || {};
  return {
    language_id: languageId,
    name: p.name || languageId,
    iso639: p.iso639 || [],
    original_script: p.scripts || (p.script ? [p.script] : []),
    script_family: p.script_family ?? null,
    script_type: p.script_type ?? null,
    writing_direction: p.direction ?? null,
    writing_direction_description: p.writing_direction_description ?? null,
    unicode_blocks: p.unicode_blocks || [],
    variations: p.variations || [],
    dating: p.dating ?? null,
    dating_status: p.dating_status ?? null,
    geographic_scope: p.region || p.geographic_scope || null,
    materials: p.materials || [],
    related_scripts: p.related_scripts || [],
    transliteration_systems: p.transliteration_systems || [],
    notes: p.notes ?? null,
  };
}

/* ---------- languages ---------- */

export function supportedLanguages() {
  const sourceLanguages = Object.entries(registry).map(([id, p]) => ({
    id,
    name: p.name || id,
    original_script: p.scripts || (p.script ? [p.script] : []),
    writing_direction: p.direction ?? null,
  }));
  return {
    source_languages: sourceLanguages,
    ona_scripts: ona.variant_forms,
    target_languages: SUPPORTED_TARGET_LANGUAGES,
  };
}
