/* Shared API types used by both the Worker and the React frontend. */

export interface ScriptSummary {
  language_id: string;
  name: string;
  iso639: string[];
  original_script: string[];
  script_family: string | null;
  script_type: string | null;
  writing_direction: string | null;
  writing_direction_description: string | null;
  unicode_blocks: string[];
  variations: string[];
  dating: string | null;
  dating_status: string | null;
  geographic_scope: string | null;
  materials: string[];
  related_scripts: string[];
  transliteration_systems: string[];
  notes: string | null;
}

export interface ScannedCharacter {
  index: number;
  character: string;
  codepoint: string;
  name: string;
  transliteration: string;
  matches: string[];
}

export interface ScanResult {
  text: string;
  encoding: string;
  detected_languages: string[];
  counts: Record<string, number>;
  characters: ScannedCharacter[];
  matched_character_count: number;
}

export interface TranslationResult {
  source_text: string;
  script: string;
  transliteration: string;
  target_language: string;
  translation: string | null;
  translation_status: "corpus_match" | "not_available";
  confidence: string;
  corpus_id: string | null;
  provenance: string | null;
  provider: string;
  source_language: string;
}

export interface OcrInfo {
  ok: boolean;
  text: string;
  engine: string;
  confidence: number;
}

export interface TranslatePayload {
  title: string;
  result_id: string;
  created_at: string;
  script: string;
  source_language: string;
  target_language: string;
  scan: ScanResult;
  translation: TranslationResult;
  script_information: ScriptSummary;
  workflow: string;
  ocr?: OcrInfo;
}

export interface LanguageProfileInfo {
  id: string;
  name: string;
  original_script: string[];
  writing_direction: string | null;
}

export interface LanguagesResponse {
  source_languages: LanguageProfileInfo[];
  ona_scripts: string[];
  target_languages: string[];
}

export interface HealthResponse {
  status: string;
  app: string;
  version: string;
  capabilities: string[];
  target_languages: string[];
}

export interface HistoryRecord {
  created_at: string;
  source: string;
  transliteration: string;
  translation: string | null;
  target_language: string;
  status: string;
  provider: string;
  script: string;
  source_language: string;
  confidence: string;
}

/* Registry / data-table shapes (Worker side). */

export interface OnaCharacter {
  codepoint: number;
  character: string;
  name: string;
  transliteration: string;
  utf8_hex: string;
}

export interface OnaData {
  first: number;
  last: number;
  variant_forms: string[];
  characters: OnaCharacter[];
  by_character: Record<string, string>;
}

export interface RegistryProfile {
  id: string;
  name: string;
  iso639?: string[];
  scripts?: string[];
  script?: string;
  script_family?: string;
  script_type?: string;
  direction?: string;
  writing_direction_description?: string;
  unicode_blocks?: string[];
  variations?: string[];
  dating?: string;
  dating_status?: string;
  region?: string;
  geographic_scope?: string;
  materials?: string[];
  related_scripts?: string[];
  transliteration_systems?: string[];
  notes?: string;
}

export interface LanguageProfile {
  id: string;
  language: string;
  iso639: string[];
  scripts: string[];
  direction: string;
  ranges: string[];
  notes?: string;
}

export interface CorpusEntry {
  identifier: string;
  script: string;
  transliteration: string;
  translations: { en?: string; ar?: string };
  source_url: string;
  confidence: string;
}
