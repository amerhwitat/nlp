# NLP / Ancient Script Studio — Cloudflare Worker app

A [Rebyte App Builder](https://rebyte.ai) port of the parent `nlp-studio` app as a
**Vite React** frontend + **Cloudflare Worker** backend (standard Worker structure:
`wrangler.jsonc` + `src/worker.ts`, deployed via Wrangler).

- **Frontend** (`src/main.tsx`, `src/components/`): React port of the nlp-studio SPA —
  upload / camera / text tabs, script & language selectors, pipeline progress steps,
  results (original, transliteration, translation, confidence/provider/provenance badges),
  copy + text-to-speech, localStorage history, JSON/Markdown/TXT export.
- **Worker API** (`src/worker.ts` + `src/nlp/engine.ts`): `GET /api/health`,
  `POST /api/translate`, `GET /api/languages`, `GET /api/script-summary/{language}`
  — same shapes as the FastAPI backend in `../backend/`, backed by the same generated
  JSON tables copied into `src/data/`.
- **OCR**: client-side Tesseract.js lazy-loaded from CDN when needed; degrades
  gracefully to the text tab. Unmatched readings report `not_available` (never fabricated).
- **Data**: `src/data/*.json` are the same tables as `../web/data/`; regenerate both with
  `python scripts/export_static_data.py`.

Build: `pnpm install && pnpm build` · Local Worker preview: `pnpm preview`
(wrangler dev, port 5173). No `name` field is added to `wrangler.jsonc`; the deploy
platform injects deployment identity and provisions its own resources.
