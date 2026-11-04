import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import Topbar from "./components/Topbar";
import {
  DEFAULT_ONA_SCRIPTS,
  DEFAULT_SOURCE_LANGUAGES,
  fetchHealth,
  fetchLanguages,
  postTranslate,
} from "./api";
import { runOcr, validateUpload, OCR_UNAVAILABLE_MESSAGE } from "./ocr";
import {
  appendHistory,
  clearHistory,
  copyText,
  downloadBlob,
  loadHistory,
  payloadToJson,
  payloadToMd,
  payloadToTxt,
  speak,
} from "./clientUtils";
import type {
  HealthResponse,
  HistoryRecord,
  LanguagesResponse,
  OcrInfo,
  TranslatePayload,
} from "./types";

const STEP_ORDER = ["upload", "ocr", "scan", "transliterate", "translate"] as const;
type Step = (typeof STEP_ORDER)[number];
type Tab = "upload" | "camera" | "text";

function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [online, setOnline] = useState(true);
  const [languages, setLanguages] = useState<LanguagesResponse | null>(null);

  const [tab, setTab] = useState<Tab>("upload");
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [script, setScript] = useState("Dadanitic");
  const [sourceLanguage, setSourceLanguage] = useState("ancient-north-arabian");
  const [targetLanguage, setTargetLanguage] = useState("en");

  const [busy, setBusy] = useState(false);
  const [progressStep, setProgressStep] = useState<Step | null>(null);
  const [progressPct, setProgressPct] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TranslatePayload | null>(null);
  const [history, setHistory] = useState<HistoryRecord[]>([]);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const cameraPreviewUrl = useRef<string>("");
  const [cameraPreview, setCameraPreview] = useState<string>("");


  const notify = useCallback((msg: string) => {
    setToastMsg(msg);
    window.setTimeout(() => setToastMsg(null), 2600);
  }, []);

  useEffect(() => {
    loadHistorySafe();
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setOnline(true);
      })
      .catch(() => setOnline(false));
    fetchLanguages()
      .then(setLanguages)
      .catch(() => setLanguages(null));
    function loadHistorySafe() {
      setHistory(loadHistory());
    }
    return () => {
      if (cameraPreviewUrl.current) URL.revokeObjectURL(cameraPreviewUrl.current);
    };
  }, []);

  const sourceOptions = useMemo(
    () => languages?.source_languages ?? DEFAULT_SOURCE_LANGUAGES,
    [languages],
  );
  const scriptOptions = useMemo(() => languages?.ona_scripts ?? DEFAULT_ONA_SCRIPTS, [languages]);
  const targetOptions = useMemo(() => languages?.target_languages ?? ["en", "ar"], [languages]);

  const pickFile = useCallback(
    (f: File | null, fromCamera: boolean) => {
      if (!f) return;
      const problem = validateUpload(f);
      if (problem) {
        setError(problem);
        return;
      }
      setError(null);
      setFile(f);
      if (fromCamera) {
        if (cameraPreviewUrl.current) URL.revokeObjectURL(cameraPreviewUrl.current);
        cameraPreviewUrl.current = URL.createObjectURL(f);
        setCameraPreview(cameraPreviewUrl.current);
      } else {
        setCameraPreview("");
      }
    },
    [],
  );

  const finishResult = useCallback(
    (payload: TranslatePayload) => {
      setResult(payload);
      const t = payload.translation;
      setHistory(
        appendHistory({
          created_at: payload.created_at,
          source: t.source_text,
          transliteration: t.transliteration,
          translation: t.translation,
          target_language: t.target_language,
          status: t.translation_status,
          provider: t.provider,
          script: payload.script,
          source_language: payload.source_language,
          confidence: t.confidence,
        }),
      );
    },
    [],
  );

  const run = useCallback(async () => {
    setError(null);
    setResult(null);
    const isText = tab === "text";
    if (isText && !text.trim()) {
      setError("Enter the inscription text first.");
      return;
    }
    if (!isText && !file) {
      setError("Choose a file first.");
      return;
    }
    setBusy(true);
    setProgressStep("upload");
    setProgressPct(8);
    try {
      let payloadText = text.trim();
      let ocr: OcrInfo | undefined;

      if (!isText && file) {
        setProgressStep("ocr");
        setProgressPct(25);
        const ocrResult = await runOcr(file, (p) =>
          setProgressPct(25 + Math.round(p * 45)),
        );
        ocr = ocrResult.ok
          ? { ok: true, text: ocrResult.text, engine: ocrResult.engine, confidence: ocrResult.confidence }
          : undefined;
        if (!ocrResult.ok || !ocrResult.text) {
          throw new Error(
            OCR_UNAVAILABLE_MESSAGE +
              " (Or the file produced no readable text — try the text tab.)",
          );
        }
        payloadText = ocrResult.text;
        setProgressStep("scan");
        setProgressPct(75);
      } else {
        setProgressStep("scan");
        setProgressPct(60);
      }

      const payload = await postTranslate({
        text: payloadText,
        script,
        source_language: sourceLanguage,
        target_language: targetLanguage,
      });
      if (ocr) payload.ocr = ocr;
      setProgressStep("transliterate");
      setProgressPct(90);
      await new Promise((r) => setTimeout(r, 150));
      setProgressStep("translate");
      setProgressPct(100);
      await new Promise((r) => setTimeout(r, 150));
      finishResult(payload);
      notify("Pipeline complete.");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      setProgressStep(null);
      setProgressPct(0);
    }
  }, [tab, text, file, script, sourceLanguage, targetLanguage, finishResult, notify]);

  const t = result?.translation;
  const s = result?.scan;

  return (
    <div className="app">
      <Topbar health={health} online={online} />

      <main className="content">
        <section className="card input-card" aria-label="Input">
          <div className="tabs" role="tablist">
            {([["upload", "Upload image / PDF"], ["camera", "Camera"], ["text", "Type / paste text"]] as const).map(
              ([id, label]) => (
                <button
                  key={id}
                  className={`tab ${tab === id ? "is-active" : ""}`}
                  role="tab"
                  onClick={() => {
                    setTab(id);
                    setError(null);
                  }}
                >
                  {label}
                </button>
              ),
            )}
          </div>

          {tab === "upload" && (
            <div className="tab-panel is-active" data-panel="upload">
              <div
                className="dropzone"
                tabIndex={0}
                role="button"
                aria-label="Upload an image or PDF"
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(e) => e.key === "Enter" && fileInputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  pickFile(e.dataTransfer.files?.[0] ?? null, false);
                }}
              >
                <div className="dropzone-icon" aria-hidden="true">⇪</div>
                <p className="dropzone-title">Drag &amp; drop an inscription image or PDF</p>
                <p className="dropzone-hint">
                  or <span className="link">browse files</span> — PNG, JPG, WEBP, BMP, TIFF, PDF (max 10&nbsp;MB)
                </p>
                <input
                  type="file"
                  id="fileInput"
                  accept="image/*,.pdf"
                  hidden
                  ref={fileInputRef}
                  onChange={(e) => pickFile(e.target.files?.[0] ?? null, false)}
                />
              </div>
              {file && tab === "upload" && (
                <p className="picked-file">Selected: <strong>{file.name}</strong></p>
              )}
            </div>
          )}

          {tab === "camera" && (
            <div className="tab-panel is-active" data-panel="camera">
              <button className="btn" onClick={() => cameraInputRef.current?.click()}>
                📷 Take / choose photo
              </button>
              <input
                type="file"
                id="cameraInput"
                accept="image/*"
                capture="environment"
                hidden
                ref={cameraInputRef}
                onChange={(e) => pickFile(e.target.files?.[0] ?? null, true)}
              />
              {cameraPreview && (
                <img className="camera-preview" src={cameraPreview} alt="Camera capture preview" />
              )}
              {file && tab === "camera" && (
                <p className="picked-file">Selected: <strong>{file.name}</strong></p>
              )}
            </div>
          )}

          {tab === "text" && (
            <div className="tab-panel is-active" data-panel="text">
              <textarea
                className="text-input"
                rows={4}
                placeholder="Paste inscription text (transliteration or Unicode characters)…"
                value={text}
                onChange={(e) => setText(e.target.value)}
              />
            </div>
          )}

          <div className="controls">
            <label className="field">
              Script
              <select value={script} onChange={(e) => setScript(e.target.value)}>
                {scriptOptions.map((sc) => (
                  <option key={sc} value={sc}>{sc}</option>
                ))}
              </select>
            </label>
            <label className="field">
              Source language
              <select value={sourceLanguage} onChange={(e) => setSourceLanguage(e.target.value)}>
                {sourceOptions.map((o) => (
                  <option key={o.id} value={o.id}>{o.name}</option>
                ))}
              </select>
            </label>
            <label className="field">
              Target language
              <select value={targetLanguage} onChange={(e) => setTargetLanguage(e.target.value)}>
                {targetOptions.map((tl) => (
                  <option key={tl} value={tl}>{tl === "en" ? "English (en)" : tl === "ar" ? "Arabic (ar)" : tl}</option>
                ))}
              </select>
            </label>
            <button className="btn btn-run" disabled={busy} onClick={run}>
              {busy ? "Running…" : "Run pipeline"}
            </button>
          </div>

          {busy && (
            <div className="progress-card" aria-live="polite">
              <div className="progress-label">
                Step: {progressStep} — {progressPct}%
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${progressPct}%` }} />
              </div>
              <ol className="steps">
                {STEP_ORDER.map((st) => (
                  <li
                    key={st}
                    className={
                      progressPct === 100 || (result && !busy)
                        ? "done"
                        : STEP_ORDER.indexOf(st) <= STEP_ORDER.indexOf(progressStep ?? "upload")
                          ? "active"
                          : ""
                    }
                  >
                    {st}
                  </li>
                ))}
              </ol>
            </div>
          )}

          {error && (
            <div className="alert alert-error" role="alert">{error}</div>
          )}
        </section>

        {result && (
          <section className="card results-card" aria-label="Results">
            <h2>Results</h2>
            {result.ocr && (
              <p className="ocr-line">
                OCR ({result.ocr.engine}, confidence {Math.round(result.ocr.confidence * 100)}%):
                <code> {result.ocr.text.slice(0, 200)}</code>
              </p>
            )}
            <div className="result-row">
              <h3>Original</h3>
              <p className="result-text">{result.translation.source_text}</p>
              <button className="btn btn-small" onClick={() => copyText(result.translation.source_text, notify)}>Copy</button>
            </div>
            <div className="result-row">
              <h3>Transliteration</h3>
              <p className="result-text">{result.translation.transliteration}</p>
              <button className="btn btn-small" onClick={() => copyText(result.translation.transliteration, notify)}>Copy</button>
            </div>
            <div className="result-row">
              <h3>Translation ({result.translation.target_language})</h3>
              <p className="result-text">
                {result.translation.translation ?? "not available (no attested corpus match)"}
              </p>
              {result.translation.translation && (
                <button className="btn btn-small" onClick={() => copyText(result.translation.translation!, notify)}>Copy</button>
              )}
            </div>
            <div className="badges">
              <span className={`badge ${result.translation.translation_status === "corpus_match" ? "ok" : "warn"}`}>
                {result.translation.translation_status}
              </span>
              <span className="badge">confidence: {result.translation.confidence}</span>
              <span className="badge">provider: {result.translation.provider}</span>
              {result.translation.corpus_id && <span className="badge">corpus: {result.translation.corpus_id}</span>}
            </div>
            {result.translation.provenance && (
              <p className="provenance">
                Provenance:{" "}
                <a href={result.translation.provenance} target="_blank" rel="noreferrer">
                  {result.translation.provenance}
                </a>
              </p>
            )}
            <div className="speech-buttons">
              <button
                className="btn btn-small"
                onClick={() => speak(result.translation.source_text, "ar", notify)}
              >
                🔊 Speak original
              </button>
              <button
                className="btn btn-small"
                onClick={() => speak(result.translation.transliteration, "en", notify)}
              >
                🔊 Speak transliteration
              </button>
              {result.translation.translation && (
                <button
                  className="btn btn-small"
                  onClick={() => speak(result.translation.translation!, result.translation.target_language, notify)}
                >
                  🔊 Speak translation
                </button>
              )}
            </div>
            <details className="metadata">
              <summary>Script information &amp; Unicode scan</summary>
              <pre>{JSON.stringify({ script_information: result.script_information, scan: { detected_languages: s?.detected_languages, matched_character_count: s?.matched_character_count }, workflow: result.workflow }, null, 2)}</pre>
            </details>
            <div className="export-buttons">
              <button className="btn btn-small" onClick={() => downloadBlob(payloadToJson(result), "application/json", "nlp-studio-result.json")}>Export JSON</button>
              <button className="btn btn-small" onClick={() => downloadBlob(payloadToMd(result), "text/markdown", "nlp-studio-result.md")}>Export Markdown</button>
              <button className="btn btn-small" onClick={() => downloadBlob(payloadToTxt(result), "text/plain", "nlp-studio-result.txt")}>Export TXT</button>
            </div>
          </section>
        )}

        <section className="card history-card" aria-label="History">
          <h2>
            Translation history{" "}
            <button className="btn btn-small" onClick={() => setHistory(loadHistory())}>Refresh</button>{" "}
            {history.length > 0 && (
              <button
                className="btn btn-small"
                onClick={() => {
                  clearHistory();
                  setHistory([]);
                  notify("History cleared.");
                }}
              >
                Clear
              </button>
            )}
          </h2>
          {history.length === 0 ? (
            <p className="hint">No translations yet.</p>
          ) : (
            <table className="history-table">
              <thead>
                <tr><th>When</th><th>Transliteration</th><th>Translation</th><th>Status</th></tr>
              </thead>
              <tbody>
                {history.slice().reverse().map((h, i) => (
                  <tr key={i}>
                    <td>{h.created_at?.replace("T", " ").slice(0, 19)}</td>
                    <td>{h.transliteration.slice(0, 60)}</td>
                    <td>{h.translation ?? "—"}</td>
                    <td>{h.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>

        <footer className="footer">
          Source project: <a href="https://github.com/amerhwitat/nlp" target="_blank" rel="noreferrer">github.com/amerhwitat/nlp</a>
        </footer>
      </main>

      {toastMsg && <div className="toast is-visible">{toastMsg}</div>}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);