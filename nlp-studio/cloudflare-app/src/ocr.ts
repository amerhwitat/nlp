/* Client-side OCR: Tesseract.js is lazy-loaded from a CDN only when the user
 * actually runs an image/PDF or camera capture. If the CDN (or OCR itself) is
 * unavailable we degrade gracefully and point at the text tab. */

declare global {
  interface Window {
    Tesseract?: {
      recognize: (
        image: File | Blob | string,
        lang: string,
        options?: {
          logger?: (m: { status: string; progress: number }) => void;
        },
      ) => Promise<{ data: { text: string; confidence: number } }>;
    };
  }
}

const TESSERACT_CDN = "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js";

export const OCR_UNAVAILABLE_MESSAGE =
  "OCR is unavailable (Tesseract.js could not be loaded from CDN). " +
  "Use the “Type / paste text” tab to enter the inscription text directly.";

const loadedScripts = new Set<string>();

function loadScript(src: string): Promise<void> {
  if (loadedScripts.has(src)) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = () => {
      loadedScripts.add(src);
      resolve();
    };
    s.onerror = () => reject(new Error("failed to load " + src));
    document.head.appendChild(s);
  });
}

export interface OcrResult {
  ok: boolean;
  text: string;
  engine: string;
  confidence: number;
}

export async function runOcr(file: File, onProgress: (p: number) => void): Promise<OcrResult> {
  try {
    await loadScript(TESSERACT_CDN);
  } catch {
    throw new Error(OCR_UNAVAILABLE_MESSAGE);
  }
  const Tesseract = window.Tesseract;
  if (!Tesseract) throw new Error(OCR_UNAVAILABLE_MESSAGE);
  const result = await Tesseract.recognize(file, "eng", {
    logger: (m) => {
      if (m.status === "recognizing text" && typeof m.progress === "number") onProgress(m.progress);
    },
  });
  const text = (result.data.text || "").trim();
  return {
    ok: !!text,
    text,
    engine: "tesseract.js",
    confidence: (result.data.confidence || 0) / 100,
  };
}

export function validateUpload(file: File): string | null {
  const ok = /\.(png|jpe?g|webp|bmp|tiff?|pdf)$/i.test(file.name) || /^image\//.test(file.type);
  if (!ok) return "Unsupported file type. Use PNG, JPG, WEBP, BMP, TIFF, or PDF.";
  if (file.size > 10 * 1024 * 1024) return "File too large (max 10 MB).";
  return null;
}
