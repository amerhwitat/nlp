import type { HealthResponse } from "../types";

interface TopbarProps {
  health: HealthResponse | null;
  online: boolean;
}

export default function Topbar({ health, online }: TopbarProps) {
  let badge = "connecting…";
  let cls = "";
  if (health) {
    if (online) {
      badge = "API connected";
      cls = "is-online";
    } else {
      badge = "Offline";
      cls = "is-offline";
    }
  }
  return (
    <header className="topbar">
      <div className="brand">
        <span className="brand-glyph" aria-hidden="true">
          𐪀
        </span>
        <div className="brand-text">
          <h1>NLP / Ancient Script Studio</h1>
          <p className="tagline">OCR · Transliteration · Translation for ancient inscriptions</p>
        </div>
      </div>
      <div className="topbar-right">
        <span className={`mode-badge ${cls}`}>{badge}</span>
      </div>
    </header>
  );
}
