import { useState } from "react";
import { jsPDF } from "jspdf";
import { FaArrowLeft, FaCloudUploadAlt, FaHeartbeat } from "react-icons/fa";

const API_BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

/** Full /predict payload (current backend). */
type AnalysisReport = {
  prediction: string;
  confidence: number;
  riskLevel: string;
  observation: string;
  recommendation: string;
  disclaimer: string;
};

type View = "home" | "analysis";

function parseReport(data: unknown): AnalysisReport | null {
  if (!data || typeof data !== "object") return null;
  const o = data as Record<string, unknown>;

  if (
    typeof o.prediction === "string" &&
    typeof o.confidence === "number" &&
    Number.isFinite(o.confidence)
  ) {
    const prediction = o.prediction;
    const isPneumonia = prediction === "Pneumonia";
    return {
      prediction,
      confidence: o.confidence,
      riskLevel:
        typeof o.riskLevel === "string" ? o.riskLevel : isPneumonia ? "High" : "Low",
      observation:
        typeof o.observation === "string"
          ? o.observation
          : isPneumonia
            ? "The AI model detected patterns that may be associated with pneumonia."
            : "The AI model did not detect pneumonia-related patterns in this image.",
      recommendation:
        typeof o.recommendation === "string"
          ? o.recommendation
          : "Follow up with a clinician for any health concerns.",
      disclaimer:
        typeof o.disclaimer === "string"
          ? o.disclaimer
          : "This report is for educational purposes only and is not a replacement for professional medical diagnosis.",
    };
  }

  if (
    typeof o.label === "string" &&
    typeof o.probability_pneumonia === "number" &&
    typeof o.probability_normal === "number"
  ) {
    const isPneumonia = o.label === "PNEUMONIA";
    const prediction = isPneumonia ? "Pneumonia" : "Normal";
    const confidence = isPneumonia
      ? Math.round(o.probability_pneumonia * 10000) / 100
      : Math.round(o.probability_normal * 10000) / 100;
    return {
      prediction,
      confidence,
      riskLevel: isPneumonia ? "High" : "Low",
      observation: isPneumonia
        ? "The AI model detected patterns that may be associated with pneumonia."
        : "The AI model did not detect pneumonia-related patterns in this image.",
      recommendation: isPneumonia
        ? "The model indicates elevated pneumonia risk. Seek prompt medical evaluation; this tool is not a diagnosis."
        : "No pneumonia detected by the model. Consult a doctor if symptoms continue.",
      disclaimer:
        "This report is for educational purposes only and is not a replacement for professional medical diagnosis.",
    };
  }

  return null;
}

function App() {
  const [view, setView] = useState<View>("home");
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<AnalysisReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const goToAnalysis = () => {
    setView("analysis");
    setError(null);
  };

  const goBack = () => {
    setView("home");
    setFile(null);
    setResult(null);
    setError(null);
    setLoading(false);
  };

  const downloadReport = () => {
    if (!result) return;

    const doc = new jsPDF();
    doc.setFontSize(16);
    doc.text("AI Chest X-ray Analysis Report", 20, 20);

    doc.setFontSize(12);
    doc.text(`Prediction: ${result.prediction}`, 20, 40);
    doc.text(`Confidence: ${result.confidence}%`, 20, 50);
    doc.text(`Risk Level: ${result.riskLevel}`, 20, 60);

    doc.text("Observation:", 20, 80);
    const obsLines = doc.splitTextToSize(result.observation, 170);
    doc.text(obsLines, 20, 88);

    let y = 88 + obsLines.length * 6 + 10;
    doc.text("Recommendation:", 20, y);
    const recLines = doc.splitTextToSize(result.recommendation, 170);
    doc.text(recLines, 20, y + 8);

    y = y + 8 + recLines.length * 6 + 10;
    doc.text("Disclaimer:", 20, y);
    const disLines = doc.splitTextToSize(result.disclaimer, 170);
    doc.text(disLines, 20, y + 8);

    doc.save("xray-analysis-report.pdf");
  };

  const handlePredict = async () => {
    if (!file) {
      setError("Please choose a chest X-ray image (JPEG or PNG).");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json().catch(() => null);

      if (!response.ok) {
        const detail =
          typeof (data as { detail?: string } | null)?.detail === "string"
            ? (data as { detail: string }).detail
            : "Prediction failed. Is the API running on port 8000?";
        setResult(null);
        setError(detail);
        return;
      }

      const report = parseReport(data);
      if (!report) {
        setResult(null);
        setError("Unexpected response from server.");
        return;
      }
      setResult(report);
    } catch {
      setResult(null);
      setError("Network error. Check that the backend is running.");
    } finally {
      setLoading(false);
    }
  };

  if (view === "home") {
    return (
      <div className="flex min-h-svh flex-col items-center justify-center px-5 py-12">
        <div className="w-full max-w-lg rounded-2xl border border-[var(--border)] bg-[var(--code-bg)]/40 p-8 shadow-[var(--shadow)] backdrop-blur-sm sm:p-10">
          <div className="mb-6 flex justify-center">
            <span className="flex h-16 w-16 items-center justify-center rounded-2xl bg-[var(--accent-bg)] text-[var(--accent)]">
              <FaHeartbeat className="h-8 w-8" aria-hidden />
            </span>
          </div>
          <h1 className="mb-3 text-balance text-3xl font-semibold tracking-tight text-[var(--text-h)] sm:text-4xl">
            AI Pneumonia Detection
          </h1>
          <p className="mb-8 text-pretty text-[var(--text)] leading-relaxed">
            Upload a chest X-ray for a quick educational screening assist. Use
            alongside professional care only.
          </p>
          <button
            type="button"
            onClick={goToAnalysis}
            className="w-full rounded-xl bg-[var(--accent)] px-5 py-3.5 text-base font-medium text-white shadow-md transition hover:brightness-110 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] active:scale-[0.99]"
          >
            Start analysis
          </button>
          <p className="mt-6 text-center text-sm text-[var(--text)] opacity-90">
            Educational use only — not a medical device.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-svh px-4 pb-12 pt-6 sm:px-6">
      <div className="mx-auto w-full max-w-xl">
        <button
          type="button"
          onClick={goBack}
          className="mb-6 inline-flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--social-bg)] px-3 py-2 text-sm font-medium text-[var(--text-h)] transition hover:bg-[var(--code-bg)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
        >
          <FaArrowLeft className="h-3.5 w-3.5 opacity-80" aria-hidden />
          Back
        </button>

        <div className="rounded-2xl border border-[var(--border)] bg-[var(--code-bg)]/35 p-6 shadow-[var(--shadow)] backdrop-blur-sm sm:p-8">
          <h1 className="mb-6 text-center text-2xl font-semibold tracking-tight text-[var(--text-h)] sm:text-3xl">
            AI Pneumonia Detection
          </h1>

          <div className="flex flex-col gap-4 sm:flex-row sm:items-stretch">
            <label className="flex flex-1 cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed border-[var(--border)] bg-[var(--bg)]/50 px-4 py-8 text-center transition hover:border-[var(--accent-border)] hover:bg-[var(--accent-bg)]/30">
              <FaCloudUploadAlt
                className="h-10 w-10 text-[var(--accent)]"
                aria-hidden
              />
              <span className="text-sm font-medium text-[var(--text-h)]">
                {file ? file.name : "Choose X-ray image"}
              </span>
              <span className="text-xs text-[var(--text)]">JPEG or PNG</span>
              <input
                type="file"
                accept="image/*"
                className="sr-only"
                onChange={(e) => {
                  setFile(e.target.files?.[0] ?? null);
                  setResult(null);
                  setError(null);
                }}
              />
            </label>

            <button
              type="button"
              onClick={handlePredict}
              disabled={loading}
              className="shrink-0 rounded-xl bg-[var(--accent)] px-6 py-4 text-base font-semibold text-white shadow-md transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50 sm:w-40 sm:self-center"
            >
              {loading ? "Predicting…" : "Predict"}
            </button>
          </div>

          {error && (
            <div
              className="mt-5 rounded-xl border border-red-600/35 bg-red-500/10 px-4 py-3 text-left text-sm text-red-800 dark:text-red-200"
              role="alert"
            >
              {error}
            </div>
          )}

          {result && (
            <div className="result mt-8 space-y-4 rounded-xl border border-[var(--border)] bg-[var(--bg)]/60 p-5 text-left">
              <h2 className="text-lg font-semibold text-[var(--text-h)]">
                AI Chest X-ray Analysis Report
              </h2>

              <p className="text-[var(--text)]">
                <strong className="text-[var(--text-h)]">Prediction:</strong>{" "}
                {result.prediction}
              </p>
              <p className="text-[var(--text)]">
                <strong className="text-[var(--text-h)]">Confidence:</strong>{" "}
                {result.confidence}%
              </p>
              <p className="text-[var(--text)]">
                <strong className="text-[var(--text-h)]">Risk Level:</strong>{" "}
                {result.riskLevel}
              </p>

              <h3 className="pt-1 text-base font-semibold text-[var(--text-h)]">
                Observation
              </h3>
              <p className="text-[var(--text)] leading-relaxed">
                {result.observation}
              </p>

              <h3 className="text-base font-semibold text-[var(--text-h)]">
                Recommendation
              </h3>
              <p className="text-[var(--text)] leading-relaxed">
                {result.recommendation}
              </p>

              <h3 className="text-base font-semibold text-[var(--text-h)]">
                Disclaimer
              </h3>
              <p className="text-sm leading-relaxed text-[var(--text)]">
                {result.disclaimer}
              </p>

              <button
                type="button"
                onClick={downloadReport}
                className="mt-2 w-full rounded-xl border border-[var(--border)] bg-[var(--social-bg)] px-4 py-3 text-sm font-semibold text-[var(--text-h)] transition hover:bg-[var(--code-bg)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
              >
                Download Report
              </button>
            </div>
          )}

          <p className="mt-8 text-center text-xs leading-relaxed text-[var(--text)] opacity-90">
            This app is for educational purposes only and is not a replacement
            for professional medical diagnosis.
          </p>
        </div>
      </div>
    </div>
  );
}

export default App;
