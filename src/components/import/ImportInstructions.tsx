"use client";

import { ExternalLink, Upload } from "lucide-react";

type Provider = "google" | "meta" | "microsoft" | "amazon" | "tiktok";

interface ImportInstructionsProps {
  provider: Provider;
  onFileSelected: (file: File) => void;
  disabled?: boolean;
}

const INSTRUCTIONS: Record<Provider, { steps: string[]; url: string; urlLabel: string; formatNote: string }> = {
  google: {
    steps: [
      "Go to Google Takeout",
      "Click \"Deselect all\", then select only the services you want",
      "Choose JSON as the export format",
      "Click \"Create export\" and wait for it to complete",
      "Download the ZIP file",
      "Upload it below",
    ],
    url: "https://takeout.google.com",
    urlLabel: "Open Google Takeout",
    formatNote: "Select JSON format when creating your export.",
  },
  meta: {
    steps: [
      "Go to Facebook Settings → Your Information → Download Your Information",
      "Select the data categories you want to export",
      "Choose JSON as the format and set date range",
      "Click \"Request a download\"",
      "Wait for the email notification that your file is ready",
      "Download the ZIP file and upload it below",
    ],
    url: "https://www.facebook.com/dyi",
    urlLabel: "Open Meta Download Your Information",
    formatNote: "Make sure to select JSON format (not HTML).",
  },
  microsoft: {
    steps: [
      "Go to Microsoft Privacy Dashboard",
      "Click \"Download your data\"",
      "Select the data types you want",
      "Click \"Create archive\"",
      "Wait for the email notification that your file is ready",
      "Download the ZIP file and upload it below",
    ],
    url: "https://account.microsoft.com/privacy",
    urlLabel: "Open Microsoft Privacy Dashboard",
    formatNote: "The export includes JSON and CSV files.",
  },
  amazon: {
    steps: [
      "Go to Amazon Privacy Central",
      "Click \"Request My Data\"",
      "Select \"Request All Your Data\" or specific categories",
      "Wait for the email notification (may take several days)",
      "Download the ZIP file from the link in the email",
      "Upload it below",
    ],
    url: "https://www.amazon.com/gp/privacycentral/dsar/preview.html",
    urlLabel: "Open Amazon Privacy Central",
    formatNote: "Amazon exports include CSV files.",
  },
  tiktok: {
    steps: [
      "Open TikTok app → Profile → Menu (three lines)",
      "Go to Settings and Privacy → Account",
      "Tap \"Download your data\"",
      "Select JSON as the file format",
      "Click \"Request data\" and wait for it to be ready",
      "Download the ZIP file and upload it below",
    ],
    url: "https://www.tiktok.com/setting/download-your-data",
    urlLabel: "Open TikTok Data Download",
    formatNote: "Make sure to select JSON format (not TXT).",
  },
};

const MAX_SIZE = 2 * 1024 * 1024 * 1024; // 2 GB

export default function ImportInstructions({ provider, onFileSelected, disabled }: ImportInstructionsProps) {
  const info = INSTRUCTIONS[provider];

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > MAX_SIZE) {
      alert("File is too large. Maximum size is 2 GB.");
      return;
    }
    if (!file.name.toLowerCase().endsWith(".zip")) {
      alert("Please select a ZIP file.");
      return;
    }
    onFileSelected(file);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    if (file.size > MAX_SIZE) {
      alert("File is too large. Maximum size is 2 GB.");
      return;
    }
    if (!file.name.toLowerCase().endsWith(".zip")) {
      alert("Please select a ZIP file.");
      return;
    }
    onFileSelected(file);
  };

  return (
    <div className="space-y-5">
      {/* Instructions */}
      <div>
        <h3 className="text-sm font-medium mb-3">How to export your data:</h3>
        <ol className="space-y-2">
          {info.steps.map((step, i) => (
            <li key={i} className="flex gap-3 text-sm text-text-secondary">
              <span className="shrink-0 w-5 h-5 rounded-full bg-primary/15 text-primary text-xs flex items-center justify-center font-medium">
                {i + 1}
              </span>
              {step}
            </li>
          ))}
        </ol>
      </div>

      {/* Link to provider export page */}
      <a
        href={info.url}
        target="_blank"
        rel="noopener noreferrer"
        className="inline-flex items-center gap-2 text-sm text-primary hover:text-primary-light transition-colors"
      >
        <ExternalLink className="w-4 h-4" />
        {info.urlLabel}
      </a>

      <p className="text-xs text-text-muted">{info.formatNote}</p>

      {/* File drop zone */}
      <div
        onDrop={handleDrop}
        onDragOver={(e) => e.preventDefault()}
        className={`border-2 border-dashed rounded-xl p-8 text-center transition-colors ${
          disabled
            ? "border-border opacity-50 cursor-not-allowed"
            : "border-border hover:border-primary/50 cursor-pointer"
        }`}
      >
        <Upload className="w-8 h-8 text-text-muted mx-auto mb-3" />
        <p className="text-sm text-text-secondary mb-1">
          Drag and drop your ZIP file here, or click to browse
        </p>
        <p className="text-xs text-text-muted">ZIP files up to 2 GB</p>
        <input
          type="file"
          accept=".zip,application/zip"
          onChange={handleFileChange}
          disabled={disabled}
          className="absolute inset-0 w-full h-full opacity-0 cursor-pointer disabled:cursor-not-allowed"
          style={{ position: "relative" }}
        />
      </div>
    </div>
  );
}
