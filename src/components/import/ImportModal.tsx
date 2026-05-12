"use client";

import { useState } from "react";
import { X, Loader2, CheckCircle2, AlertTriangle } from "lucide-react";
import Button from "@/components/ui/Button";
import ImportInstructions from "./ImportInstructions";

type Provider = "google" | "meta" | "microsoft" | "amazon" | "tiktok";
type Step = "instructions" | "uploading" | "processing" | "done" | "error";

interface ImportResult {
  provider: string;
  profile: Record<string, string | undefined>;
  categories: string[];
  itemCount: number;
}

interface ImportModalProps {
  provider: Provider;
  providerLabel: string;
  providerColor: string;
  onClose: () => void;
  onComplete: () => void;
}

export default function ImportModal({
  provider,
  providerLabel,
  providerColor,
  onClose,
  onComplete,
}: ImportModalProps) {
  const [step, setStep] = useState<Step>("instructions");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<ImportResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFileSelected = async (file: File) => {
    setStep("uploading");
    setProgress(0);
    setError(null);

    try {
      // 1. Get presigned URL
      const urlRes = await fetch("/api/imports/upload-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider }),
      });

      if (!urlRes.ok) {
        const data = await urlRes.json();
        throw new Error(data.error || "Failed to get upload URL");
      }

      const { url, key } = await urlRes.json();

      // 2. Upload directly to S3
      const xhr = new XMLHttpRequest();
      await new Promise<void>((resolve, reject) => {
        xhr.upload.addEventListener("progress", (e) => {
          if (e.lengthComputable) {
            setProgress(Math.round((e.loaded / e.total) * 100));
          }
        });
        xhr.addEventListener("load", () => {
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve();
          } else {
            reject(new Error(`Upload failed: ${xhr.status}`));
          }
        });
        xhr.addEventListener("error", () => reject(new Error("Upload failed")));
        xhr.open("PUT", url);
        xhr.setRequestHeader("Content-Type", "application/zip");
        xhr.send(file);
      });

      // 3. Process the upload
      setStep("processing");
      const processRes = await fetch("/api/imports/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider, s3Key: key }),
      });

      if (!processRes.ok) {
        const data = await processRes.json();
        throw new Error(data.error || "Processing failed");
      }

      const importResult = await processRes.json();
      setResult(importResult);
      setStep("done");
    } catch (err) {
      setError(err instanceof Error ? err.message : "An error occurred");
      setStep("error");
    }
  };

  const handleDone = () => {
    onComplete();
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      {/* Backdrop */}
      <div
        className="absolute inset-0 bg-black/60 backdrop-blur-sm"
        onClick={step === "uploading" || step === "processing" ? undefined : onClose}
      />

      {/* Modal */}
      <div className="relative w-full max-w-lg rounded-xl border border-border bg-background shadow-xl max-h-[90vh] overflow-y-auto">
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-border">
          <div className="flex items-center gap-3">
            <div
              className="w-8 h-8 rounded-lg flex items-center justify-center text-white font-bold text-sm"
              style={{ backgroundColor: providerColor }}
            >
              {providerLabel[0]}
            </div>
            <h2 className="text-lg font-semibold">Import {providerLabel} Data</h2>
          </div>
          {step !== "uploading" && step !== "processing" && (
            <button
              onClick={onClose}
              className="text-text-muted hover:text-foreground transition-colors"
            >
              <X className="w-5 h-5" />
            </button>
          )}
        </div>

        {/* Content */}
        <div className="p-6">
          {step === "instructions" && (
            <ImportInstructions provider={provider} onFileSelected={handleFileSelected} />
          )}

          {step === "uploading" && (
            <div className="text-center py-8">
              <Loader2 className="w-10 h-10 animate-spin text-primary mx-auto mb-4" />
              <p className="text-sm font-medium mb-2">Uploading...</p>
              <div className="w-full bg-surface rounded-full h-2 mb-2">
                <div
                  className="bg-primary h-2 rounded-full transition-all duration-300"
                  style={{ width: `${progress}%` }}
                />
              </div>
              <p className="text-xs text-text-muted">{progress}%</p>
            </div>
          )}

          {step === "processing" && (
            <div className="text-center py-8">
              <Loader2 className="w-10 h-10 animate-spin text-primary mx-auto mb-4" />
              <p className="text-sm font-medium mb-2">Processing your export...</p>
              <p className="text-xs text-text-muted">
                Extracting and parsing your data. This may take a moment.
              </p>
            </div>
          )}

          {step === "done" && result && (
            <div className="text-center py-6">
              <CheckCircle2 className="w-12 h-12 text-secondary mx-auto mb-4" />
              <p className="text-lg font-semibold mb-2">Import Complete</p>
              <p className="text-sm text-text-secondary mb-6">
                Successfully imported your {providerLabel} data.
              </p>

              <div className="text-left bg-surface/50 rounded-lg p-4 mb-6 space-y-2">
                {result.profile.name && (
                  <div className="flex justify-between text-sm">
                    <span className="text-text-muted">Name</span>
                    <span>{result.profile.name}</span>
                  </div>
                )}
                {result.profile.email && (
                  <div className="flex justify-between text-sm">
                    <span className="text-text-muted">Email</span>
                    <span>{result.profile.email}</span>
                  </div>
                )}
                <div className="flex justify-between text-sm">
                  <span className="text-text-muted">Data categories</span>
                  <span>{result.categories.length}</span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-text-muted">Items found</span>
                  <span>{result.itemCount}</span>
                </div>
              </div>

              {result.categories.length > 0 && (
                <div className="text-left mb-6">
                  <p className="text-xs text-text-muted mb-2">Categories found:</p>
                  <div className="flex flex-wrap gap-1.5">
                    {result.categories.slice(0, 15).map((cat) => (
                      <span
                        key={cat}
                        className="inline-flex px-2 py-0.5 text-xs rounded-full bg-surface border border-border text-text-secondary"
                      >
                        {cat}
                      </span>
                    ))}
                    {result.categories.length > 15 && (
                      <span className="inline-flex px-2 py-0.5 text-xs rounded-full bg-surface border border-border text-text-muted">
                        +{result.categories.length - 15} more
                      </span>
                    )}
                  </div>
                </div>
              )}

              <Button className="w-full" onClick={handleDone}>
                Done
              </Button>
            </div>
          )}

          {step === "error" && (
            <div className="text-center py-8">
              <AlertTriangle className="w-12 h-12 text-amber-400 mx-auto mb-4" />
              <p className="text-lg font-semibold mb-2">Import Failed</p>
              <p className="text-sm text-text-secondary mb-6">{error}</p>
              <div className="flex gap-3">
                <Button variant="outline" className="flex-1" onClick={onClose}>
                  Cancel
                </Button>
                <Button className="flex-1" onClick={() => setStep("instructions")}>
                  Try Again
                </Button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
