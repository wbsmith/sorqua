"use client";

import { useState, useEffect, useCallback } from "react";
import { useSession } from "next-auth/react";
import { useRouter } from "next/navigation";
import Image from "next/image";
import Link from "next/link";
import {
  Shield,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  ArrowRight,
  Upload,
} from "lucide-react";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import ImportModal from "@/components/import/ImportModal";

const PROVIDERS = [
  { id: "google" as const, label: "Google", color: "#4285F4", description: "Email, profile, contacts" },
  { id: "meta" as const, label: "Meta", color: "#1877F2", description: "Profile, friends, activity" },
  { id: "microsoft" as const, label: "Microsoft", color: "#00A4EF", description: "Email, profile, documents" },
  { id: "amazon" as const, label: "Amazon", color: "#FF9900", description: "Profile, orders, addresses" },
  { id: "tiktok" as const, label: "TikTok", color: "#000000", description: "Profile, videos, stats" },
];

type Step = "welcome" | "breaches" | "connect" | "complete";

export default function OnboardingPage() {
  const { data: session, status } = useSession();
  const router = useRouter();
  const [step, setStep] = useState<Step>("welcome");
  const [breachCount, setBreachCount] = useState<number | null>(null);
  const [breachLoading, setBreachLoading] = useState(false);
  const [breachError, setBreachError] = useState<string | null>(null);
  const [importProvider, setImportProvider] = useState<typeof PROVIDERS[number] | null>(null);
  const [importedProviders, setImportedProviders] = useState<Set<string>>(new Set());

  const runBreachCheck = useCallback(async () => {
    setBreachLoading(true);
    setBreachError(null);
    try {
      const res = await fetch("/api/data-sync/hibp", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Breach check failed");
      setBreachCount(data.summary.itemCount);
    } catch (err) {
      setBreachError(err instanceof Error ? err.message : "Failed to check breaches");
    } finally {
      setBreachLoading(false);
    }
  }, []);

  useEffect(() => {
    if (step === "breaches" && breachCount === null && !breachLoading) {
      runBreachCheck();
    }
  }, [step, breachCount, breachLoading, runBreachCheck]);

  if (status === "loading") {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-primary" />
      </div>
    );
  }

  if (!session) {
    router.push("/login");
    return null;
  }

  const handleImportComplete = (providerId: string) => {
    setImportedProviders((prev) => new Set(prev).add(providerId));
  };

  return (
    <div className="min-h-screen flex items-center justify-center px-4 py-12 relative overflow-hidden">
      <div className="absolute inset-0 bg-gradient-to-b from-primary/5 to-transparent pointer-events-none" />

      <div className="w-full max-w-lg relative">
        {/* Logo */}
        <div className="text-center mb-8">
          <Link href="/" className="inline-flex items-center gap-2 mb-2">
            <Image src="/sorqua-logo.svg" alt="sorqua" width={32} height={32} className="rounded-full" />
            <span className="text-2xl font-semibold">
              user<span className="text-primary">data</span>
            </span>
          </Link>
        </div>

        {/* Progress dots */}
        <div className="flex justify-center gap-2 mb-8">
          {(["welcome", "breaches", "connect", "complete"] as Step[]).map((s, i) => (
            <div
              key={s}
              className={`w-2.5 h-2.5 rounded-full transition-colors ${
                s === step ? "bg-primary" : i < ["welcome", "breaches", "connect", "complete"].indexOf(step) ? "bg-primary/50" : "bg-border"
              }`}
            />
          ))}
        </div>

        {/* Step: Welcome */}
        {step === "welcome" && (
          <Card className="p-8 text-center">
            <div className="w-16 h-16 rounded-full bg-primary/10 flex items-center justify-center mx-auto mb-6">
              <Shield className="w-8 h-8 text-primary" />
            </div>
            <h1 className="text-2xl font-bold mb-3">
              Let&apos;s see where your data lives
            </h1>
            <p className="text-text-secondary mb-8">
              We&apos;ll check for known data breaches and help you import your data
              to build a complete picture of your data footprint.
            </p>
            <Button size="lg" className="w-full" onClick={() => setStep("breaches")}>
              Get Started
              <ArrowRight className="w-5 h-5 ml-2" />
            </Button>
          </Card>
        )}

        {/* Step: Breach Check */}
        {step === "breaches" && (
          <Card className="p-8 text-center">
            <div className="w-16 h-16 rounded-full bg-primary/10 flex items-center justify-center mx-auto mb-6">
              {breachLoading ? (
                <Loader2 className="w-8 h-8 animate-spin text-primary" />
              ) : breachCount !== null && breachCount > 0 ? (
                <AlertTriangle className="w-8 h-8 text-amber-400" />
              ) : breachCount === 0 ? (
                <CheckCircle2 className="w-8 h-8 text-secondary" />
              ) : (
                <Shield className="w-8 h-8 text-primary" />
              )}
            </div>

            <h2 className="text-xl font-bold mb-3">Breach Check</h2>

            {breachLoading && (
              <p className="text-text-secondary mb-6">
                Checking known data breaches for {session.user?.email}...
              </p>
            )}

            {breachError && (
              <div className="mb-6">
                <p className="text-red-400 mb-4">{breachError}</p>
                <Button variant="outline" size="sm" onClick={runBreachCheck}>
                  Retry
                </Button>
              </div>
            )}

            {breachCount !== null && !breachLoading && (
              <div className="mb-6">
                {breachCount > 0 ? (
                  <>
                    <p className="text-3xl font-bold text-amber-400 mb-2">{breachCount}</p>
                    <p className="text-text-secondary">
                      {breachCount === 1 ? "breach" : "breaches"} found for your email.
                      We&apos;ll help you understand and manage your exposure.
                    </p>
                  </>
                ) : (
                  <p className="text-text-secondary">
                    No known breaches found for your email. Great news!
                  </p>
                )}
              </div>
            )}

            {!breachLoading && (
              <Button size="lg" className="w-full" onClick={() => setStep("connect")}>
                Continue
                <ArrowRight className="w-5 h-5 ml-2" />
              </Button>
            )}
          </Card>
        )}

        {/* Step: Import Data */}
        {step === "connect" && (
          <Card className="p-8">
            <h2 className="text-xl font-bold mb-2 text-center">Import Your Data</h2>
            <p className="text-text-secondary text-center mb-6">
              Export your data from each provider, then upload the ZIP file to discover where your data is stored.
            </p>

            <div className="space-y-3">
              {PROVIDERS.map((p) => {
                const imported = importedProviders.has(p.id);
                return (
                  <button
                    key={p.id}
                    onClick={() => setImportProvider(p)}
                    className="w-full flex items-center justify-between p-4 rounded-lg border border-border hover:border-border-hover transition-colors text-left"
                  >
                    <div className="flex items-center gap-3">
                      <div
                        className="w-10 h-10 rounded-lg flex items-center justify-center text-white font-bold text-sm"
                        style={{ backgroundColor: p.color }}
                      >
                        {p.label[0]}
                      </div>
                      <div>
                        <p className="font-medium">{p.label}</p>
                        <p className="text-xs text-text-muted">{p.description}</p>
                      </div>
                    </div>
                    {imported ? (
                      <CheckCircle2 className="w-5 h-5 text-secondary shrink-0" />
                    ) : (
                      <Upload className="w-4 h-4 text-text-muted shrink-0" />
                    )}
                  </button>
                );
              })}
            </div>

            <div className="mt-6 flex gap-3">
              <Button
                variant="outline"
                className="flex-1"
                onClick={() => setStep("complete")}
              >
                {importedProviders.size > 0 ? "Continue" : "Skip for now"}
              </Button>
            </div>
          </Card>
        )}

        {/* Step: Complete */}
        {step === "complete" && (
          <Card className="p-8 text-center">
            <div className="w-16 h-16 rounded-full bg-secondary/10 flex items-center justify-center mx-auto mb-6">
              <CheckCircle2 className="w-8 h-8 text-secondary" />
            </div>
            <h2 className="text-xl font-bold mb-3">You&apos;re all set!</h2>
            <p className="text-text-secondary mb-8">
              Your data inventory is ready. Head to your dashboard to explore your data footprint.
            </p>
            <Link href="/dashboard">
              <Button size="lg" className="w-full">
                Go to Dashboard
                <ArrowRight className="w-5 h-5 ml-2" />
              </Button>
            </Link>
          </Card>
        )}
      </div>

      {importProvider && (
        <ImportModal
          provider={importProvider.id}
          providerLabel={importProvider.label}
          providerColor={importProvider.color}
          onClose={() => setImportProvider(null)}
          onComplete={() => handleImportComplete(importProvider.id)}
        />
      )}
    </div>
  );
}
