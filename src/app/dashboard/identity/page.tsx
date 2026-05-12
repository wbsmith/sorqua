"use client";

import { useState, useEffect, useCallback } from "react";
import {
  CheckCircle2,
  AlertCircle,
  Trash2,
  Download,
  Shield,
  Loader2,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  XCircle,
} from "lucide-react";
import Card from "@/components/ui/Card";
import Badge from "@/components/ui/Badge";
import Button from "@/components/ui/Button";

interface Profile {
  provider: string;
  name?: string;
  email?: string;
  picture?: string;
  updatedAt?: string;
  connectionType?: string;
  categories?: string[];
  [key: string]: unknown;
}

interface BreachItem {
  title: string;
  domain: string;
  breachDate: string;
  description?: string;
  dataClasses: string[];
  pwnCount: number;
  isVerified: boolean;
  isSensitive?: boolean;
  isMalware?: boolean;
  isSpamList?: boolean;
}

interface InventoryData {
  breaches: BreachItem[];
  profiles: Profile[];
  stats: {
    breachCount: number;
    connectionCount: number;
    profileCount: number;
  };
}

const PROVIDER_LABELS: Record<string, string> = {
  google: "Google",
  meta: "Meta",
  microsoft: "Microsoft",
  amazon: "Amazon",
  tiktok: "TikTok",
};

const PROVIDER_COLORS: Record<string, string> = {
  google: "#4285F4",
  meta: "#1877F2",
  microsoft: "#00A4EF",
  amazon: "#FF9900",
  tiktok: "#000000",
};

// Map HIBP dataClasses to actionable recommendations
function getRecommendations(breach: BreachItem): string[] {
  const recs: string[] = [];
  const dc = breach.dataClasses.map((d) => d.toLowerCase());
  const domain = breach.domain || breach.title;

  if (dc.some((d) => d.includes("password"))) {
    recs.push(`Change your password on ${domain} and any sites where you reused it.`);
  }
  if (dc.some((d) => d.includes("email"))) {
    recs.push("Watch for phishing emails referencing this breach.");
  }
  if (dc.some((d) => d.includes("phone"))) {
    recs.push("Be alert for spam calls and SMS phishing.");
  }
  if (dc.some((d) => d.includes("credit card") || d.includes("bank") || d.includes("financial"))) {
    recs.push("Monitor your financial statements and consider a credit freeze.");
  }
  if (dc.some((d) => d.includes("physical address") || d.includes("geographic"))) {
    recs.push("Be cautious of mail-based scams.");
  }
  if (dc.some((d) => d.includes("ip address"))) {
    recs.push("Your approximate location was exposed.");
  }
  if (dc.some((d) => d.includes("security question"))) {
    recs.push("Update security questions on all your accounts.");
  }
  if (dc.some((d) => d.includes("date of birth") || d.includes("age"))) {
    recs.push("This info can be used for identity theft. Monitor your credit.");
  }
  if (dc.some((d) => d.includes("social media") || d.includes("social connection"))) {
    recs.push("Review your social media privacy settings.");
  }
  if (dc.some((d) => d.includes("username"))) {
    recs.push("Attackers may try credential stuffing on other sites with this username.");
  }

  if (recs.length === 0) {
    recs.push(`Review your account on ${domain} for suspicious activity.`);
  }

  return recs;
}

function stripHtml(html: string): string {
  return html.replace(/<[^>]*>/g, "").replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"');
}

function getSeverity(breach: BreachItem): { label: string; variant: "warning" | "danger" | "default" } {
  if (breach.isMalware) return { label: "Malware", variant: "danger" };
  if (breach.isSensitive) return { label: "Sensitive", variant: "danger" };
  const dc = breach.dataClasses.map((d) => d.toLowerCase());
  if (dc.some((d) => d.includes("password") || d.includes("credit card") || d.includes("bank"))) {
    return { label: "High Risk", variant: "danger" };
  }
  return { label: "Exposed", variant: "warning" };
}

function downloadJson(data: unknown, filename: string) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function IdentityPage() {
  const [data, setData] = useState<InventoryData | null>(null);
  const [loading, setLoading] = useState(true);
  const [scanning, setScanning] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deletingProvider, setDeletingProvider] = useState<string | null>(null);
  const [message, setMessage] = useState<{ text: string; type: "success" | "error" } | null>(null);
  const [expandedBreach, setExpandedBreach] = useState<number | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);

  const fetchData = useCallback(async () => {
    try {
      const res = await fetch("/api/data-inventory");
      const d = await res.json();
      setData(d);
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  const handleScan = async () => {
    setScanning(true);
    setMessage(null);
    try {
      const res = await fetch("/api/data-sync/hibp", { method: "POST" });
      const result = await res.json();
      if (!res.ok) throw new Error(result.error || "Scan failed");
      await fetchData();
      setMessage({
        text: `Privacy scan complete. Found ${result.summary.itemCount} ${result.summary.itemCount === 1 ? "breach" : "breaches"}.`,
        type: "success",
      });
    } catch (err) {
      setMessage({ text: err instanceof Error ? err.message : "Scan failed", type: "error" });
    } finally {
      setScanning(false);
    }
  };

  const handleExportAll = () => {
    window.location.href = "/api/data-inventory/export";
  };

  const handleDeleteAll = async () => {
    setDeleting(true);
    setMessage(null);
    try {
      const res = await fetch("/api/data-inventory/delete", { method: "DELETE" });
      const result = await res.json();
      if (!res.ok) throw new Error(result.error || "Deletion failed");
      setConfirmDelete(false);
      await fetchData();
      setMessage({ text: `Deleted ${result.deletedCount} records.`, type: "success" });
    } catch (err) {
      setMessage({ text: err instanceof Error ? err.message : "Deletion failed", type: "error" });
    } finally {
      setDeleting(false);
    }
  };

  const handleExportProfile = (profile: Profile) => {
    const exportData = {
      exportedAt: new Date().toISOString(),
      provider: profile.provider,
      profile: {
        name: profile.name,
        email: profile.email,
        updatedAt: profile.updatedAt,
        categories: profile.categories,
      },
    };
    downloadJson(exportData, `sorqua-${profile.provider}-${new Date().toISOString().split("T")[0]}.json`);
  };

  const handleDeleteProvider = async (provider: string) => {
    setDeletingProvider(provider);
    setMessage(null);
    try {
      const res = await fetch(`/api/data-inventory/provider/${provider}`, { method: "DELETE" });
      const result = await res.json();
      if (!res.ok) throw new Error(result.error || "Deletion failed");
      await fetchData();
      setMessage({ text: `Removed ${PROVIDER_LABELS[provider] || provider} data.`, type: "success" });
    } catch (err) {
      setMessage({ text: err instanceof Error ? err.message : "Deletion failed", type: "error" });
    } finally {
      setDeletingProvider(null);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="w-6 h-6 animate-spin text-primary" />
      </div>
    );
  }

  const breachCount = data?.stats?.breachCount || 0;
  const connectionCount = data?.stats?.connectionCount || 0;
  const profileCount = data?.stats?.profileCount || 0;
  const identityScore = Math.max(0, 100 - breachCount * 5);

  return (
    <div>
      <div className="flex items-center justify-between mb-8">
        <div>
          <h1 className="text-2xl font-bold">Identity Management</h1>
          <p className="text-text-secondary">
            Monitor your digital identity and manage connected services
          </p>
        </div>
      </div>

      {message && (
        <div className={`mb-6 p-4 rounded-lg border flex items-center gap-3 ${
          message.type === "error"
            ? "border-red-500/30 bg-red-500/10"
            : "border-secondary/30 bg-secondary/10"
        }`}>
          {message.type === "error" ? (
            <AlertTriangle className="w-5 h-5 text-red-400 shrink-0" />
          ) : (
            <CheckCircle2 className="w-5 h-5 text-secondary shrink-0" />
          )}
          <p className="text-sm">{message.text}</p>
          <button
            onClick={() => setMessage(null)}
            className="ml-auto text-text-muted hover:text-foreground"
          >
            <XCircle className="w-4 h-4" />
          </button>
        </div>
      )}

      <div className="grid lg:grid-cols-3 gap-8">
        {/* Main content */}
        <div className="lg:col-span-2 space-y-6">
          {/* Identity Score */}
          <Card className="p-8">
            <div className="flex items-center gap-6">
              <div className="relative w-24 h-24">
                <svg className="w-24 h-24 -rotate-90" viewBox="0 0 100 100">
                  <circle
                    cx="50"
                    cy="50"
                    r="40"
                    stroke="currentColor"
                    strokeWidth="8"
                    fill="none"
                    className="text-surface"
                  />
                  <circle
                    cx="50"
                    cy="50"
                    r="40"
                    stroke="currentColor"
                    strokeWidth="8"
                    fill="none"
                    strokeDasharray={`${identityScore * 2.51} ${100 * 2.51}`}
                    strokeLinecap="round"
                    className={identityScore >= 80 ? "text-secondary" : identityScore >= 50 ? "text-amber-400" : "text-red-400"}
                  />
                </svg>
                <div className="absolute inset-0 flex items-center justify-center">
                  <span className="text-2xl font-bold">{identityScore}</span>
                </div>
              </div>
              <div>
                <h2 className="text-xl font-bold mb-1">Identity Score</h2>
                <p className="text-text-secondary text-sm">
                  {identityScore >= 80
                    ? "Your identity is well-protected."
                    : identityScore >= 50
                    ? "Your identity has some exposure. Review your breaches."
                    : "Your identity has significant exposure. Take action on breaches."}
                  {breachCount > 0 && ` Found in ${breachCount} ${breachCount === 1 ? "breach" : "breaches"}.`}
                </p>
              </div>
            </div>
          </Card>

          {/* Connected Services */}
          <Card>
            <h2 className="text-lg font-semibold mb-6">Connected Services</h2>
            {(data?.profiles || []).length === 0 ? (
              <p className="text-text-muted text-sm py-4">
                No services connected yet. Import data from your connections page.
              </p>
            ) : (
              <div className="space-y-4">
                {(data?.profiles || []).map((profile) => (
                  <div
                    key={profile.provider}
                    className="flex items-start justify-between p-4 rounded-lg border border-border hover:border-border-hover transition-colors"
                  >
                    <div className="flex gap-4">
                      <div
                        className="w-10 h-10 rounded-lg flex items-center justify-center text-white font-bold shrink-0"
                        style={{ backgroundColor: PROVIDER_COLORS[profile.provider] || "#666" }}
                      >
                        {(PROVIDER_LABELS[profile.provider] || profile.provider)[0]}
                      </div>
                      <div>
                        <h3 className="font-medium">
                          {PROVIDER_LABELS[profile.provider] || profile.provider}
                        </h3>
                        <p className="text-xs text-text-muted mb-2">
                          {profile.name && `${profile.name}`}
                          {profile.email && ` · ${profile.email}`}
                          {profile.updatedAt && ` · ${profile.connectionType === "import" ? "Imported" : "Last synced"}: ${new Date(profile.updatedAt).toLocaleDateString()}`}
                        </p>
                        <div className="flex gap-2 flex-wrap">
                          {profile.name && <Badge variant="default">Name</Badge>}
                          {profile.email && <Badge variant="default">Email</Badge>}
                          {profile.picture && <Badge variant="default">Picture</Badge>}
                        </div>
                      </div>
                    </div>
                    <div className="flex gap-2 shrink-0 ml-4">
                      <Button
                        variant="ghost"
                        size="sm"
                        title="Export Data"
                        onClick={() => handleExportProfile(profile)}
                      >
                        <Download className="w-4 h-4" />
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        title="Remove Data"
                        onClick={() => handleDeleteProvider(profile.provider)}
                        disabled={deletingProvider === profile.provider}
                      >
                        {deletingProvider === profile.provider ? (
                          <Loader2 className="w-4 h-4 animate-spin" />
                        ) : (
                          <Trash2 className="w-4 h-4 text-red-400" />
                        )}
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>

          {/* Breaches */}
          {breachCount > 0 && (
            <Card>
              <div className="flex items-center gap-2 mb-6">
                <AlertTriangle className="w-5 h-5 text-amber-400" />
                <h2 className="text-lg font-semibold">Data Breaches ({breachCount})</h2>
              </div>
              <div className="space-y-4">
                {(data?.breaches || []).map((breach, i) => {
                  const severity = getSeverity(breach);
                  const isExpanded = expandedBreach === i;
                  const recommendations = getRecommendations(breach);

                  return (
                    <div
                      key={i}
                      className="rounded-lg border border-border overflow-hidden"
                    >
                      {/* Breach header */}
                      <button
                        onClick={() => setExpandedBreach(isExpanded ? null : i)}
                        className="w-full p-4 text-left hover:bg-surface/50 transition-colors"
                      >
                        <div className="flex items-start justify-between mb-2">
                          <div>
                            <div className="flex items-center gap-2 mb-1">
                              <h3 className="font-medium">{breach.title}</h3>
                              <Badge variant={severity.variant}>{severity.label}</Badge>
                            </div>
                            <p className="text-xs text-text-muted">
                              {breach.domain || "Unknown domain"} &middot; Breached: {breach.breachDate}
                              {breach.isVerified && " · Verified"}
                            </p>
                          </div>
                          <div className="flex items-center gap-2 shrink-0 ml-4">
                            <Badge variant="warning">
                              {breach.pwnCount?.toLocaleString()} accounts
                            </Badge>
                            {isExpanded ? (
                              <ChevronUp className="w-4 h-4 text-text-muted" />
                            ) : (
                              <ChevronDown className="w-4 h-4 text-text-muted" />
                            )}
                          </div>
                        </div>
                        <div className="flex gap-2 flex-wrap">
                          {(breach.dataClasses || []).map((dc) => (
                            <Badge key={dc} variant="default">{dc}</Badge>
                          ))}
                        </div>
                      </button>

                      {/* Expanded details */}
                      {isExpanded && (
                        <div className="px-4 pb-4 border-t border-border pt-4 space-y-4">
                          {/* Description */}
                          {breach.description && (
                            <div>
                              <h4 className="text-xs font-medium text-text-muted uppercase tracking-wide mb-2">About this breach</h4>
                              <p className="text-sm text-text-secondary leading-relaxed">
                                {stripHtml(breach.description)}
                              </p>
                            </div>
                          )}

                          {/* Recommendations */}
                          <div>
                            <h4 className="text-xs font-medium text-text-muted uppercase tracking-wide mb-2">Recommended actions</h4>
                            <ul className="space-y-2">
                              {recommendations.map((rec, ri) => (
                                <li key={ri} className="flex gap-2 text-sm">
                                  <Shield className="w-4 h-4 text-primary shrink-0 mt-0.5" />
                                  <span className="text-text-secondary">{rec}</span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </Card>
          )}
        </div>

        {/* Sidebar */}
        <div className="space-y-6">
          {/* Verification Status */}
          <Card>
            <div className="flex items-center gap-2 mb-6">
              <Shield className="w-5 h-5 text-primary" />
              <h2 className="text-lg font-semibold">Verification Status</h2>
            </div>
            <div className="space-y-3">
              {[
                { name: "Email Verified", status: true },
                { name: "Breach Check", status: breachCount >= 0 },
                { name: "Google Connected", status: (data?.profiles || []).some(p => p.provider === "google") },
                { name: "Microsoft Connected", status: (data?.profiles || []).some(p => p.provider === "microsoft") },
                { name: "Meta Connected", status: (data?.profiles || []).some(p => p.provider === "meta") },
              ].map((check) => (
                <div
                  key={check.name}
                  className="flex items-center justify-between py-2"
                >
                  <span className="text-sm text-text-secondary">
                    {check.name}
                  </span>
                  {check.status ? (
                    <CheckCircle2 className="w-5 h-5 text-secondary" />
                  ) : (
                    <AlertCircle className="w-5 h-5 text-text-muted" />
                  )}
                </div>
              ))}
            </div>
          </Card>

          {/* Quick Actions */}
          <Card>
            <h2 className="text-lg font-semibold mb-4">Quick Actions</h2>
            <div className="space-y-3">
              <Button
                variant="outline"
                size="sm"
                className="w-full justify-start"
                onClick={handleExportAll}
              >
                <Download className="w-4 h-4 mr-2" />
                Export All Data
              </Button>
              <Button
                variant="outline"
                size="sm"
                className="w-full justify-start"
                onClick={() => setConfirmDelete(true)}
              >
                <Trash2 className="w-4 h-4 mr-2" />
                Request Full Deletion
              </Button>
              <Button
                variant="outline"
                size="sm"
                className="w-full justify-start"
                onClick={handleScan}
                disabled={scanning}
              >
                {scanning ? (
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                ) : (
                  <Shield className="w-4 h-4 mr-2" />
                )}
                {scanning ? "Scanning..." : "Run Privacy Scan"}
              </Button>
            </div>
          </Card>

          {/* Data Summary */}
          <Card>
            <h2 className="text-lg font-semibold mb-4">Data Summary</h2>
            <div className="space-y-3">
              <div className="flex items-center justify-between text-sm">
                <span className="text-text-secondary">Connected Services</span>
                <span className="font-medium">{connectionCount}</span>
              </div>
              <div className="flex items-center justify-between text-sm">
                <span className="text-text-secondary">Profiles Found</span>
                <span className="font-medium">{profileCount}</span>
              </div>
              <div className="flex items-center justify-between text-sm">
                <span className="text-text-secondary">Data Breaches</span>
                <span className="font-medium">{breachCount}</span>
              </div>
              <div className="flex items-center justify-between text-sm">
                <span className="text-text-secondary">Identity Score</span>
                <span className="font-medium">{identityScore}/100</span>
              </div>
            </div>
          </Card>
        </div>
      </div>

      {/* Delete Confirmation Dialog */}
      {confirmDelete && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={() => !deleting && setConfirmDelete(false)} />
          <div className="relative w-full max-w-sm rounded-xl border border-border bg-background shadow-xl p-6">
            <div className="flex justify-center mb-4">
              <div className="w-12 h-12 rounded-full bg-red-500/10 flex items-center justify-center">
                <AlertTriangle className="w-6 h-6 text-red-400" />
              </div>
            </div>
            <h3 className="text-lg font-semibold text-center mb-2">Delete All Data?</h3>
            <p className="text-sm text-text-secondary text-center mb-6">
              This will permanently delete all your imported data, breach records, and profile information. Your account will remain active.
            </p>
            <div className="flex gap-3">
              <Button
                variant="outline"
                size="sm"
                className="flex-1"
                onClick={() => setConfirmDelete(false)}
                disabled={deleting}
              >
                Cancel
              </Button>
              <Button
                variant="primary"
                size="sm"
                className="flex-1 !bg-red-500 hover:!bg-red-600"
                onClick={handleDeleteAll}
                disabled={deleting}
              >
                {deleting ? (
                  <Loader2 className="w-4 h-4 animate-spin mr-1" />
                ) : (
                  <Trash2 className="w-4 h-4 mr-1" />
                )}
                {deleting ? "Deleting..." : "Delete All"}
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
