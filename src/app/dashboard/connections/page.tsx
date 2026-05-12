"use client";

import { useState, useEffect, useCallback } from "react";
import {
  Link2,
  Loader2,
  CheckCircle2,
  XCircle,
  Upload,
  Trash2,
  AlertTriangle,
} from "lucide-react";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import Badge from "@/components/ui/Badge";
import ImportModal from "@/components/import/ImportModal";

const PROVIDERS = [
  { id: "google" as const, label: "Google", color: "#4285F4", description: "Email, profile, contacts" },
  { id: "meta" as const, label: "Meta", color: "#1877F2", description: "Profile, friends, activity" },
  { id: "microsoft" as const, label: "Microsoft", color: "#00A4EF", description: "Email, profile, documents" },
  { id: "amazon" as const, label: "Amazon", color: "#FF9900", description: "Profile, orders, addresses" },
  { id: "tiktok" as const, label: "TikTok", color: "#000000", description: "Profile, videos, stats" },
];

interface Connection {
  provider: string;
  status: string;
  connectedAt: string;
  lastSyncAt: string;
  connectionType?: string;
}

export default function ConnectionsPage() {
  const [connections, setConnections] = useState<Connection[]>([]);
  const [loading, setLoading] = useState(true);
  const [importProvider, setImportProvider] = useState<typeof PROVIDERS[number] | null>(null);
  const [disconnecting, setDisconnecting] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const fetchConnections = useCallback(async () => {
    try {
      const res = await fetch("/api/connections");
      const data = await res.json();
      setConnections(data.connections || []);
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchConnections();
  }, [fetchConnections]);

  const handleDisconnect = async (provider: string) => {
    setDisconnecting(provider);
    try {
      await fetch(`/api/connections/${provider}`, { method: "DELETE" });
      await fetchConnections();
      setMessage(`Disconnected ${provider}.`);
    } catch {
      setMessage(`Failed to disconnect ${provider}.`);
    } finally {
      setDisconnecting(null);
    }
  };

  const handleImportComplete = () => {
    fetchConnections();
    setMessage(`Data imported successfully!`);
  };

  const getConnection = (providerId: string) =>
    connections.find((c) => c.provider === providerId);

  return (
    <div>
      <div className="flex items-center justify-between mb-8">
        <div>
          <h1 className="text-2xl font-bold">Connections</h1>
          <p className="text-text-secondary">
            Import your data from connected services
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link2 className="w-5 h-5 text-primary" />
          <span className="text-sm text-text-secondary">
            {connections.filter((c) => c.status === "connected").length} connected
          </span>
        </div>
      </div>

      {message && (
        <div className="mb-6 p-4 rounded-lg border border-border bg-surface-elevated flex items-center gap-3">
          {message.includes("error") || message.includes("Failed") ? (
            <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0" />
          ) : (
            <CheckCircle2 className="w-5 h-5 text-secondary shrink-0" />
          )}
          <p className="text-sm">{message}</p>
          <button
            onClick={() => setMessage(null)}
            className="ml-auto text-text-muted hover:text-foreground"
          >
            <XCircle className="w-4 h-4" />
          </button>
        </div>
      )}

      {loading ? (
        <Card className="flex items-center justify-center py-12">
          <Loader2 className="w-6 h-6 animate-spin text-primary" />
        </Card>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {PROVIDERS.map((p) => {
            const conn = getConnection(p.id);
            const isConnected = conn?.status === "connected";

            return (
              <Card key={p.id} className="flex flex-col">
                <div className="flex items-start gap-3 mb-4">
                  <div
                    className="w-12 h-12 rounded-lg flex items-center justify-center text-white font-bold text-lg shrink-0"
                    style={{ backgroundColor: p.color }}
                  >
                    {p.label[0]}
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <h3 className="font-semibold">{p.label}</h3>
                      {isConnected ? (
                        <Badge variant="secondary">Imported</Badge>
                      ) : (
                        <Badge variant="default">Not imported</Badge>
                      )}
                    </div>
                    <p className="text-xs text-text-muted mt-1">{p.description}</p>
                  </div>
                </div>

                {isConnected && conn && (
                  <div className="text-xs text-text-muted space-y-1 mb-4">
                    <p>Imported: {new Date(conn.connectedAt).toLocaleDateString()}</p>
                    <p>Last updated: {new Date(conn.lastSyncAt).toLocaleDateString()}</p>
                  </div>
                )}

                <div className="mt-auto flex gap-2">
                  {isConnected ? (
                    <>
                      <Button
                        variant="outline"
                        size="sm"
                        className="flex-1"
                        onClick={() => setImportProvider(p)}
                      >
                        <Upload className="w-4 h-4 mr-1" />
                        Re-import
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => handleDisconnect(p.id)}
                        disabled={disconnecting === p.id}
                        title="Remove"
                      >
                        {disconnecting === p.id ? (
                          <Loader2 className="w-4 h-4 animate-spin" />
                        ) : (
                          <Trash2 className="w-4 h-4 text-red-400" />
                        )}
                      </Button>
                    </>
                  ) : (
                    <Button
                      size="sm"
                      className="w-full"
                      onClick={() => setImportProvider(p)}
                    >
                      <Upload className="w-4 h-4 mr-2" />
                      Import Data
                    </Button>
                  )}
                </div>
              </Card>
            );
          })}
        </div>
      )}

      {importProvider && (
        <ImportModal
          provider={importProvider.id}
          providerLabel={importProvider.label}
          providerColor={importProvider.color}
          onClose={() => setImportProvider(null)}
          onComplete={handleImportComplete}
        />
      )}
    </div>
  );
}
