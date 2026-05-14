"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import {
  Mail,
  RefreshCw,
  Loader2,
  Inbox,
  Clock,
  Filter,
  Trash2,
} from "lucide-react";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import Badge from "@/components/ui/Badge";

interface Inquiry {
  id: string;
  from: string;
  email: string;
  org: string;
  type: string;
  subject: string;
  status: string;
  created: string;
  updated: string;
}

const statusVariant: Record<string, "primary" | "secondary" | "warning" | "default" | "danger"> = {
  new: "primary",
  read: "default",
  replied: "secondary",
  closed: "warning",
};

function timeAgo(dateStr: string) {
  const now = new Date();
  const date = new Date(dateStr);
  const diff = now.getTime() - date.getTime();
  const minutes = Math.floor(diff / 60000);
  if (minutes < 1) return "Just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days < 7) return `${days}d ago`;
  return date.toLocaleDateString();
}

const statusFilters = ["all", "new", "read", "replied", "closed"] as const;

export default function InquiriesPage() {
  const [inquiries, setInquiries] = useState<Inquiry[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeFilter, setActiveFilter] = useState<string>("all");
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleDelete = async (
    e: React.MouseEvent,
    inquiry: Inquiry,
  ) => {
    e.preventDefault();
    e.stopPropagation();
    const confirmed = window.confirm(
      `Delete the inquiry from ${inquiry.from} <${inquiry.email}>?\n\nSubject: ${inquiry.subject}\n\nThis permanently removes the inquiry, all its messages, and the original incoming email. It cannot be undone.`,
    );
    if (!confirmed) return;
    setDeletingId(inquiry.id);
    try {
      const res = await fetch(`/api/inquiries/${inquiry.id}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        alert(`Delete failed: ${body.error || res.statusText}`);
        return;
      }
      setInquiries((prev) => prev.filter((i) => i.id !== inquiry.id));
    } catch (err) {
      console.error("Delete error:", err);
      alert("Delete failed");
    } finally {
      setDeletingId(null);
    }
  };

  const fetchInquiries = async () => {
    setLoading(true);
    try {
      // Pull any new emails out of the inbox before listing inquiries.
      // Best-effort: failures here shouldn't block the list.
      await fetch("/api/inbox/ingest", { method: "POST" }).catch(() => {});

      const url =
        activeFilter === "all"
          ? "/api/inquiries"
          : `/api/inquiries?status=${activeFilter}`;
      const res = await fetch(url);
      const data = await res.json();
      setInquiries(data.inquiries || []);
    } catch {
      console.error("Failed to fetch inquiries");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchInquiries();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeFilter]);

  return (
    <div>
      <div className="flex items-center justify-between mb-8">
        <div>
          <h1 className="text-2xl font-bold">Inquiries</h1>
          <p className="text-text-secondary">
            {inquiries.length} {inquiries.length === 1 ? "inquiry" : "inquiries"}
          </p>
        </div>
        <Button
          variant="outline"
          size="sm"
          onClick={fetchInquiries}
          disabled={loading}
        >
          <RefreshCw
            className={`w-4 h-4 mr-2 ${loading ? "animate-spin" : ""}`}
          />
          Refresh
        </Button>
      </div>

      {/* Status filters */}
      <div className="flex items-center gap-2 mb-6">
        <Filter className="w-4 h-4 text-text-muted" />
        {statusFilters.map((filter) => (
          <button
            key={filter}
            onClick={() => setActiveFilter(filter)}
            className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
              activeFilter === filter
                ? "bg-primary/10 text-primary-light"
                : "text-text-secondary hover:text-foreground hover:bg-surface"
            }`}
          >
            {filter.charAt(0).toUpperCase() + filter.slice(1)}
          </button>
        ))}
      </div>

      {/* Inquiry List */}
      <Card className="p-0 overflow-hidden">
        {loading ? (
          <div className="flex items-center justify-center py-20">
            <Loader2 className="w-6 h-6 animate-spin text-primary" />
          </div>
        ) : inquiries.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-20 text-text-muted">
            <Inbox className="w-12 h-12 mb-4" />
            <p className="text-lg font-medium">No inquiries yet</p>
            <p className="text-sm">Contact form submissions will appear here</p>
          </div>
        ) : (
          <div className="divide-y divide-border">
            {inquiries.map((inquiry) => (
              <Link
                key={inquiry.id}
                href={`/dashboard/inquiries/${inquiry.id}`}
                className="block w-full text-left px-6 py-4 hover:bg-surface/50 transition-colors"
              >
                <div className="flex items-start justify-between gap-4">
                  <div className="flex items-start gap-4 min-w-0 flex-1">
                    <div className="p-2 rounded-lg bg-primary/10 shrink-0 mt-0.5">
                      <Mail className="w-4 h-4 text-primary" />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2 mb-1">
                        <span className="text-sm font-medium truncate">
                          {inquiry.from}
                        </span>
                        {inquiry.org && (
                          <span className="text-xs text-text-muted">
                            ({inquiry.org})
                          </span>
                        )}
                        <Badge variant={statusVariant[inquiry.status] || "default"}>
                          {inquiry.status}
                        </Badge>
                      </div>
                      <p className="text-sm font-medium text-foreground truncate mb-1">
                        {inquiry.subject}
                      </p>
                      <p className="text-xs text-text-muted truncate">
                        {inquiry.email}
                      </p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <Clock className="w-3 h-3 text-text-muted" />
                    <span className="text-xs text-text-muted whitespace-nowrap">
                      {timeAgo(inquiry.created)}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => handleDelete(e, inquiry)}
                      disabled={deletingId === inquiry.id}
                      title="Delete inquiry"
                      className="ml-1 p-1 rounded text-text-muted hover:text-red-400 hover:bg-red-500/10 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                    >
                      {deletingId === inquiry.id ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Trash2 className="w-3.5 h-3.5" />
                      )}
                    </button>
                  </div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
