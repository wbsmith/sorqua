"use client";

import { useState, useEffect, FormEvent } from "react";
import { useParams, useRouter } from "next/navigation";
import {
  ArrowLeft,
  Send,
  Loader2,
  Mail,
  User,
  Clock,
  Building,
  X,
  Trash2,
} from "lucide-react";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import Badge from "@/components/ui/Badge";

interface InquiryMessage {
  direction: "in" | "out";
  from: string;
  email?: string;
  to?: string;
  message: string;
  timestamp: string;
}

interface InquiryDetail {
  id: string;
  from: string;
  email: string;
  org: string;
  type: string;
  subject: string;
  status: string;
  created: string;
  updated: string;
  messages: InquiryMessage[];
}

const statusVariant: Record<string, "primary" | "secondary" | "warning" | "default" | "danger"> = {
  new: "primary",
  read: "default",
  replied: "secondary",
  closed: "warning",
};

export default function InquiryDetailPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [inquiry, setInquiry] = useState<InquiryDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [showReply, setShowReply] = useState(false);
  const [replyMessage, setReplyMessage] = useState("");
  const [replySending, setReplySending] = useState(false);
  const [statusUpdating, setStatusUpdating] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const handleDelete = async () => {
    if (!inquiry) return;
    const confirmed = window.confirm(
      `Delete this inquiry from ${inquiry.from} <${inquiry.email}>?\n\nSubject: ${inquiry.subject}\n\nThis permanently removes the inquiry, all its messages, and the original incoming email. It cannot be undone.`,
    );
    if (!confirmed) return;
    setDeleting(true);
    try {
      const res = await fetch(`/api/inquiries/${id}`, { method: "DELETE" });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        alert(`Delete failed: ${body.error || res.statusText}`);
        setDeleting(false);
        return;
      }
      router.push("/dashboard/inquiries");
    } catch (err) {
      console.error("Delete error:", err);
      alert("Delete failed");
      setDeleting(false);
    }
  };

  const fetchInquiry = async () => {
    setLoading(true);
    try {
      // Pull any new inbound replies out of the inbox first.
      await fetch("/api/inbox/ingest", { method: "POST" }).catch(() => {});

      const res = await fetch(`/api/inquiries/${id}`);
      if (!res.ok) throw new Error("Failed to load");
      const data = await res.json();
      setInquiry(data);
    } catch {
      console.error("Failed to fetch inquiry");
    } finally {
      setLoading(false);
    }
  };

  const handleReply = async (e: FormEvent) => {
    e.preventDefault();
    if (!replyMessage.trim()) return;
    setReplySending(true);
    try {
      const res = await fetch(`/api/inquiries/${id}/reply`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: replyMessage }),
      });
      if (res.ok) {
        setReplyMessage("");
        setShowReply(false);
        fetchInquiry(); // Refresh to show new message
      }
    } catch {
      console.error("Failed to send reply");
    } finally {
      setReplySending(false);
    }
  };

  const updateStatus = async (newStatus: string) => {
    setStatusUpdating(true);
    try {
      const res = await fetch(`/api/inquiries/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: newStatus }),
      });
      if (res.ok) {
        fetchInquiry();
      }
    } catch {
      console.error("Failed to update status");
    } finally {
      setStatusUpdating(false);
    }
  };

  useEffect(() => {
    if (id) fetchInquiry();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="w-6 h-6 animate-spin text-primary" />
      </div>
    );
  }

  if (!inquiry) {
    return (
      <div className="text-center py-20 text-text-muted">
        <p>Inquiry not found</p>
        <Button
          variant="outline"
          size="sm"
          className="mt-4"
          onClick={() => router.push("/dashboard/inquiries")}
        >
          Back to Inquiries
        </Button>
      </div>
    );
  }

  return (
    <div>
      {/* Header */}
      <div className="flex items-center justify-between mb-8">
        <div className="flex items-center gap-4">
          <button
            onClick={() => router.push("/dashboard/inquiries")}
            className="text-text-secondary hover:text-foreground transition-colors"
          >
            <ArrowLeft className="w-5 h-5" />
          </button>
          <div>
            <h1 className="text-2xl font-bold">{inquiry.subject}</h1>
            <p className="text-text-secondary">
              From {inquiry.from} &lt;{inquiry.email}&gt;
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant={statusVariant[inquiry.status] || "default"}>
            {inquiry.status}
          </Badge>
          {inquiry.status !== "closed" && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => updateStatus("closed")}
              disabled={statusUpdating}
            >
              <X className="w-4 h-4 mr-1" />
              Close
            </Button>
          )}
          <Button
            variant="outline"
            size="sm"
            onClick={handleDelete}
            disabled={deleting}
            className="!border-red-500/30 !text-red-400 hover:!bg-red-500/10"
          >
            {deleting ? (
              <Loader2 className="w-4 h-4 mr-1 animate-spin" />
            ) : (
              <Trash2 className="w-4 h-4 mr-1" />
            )}
            Delete
          </Button>
        </div>
      </div>

      {/* Inquiry info */}
      <Card className="mb-6">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
          <div className="flex items-center gap-2">
            <User className="w-4 h-4 text-text-muted" />
            <div>
              <p className="text-text-muted">From</p>
              <p className="font-medium">{inquiry.from}</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Mail className="w-4 h-4 text-text-muted" />
            <div>
              <p className="text-text-muted">Email</p>
              <p className="font-medium">{inquiry.email}</p>
            </div>
          </div>
          {inquiry.org && (
            <div className="flex items-center gap-2">
              <Building className="w-4 h-4 text-text-muted" />
              <div>
                <p className="text-text-muted">Organization</p>
                <p className="font-medium">{inquiry.org}</p>
              </div>
            </div>
          )}
          <div className="flex items-center gap-2">
            <Clock className="w-4 h-4 text-text-muted" />
            <div>
              <p className="text-text-muted">Received</p>
              <p className="font-medium">
                {new Date(inquiry.created).toLocaleDateString()}
              </p>
            </div>
          </div>
        </div>
      </Card>

      {/* Messages thread */}
      <div className="space-y-4 mb-6">
        {inquiry.messages.map((msg, i) => (
          <Card
            key={i}
            className={
              msg.direction === "out"
                ? "border-primary/20 ml-8"
                : "mr-8"
            }
          >
            <div className="flex items-start justify-between mb-3">
              <div className="flex items-center gap-2">
                <div
                  className={`p-1.5 rounded-lg ${
                    msg.direction === "out"
                      ? "bg-primary/10"
                      : "bg-surface"
                  }`}
                >
                  {msg.direction === "out" ? (
                    <Send className="w-3.5 h-3.5 text-primary" />
                  ) : (
                    <Mail className="w-3.5 h-3.5 text-text-muted" />
                  )}
                </div>
                <span className="text-sm font-medium">
                  {msg.direction === "out" ? "You" : msg.from}
                </span>
                {msg.direction === "out" && (
                  <span className="text-xs text-text-muted">
                    to {msg.to || inquiry.email}
                  </span>
                )}
              </div>
              <span className="text-xs text-text-muted">
                {new Date(msg.timestamp).toLocaleString()}
              </span>
            </div>
            <div className="text-sm text-text-secondary whitespace-pre-wrap">
              {msg.message}
            </div>
          </Card>
        ))}
      </div>

      {/* Reply section */}
      {!showReply ? (
        <Button onClick={() => setShowReply(true)}>
          <Send className="w-4 h-4 mr-2" />
          Reply
        </Button>
      ) : (
        <Card>
          <form onSubmit={handleReply} className="space-y-4">
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">
                Replying to
              </label>
              <p className="text-sm text-foreground">{inquiry.email}</p>
            </div>
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-2">
                Message
              </label>
              <textarea
                value={replyMessage}
                onChange={(e) => setReplyMessage(e.target.value)}
                rows={6}
                required
                placeholder="Write your reply..."
                className="w-full px-4 py-3 rounded-lg bg-surface-elevated border border-border text-foreground placeholder:text-text-muted focus:outline-none focus:border-primary focus:ring-1 focus:ring-primary transition-colors resize-none"
              />
            </div>
            <div className="flex gap-3">
              <Button type="submit" disabled={replySending}>
                {replySending ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Sending...
                  </>
                ) : (
                  <>
                    <Send className="w-4 h-4 mr-2" />
                    Send Reply
                  </>
                )}
              </Button>
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  setShowReply(false);
                  setReplyMessage("");
                }}
              >
                Cancel
              </Button>
            </div>
          </form>
        </Card>
      )}
    </div>
  );
}
