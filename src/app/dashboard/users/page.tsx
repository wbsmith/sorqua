"use client";

import { useState, useEffect } from "react";
import {
  RefreshCw,
  Loader2,
  Users,
  Filter,
  Clock,
  KeyRound,
  Ban,
  CheckCircle,
  Trash2,
} from "lucide-react";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import Badge from "@/components/ui/Badge";

interface CognitoUser {
  sub: string;
  email: string;
  name: string;
  status: string;
  enabled: boolean;
  created: string;
}

const statusVariant: Record<string, "primary" | "secondary" | "warning" | "default" | "danger"> = {
  CONFIRMED: "secondary",
  UNCONFIRMED: "warning",
  FORCE_CHANGE_PASSWORD: "primary",
  RESET_REQUIRED: "primary",
  DISABLED: "danger",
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

const statusFilters = ["all", "confirmed", "unconfirmed", "disabled"] as const;

export default function UsersPage() {
  const [users, setUsers] = useState<CognitoUser[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeFilter, setActiveFilter] = useState<string>("all");
  const [actionLoading, setActionLoading] = useState<string | null>(null);

  const fetchUsers = async () => {
    setLoading(true);
    try {
      const res = await fetch("/api/users");
      const data = await res.json();
      setUsers(data.users || []);
    } catch {
      console.error("Failed to fetch users");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchUsers();
  }, []);

  const filteredUsers = users.filter((user) => {
    if (activeFilter === "all") return true;
    if (activeFilter === "confirmed") return user.status === "CONFIRMED" && user.enabled;
    if (activeFilter === "unconfirmed") return user.status !== "CONFIRMED";
    if (activeFilter === "disabled") return !user.enabled;
    return true;
  });

  const performAction = async (email: string, action: string) => {
    if (action === "delete") {
      if (!confirm(`Are you sure you want to delete ${email}? This cannot be undone.`)) {
        return;
      }
    }

    setActionLoading(`${email}-${action}`);
    try {
      const url = `/api/users/${encodeURIComponent(email)}`;
      const res =
        action === "delete"
          ? await fetch(url, { method: "DELETE" })
          : await fetch(url, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ action }),
            });

      if (!res.ok) {
        const data = await res.json();
        alert(data.error || "Action failed");
        return;
      }

      await fetchUsers();
    } catch {
      alert("Action failed");
    } finally {
      setActionLoading(null);
    }
  };

  const getDisplayStatus = (user: CognitoUser) => {
    if (!user.enabled) return "DISABLED";
    return user.status;
  };

  return (
    <div>
      <div className="flex items-center justify-between mb-8">
        <div>
          <h1 className="text-2xl font-bold">Users</h1>
          <p className="text-text-secondary">
            {filteredUsers.length} {filteredUsers.length === 1 ? "user" : "users"}
          </p>
        </div>
        <Button
          variant="outline"
          size="sm"
          onClick={fetchUsers}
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

      {/* User List */}
      <Card className="p-0 overflow-hidden">
        {loading ? (
          <div className="flex items-center justify-center py-20">
            <Loader2 className="w-6 h-6 animate-spin text-primary" />
          </div>
        ) : filteredUsers.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-20 text-text-muted">
            <Users className="w-12 h-12 mb-4" />
            <p className="text-lg font-medium">No users found</p>
            <p className="text-sm">Cognito user pool accounts will appear here</p>
          </div>
        ) : (
          <div className="divide-y divide-border">
            {filteredUsers.map((user) => {
              const displayStatus = getDisplayStatus(user);
              return (
                <div
                  key={user.sub}
                  className="px-6 py-4 hover:bg-surface/50 transition-colors"
                >
                  <div className="flex items-start justify-between gap-4">
                    <div className="flex items-start gap-4 min-w-0 flex-1">
                      <div className="w-10 h-10 rounded-full bg-primary/20 flex items-center justify-center text-primary-light text-sm font-medium shrink-0 mt-0.5">
                        {user.name?.charAt(0).toUpperCase() || "U"}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 mb-1">
                          <span className="text-sm font-medium truncate">
                            {user.name}
                          </span>
                          <Badge variant={statusVariant[displayStatus] || "default"}>
                            {displayStatus}
                          </Badge>
                        </div>
                        <p className="text-xs text-text-muted truncate">
                          {user.email}
                        </p>
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <div className="flex items-center gap-1 mr-4">
                        <Clock className="w-3 h-3 text-text-muted" />
                        <span className="text-xs text-text-muted whitespace-nowrap">
                          {timeAgo(user.created)}
                        </span>
                      </div>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => performAction(user.email, "reset-password")}
                        disabled={actionLoading !== null}
                        title="Reset Password"
                      >
                        {actionLoading === `${user.email}-reset-password` ? (
                          <Loader2 className="w-4 h-4 animate-spin" />
                        ) : (
                          <KeyRound className="w-4 h-4" />
                        )}
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() =>
                          performAction(user.email, user.enabled ? "disable" : "enable")
                        }
                        disabled={actionLoading !== null}
                        title={user.enabled ? "Disable User" : "Enable User"}
                      >
                        {actionLoading === `${user.email}-disable` ||
                        actionLoading === `${user.email}-enable` ? (
                          <Loader2 className="w-4 h-4 animate-spin" />
                        ) : user.enabled ? (
                          <Ban className="w-4 h-4" />
                        ) : (
                          <CheckCircle className="w-4 h-4" />
                        )}
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => performAction(user.email, "delete")}
                        disabled={actionLoading !== null}
                        title="Delete User"
                        className="text-red-400 hover:text-red-300"
                      >
                        {actionLoading === `${user.email}-delete` ? (
                          <Loader2 className="w-4 h-4 animate-spin" />
                        ) : (
                          <Trash2 className="w-4 h-4" />
                        )}
                      </Button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Card>
    </div>
  );
}
