"use client";

import { useState, useEffect } from "react";
import { useSession } from "next-auth/react";
import Link from "next/link";
import {
  Database,
  FileText,
  Fingerprint,
  Shield,
  Plus,
  ArrowRight,
  Mail,
  Loader2,
  AlertTriangle,
  Link2,
} from "lucide-react";
import Card from "@/components/ui/Card";
import Badge from "@/components/ui/Badge";
import Button from "@/components/ui/Button";

interface InquiryStats {
  total: number;
  new: number;
  read: number;
  replied: number;
}

interface InventoryStats {
  breachCount: number;
  connectionCount: number;
  profileCount: number;
}

interface BreachItem {
  title: string;
  breachDate: string;
  dataClasses: string[];
  domain: string;
}

const statusVariant: Record<string, "secondary" | "warning" | "primary" | "default"> = {
  completed: "secondary",
  pending: "warning",
  active: "primary",
  warning: "warning",
};

export default function DashboardOverview() {
  const { data: session } = useSession();
  const isAdmin = session?.user?.role === "admin";
  const [inquiryStats, setInquiryStats] = useState<InquiryStats | null>(null);
  const [inventoryStats, setInventoryStats] = useState<InventoryStats | null>(null);
  const [breaches, setBreaches] = useState<BreachItem[]>([]);
  const [loadingStats, setLoadingStats] = useState(false);
  const [loadingInventory, setLoadingInventory] = useState(false);

  useEffect(() => {
    if (isAdmin) {
      setLoadingStats(true);
      fetch("/api/inquiries")
        .then((res) => res.json())
        .then((data) => {
          const inquiries = data.inquiries || [];
          setInquiryStats({
            total: inquiries.length,
            new: inquiries.filter((i: { status: string }) => i.status === "new").length,
            read: inquiries.filter((i: { status: string }) => i.status === "read").length,
            replied: inquiries.filter((i: { status: string }) => i.status === "replied").length,
          });
        })
        .catch(() => {})
        .finally(() => setLoadingStats(false));
    }
  }, [isAdmin]);

  useEffect(() => {
    setLoadingInventory(true);
    fetch("/api/data-inventory")
      .then((res) => res.json())
      .then((data) => {
        setInventoryStats(data.stats || { breachCount: 0, connectionCount: 0, profileCount: 0 });
        setBreaches((data.breaches || []).slice(0, 5));
      })
      .catch(() => {})
      .finally(() => setLoadingInventory(false));
  }, []);

  return (
    <div>
      <div className="flex items-center justify-between mb-8">
        <div>
          <h1 className="text-2xl font-bold">Dashboard</h1>
          <p className="text-text-secondary">
            Welcome back{session?.user?.name ? `, ${session.user.name}` : ""}. Here&apos;s your overview.
          </p>
        </div>
        <div className="flex gap-3">
          {isAdmin ? (
            <Link href="/dashboard/inquiries">
              <Button size="sm">
                <Mail className="w-4 h-4 mr-2" />
                View Inquiries
              </Button>
            </Link>
          ) : (
            <>
              <Link href="/dashboard/connections">
                <Button variant="outline" size="sm">
                  <Link2 className="w-4 h-4 mr-2" />
                  Connections
                </Button>
              </Link>
              <Link href="/dashboard/identity">
                <Button size="sm">
                  <Fingerprint className="w-4 h-4 mr-2" />
                  Identity
                </Button>
              </Link>
            </>
          )}
        </div>
      </div>

      {/* Admin inquiry stats */}
      {isAdmin && (
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
          {loadingStats ? (
            <Card className="col-span-full flex items-center justify-center py-8">
              <Loader2 className="w-5 h-5 animate-spin text-primary" />
            </Card>
          ) : inquiryStats ? (
            <>
              <Card>
                <div className="flex items-start justify-between">
                  <div>
                    <p className="text-sm text-text-muted">Total Inquiries</p>
                    <p className="text-2xl font-bold mt-1">{inquiryStats.total}</p>
                  </div>
                  <div className="p-2 rounded-lg bg-primary/10">
                    <Mail className="w-5 h-5 text-primary" />
                  </div>
                </div>
              </Card>
              <Card>
                <div className="flex items-start justify-between">
                  <div>
                    <p className="text-sm text-text-muted">New</p>
                    <p className="text-2xl font-bold mt-1">{inquiryStats.new}</p>
                  </div>
                  <div className="p-2 rounded-lg bg-primary/10">
                    <Badge variant="primary">{inquiryStats.new}</Badge>
                  </div>
                </div>
              </Card>
              <Card>
                <div className="flex items-start justify-between">
                  <div>
                    <p className="text-sm text-text-muted">Read</p>
                    <p className="text-2xl font-bold mt-1">{inquiryStats.read}</p>
                  </div>
                  <div className="p-2 rounded-lg bg-surface">
                    <Badge variant="default">{inquiryStats.read}</Badge>
                  </div>
                </div>
              </Card>
              <Card>
                <div className="flex items-start justify-between">
                  <div>
                    <p className="text-sm text-text-muted">Replied</p>
                    <p className="text-2xl font-bold mt-1">{inquiryStats.replied}</p>
                  </div>
                  <div className="p-2 rounded-lg bg-secondary/10">
                    <Badge variant="secondary">{inquiryStats.replied}</Badge>
                  </div>
                </div>
              </Card>
            </>
          ) : null}
        </div>
      )}

      {/* Data Inventory Stats */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
        {loadingInventory ? (
          <Card className="col-span-full flex items-center justify-center py-8">
            <Loader2 className="w-5 h-5 animate-spin text-primary" />
          </Card>
        ) : inventoryStats ? (
          <>
            <Card>
              <div className="flex items-start justify-between">
                <div>
                  <p className="text-sm text-text-muted">Data Breaches</p>
                  <p className="text-2xl font-bold mt-1">{inventoryStats.breachCount}</p>
                </div>
                <div className="p-2 rounded-lg bg-amber-500/10">
                  <AlertTriangle className="w-5 h-5 text-amber-400" />
                </div>
              </div>
            </Card>
            <Card>
              <div className="flex items-start justify-between">
                <div>
                  <p className="text-sm text-text-muted">Connected Services</p>
                  <p className="text-2xl font-bold mt-1">{inventoryStats.connectionCount}</p>
                </div>
                <div className="p-2 rounded-lg bg-primary/10">
                  <Link2 className="w-5 h-5 text-primary" />
                </div>
              </div>
            </Card>
            <Card>
              <div className="flex items-start justify-between">
                <div>
                  <p className="text-sm text-text-muted">Profiles Found</p>
                  <p className="text-2xl font-bold mt-1">{inventoryStats.profileCount}</p>
                </div>
                <div className="p-2 rounded-lg bg-primary/10">
                  <Database className="w-5 h-5 text-primary" />
                </div>
              </div>
            </Card>
            <Card>
              <div className="flex items-start justify-between">
                <div>
                  <p className="text-sm text-text-muted">Privacy Score</p>
                  <p className="text-2xl font-bold mt-1">
                    {inventoryStats.breachCount === 0 ? "100" : Math.max(0, 100 - inventoryStats.breachCount * 5)}/100
                  </p>
                </div>
                <div className="p-2 rounded-lg bg-secondary/10">
                  <Shield className="w-5 h-5 text-secondary" />
                </div>
              </div>
            </Card>
          </>
        ) : null}
      </div>

      {/* Recent Breaches */}
      <Card>
        <div className="flex items-center justify-between mb-6">
          <h2 className="text-lg font-semibold">Recent Breaches</h2>
          <Link href="/dashboard/identity" className="text-sm text-primary hover:text-primary-light flex items-center gap-1">
            View All <ArrowRight className="w-3 h-3" />
          </Link>
        </div>
        {breaches.length === 0 ? (
          <p className="text-text-muted text-sm py-4">
            No breaches found. Run a breach check from the{" "}
            <Link href="/dashboard/connections" className="text-primary hover:text-primary-light">
              connections page
            </Link>
            .
          </p>
        ) : (
          <div className="space-y-4">
            {breaches.map((breach, i) => (
              <div
                key={i}
                className="flex items-center justify-between py-3 border-b border-border last:border-0"
              >
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium truncate">{breach.title}</p>
                  <p className="text-xs text-text-muted">
                    {breach.domain || "Unknown"} &middot; {breach.breachDate}
                  </p>
                </div>
                <div className="flex items-center gap-4 ml-4">
                  <Badge variant={statusVariant["warning"]}>
                    {(breach.dataClasses || []).length} data types
                  </Badge>
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
