"use client";

import { useState } from "react";
import { Plus, X, FileText, ArrowUpDown } from "lucide-react";
import Card from "@/components/ui/Card";
import Badge from "@/components/ui/Badge";
import Button from "@/components/ui/Button";
import Input from "@/components/ui/Input";

const agreements = [
  {
    id: "AGR-001",
    partner: "HealthData Co.",
    type: "Data Sharing",
    dataCategories: ["Health Records", "Biometrics"],
    status: "active",
    created: "2025-01-15",
    expires: "2026-01-15",
  },
  {
    id: "AGR-002",
    partner: "AdTech Corp.",
    type: "Consent Grant",
    dataCategories: ["Browsing History", "Preferences"],
    status: "pending",
    created: "2025-02-01",
    expires: "2025-08-01",
  },
  {
    id: "AGR-003",
    partner: "BankSecure",
    type: "Identity Verification",
    dataCategories: ["Identity Documents", "Financial"],
    status: "active",
    created: "2024-11-20",
    expires: "2025-11-20",
  },
  {
    id: "AGR-004",
    partner: "SocialMedia Inc.",
    type: "Data Sharing",
    dataCategories: ["Profile Data", "Social Graph"],
    status: "expired",
    created: "2024-06-01",
    expires: "2025-01-01",
  },
  {
    id: "AGR-005",
    partner: "RetailCo",
    type: "Consent Grant",
    dataCategories: ["Purchase History", "Preferences"],
    status: "active",
    created: "2025-01-10",
    expires: "2026-01-10",
  },
];

const statusVariant: Record<string, "secondary" | "warning" | "danger" | "default"> = {
  active: "secondary",
  pending: "warning",
  expired: "danger",
};

export default function AgreementsPage() {
  const [showModal, setShowModal] = useState(false);

  return (
    <div>
      <div className="flex items-center justify-between mb-8">
        <div>
          <h1 className="text-2xl font-bold">Data Sharing Agreements</h1>
          <p className="text-text-secondary">
            Manage your data sharing agreements and consent grants
          </p>
        </div>
        <Button size="sm" onClick={() => setShowModal(true)}>
          <Plus className="w-4 h-4 mr-2" />
          New Agreement
        </Button>
      </div>

      {/* Stats row */}
      <div className="grid grid-cols-3 gap-6 mb-8">
        <Card className="text-center">
          <p className="text-2xl font-bold text-secondary">3</p>
          <p className="text-sm text-text-muted">Active</p>
        </Card>
        <Card className="text-center">
          <p className="text-2xl font-bold text-amber-400">1</p>
          <p className="text-sm text-text-muted">Pending</p>
        </Card>
        <Card className="text-center">
          <p className="text-2xl font-bold text-red-400">1</p>
          <p className="text-sm text-text-muted">Expired</p>
        </Card>
      </div>

      {/* Table */}
      <Card className="overflow-hidden p-0">
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-border">
                <th className="text-left text-xs font-medium text-text-muted uppercase tracking-wider px-6 py-4">
                  <span className="flex items-center gap-1 cursor-pointer hover:text-foreground">
                    Agreement <ArrowUpDown className="w-3 h-3" />
                  </span>
                </th>
                <th className="text-left text-xs font-medium text-text-muted uppercase tracking-wider px-6 py-4">
                  Partner
                </th>
                <th className="text-left text-xs font-medium text-text-muted uppercase tracking-wider px-6 py-4">
                  Data Categories
                </th>
                <th className="text-left text-xs font-medium text-text-muted uppercase tracking-wider px-6 py-4">
                  Status
                </th>
                <th className="text-left text-xs font-medium text-text-muted uppercase tracking-wider px-6 py-4">
                  Expires
                </th>
              </tr>
            </thead>
            <tbody>
              {agreements.map((agreement) => (
                <tr
                  key={agreement.id}
                  className="border-b border-border last:border-0 hover:bg-surface/50 transition-colors"
                >
                  <td className="px-6 py-4">
                    <div className="flex items-center gap-3">
                      <FileText className="w-5 h-5 text-text-muted" />
                      <div>
                        <p className="text-sm font-medium">{agreement.id}</p>
                        <p className="text-xs text-text-muted">{agreement.type}</p>
                      </div>
                    </div>
                  </td>
                  <td className="px-6 py-4 text-sm text-text-secondary">
                    {agreement.partner}
                  </td>
                  <td className="px-6 py-4">
                    <div className="flex gap-2 flex-wrap">
                      {agreement.dataCategories.map((cat) => (
                        <Badge key={cat} variant="default">
                          {cat}
                        </Badge>
                      ))}
                    </div>
                  </td>
                  <td className="px-6 py-4">
                    <Badge variant={statusVariant[agreement.status] || "default"}>
                      {agreement.status}
                    </Badge>
                  </td>
                  <td className="px-6 py-4 text-sm text-text-muted">
                    {agreement.expires}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* New Agreement Modal */}
      {showModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <div
            className="absolute inset-0 bg-black/60"
            onClick={() => setShowModal(false)}
          />
          <div className="relative w-full max-w-lg rounded-xl border border-border bg-surface-elevated p-8">
            <div className="flex items-center justify-between mb-6">
              <h2 className="text-xl font-bold">New Agreement</h2>
              <button
                onClick={() => setShowModal(false)}
                className="text-text-muted hover:text-foreground"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <form
              className="space-y-4"
              onSubmit={(e) => {
                e.preventDefault();
                setShowModal(false);
              }}
            >
              <Input label="Partner Organization" placeholder="e.g., PartnerCo" required />
              <div className="w-full">
                <label className="block text-sm font-medium text-text-secondary mb-2">
                  Agreement Type
                </label>
                <select className="w-full px-4 py-3 rounded-lg bg-background border border-border text-foreground focus:outline-none focus:border-primary focus:ring-1 focus:ring-primary transition-colors">
                  <option value="sharing">Data Sharing</option>
                  <option value="consent">Consent Grant</option>
                  <option value="verification">Identity Verification</option>
                </select>
              </div>
              <Input label="Data Categories" placeholder="e.g., Health Records, Financial" />
              <Input label="Expiration Date" type="date" />
              <div className="flex gap-3 pt-2">
                <Button
                  type="button"
                  variant="outline"
                  className="flex-1"
                  onClick={() => setShowModal(false)}
                >
                  Cancel
                </Button>
                <Button type="submit" className="flex-1">
                  Create Agreement
                </Button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
