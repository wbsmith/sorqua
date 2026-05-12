"use client";

import { Bell, Search } from "lucide-react";

interface DashboardTopBarProps {
  user: { name: string; email: string; role: string };
}

export default function DashboardTopBar({ user }: DashboardTopBarProps) {
  return (
    <header className="h-16 border-b border-border bg-surface-elevated flex items-center justify-between px-6">
      <div className="relative">
        <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-text-muted" />
        <input
          type="text"
          placeholder="Search..."
          className="pl-10 pr-4 py-2 rounded-lg bg-background border border-border text-sm text-foreground placeholder:text-text-muted focus:outline-none focus:border-primary w-64"
        />
      </div>
      <div className="flex items-center gap-4">
        <button className="relative text-text-secondary hover:text-foreground transition-colors">
          <Bell className="w-5 h-5" />
          <span className="absolute -top-1 -right-1 w-2 h-2 rounded-full bg-primary" />
        </button>
        <div className="w-8 h-8 rounded-full bg-primary/20 flex items-center justify-center text-primary-light text-sm font-medium">
          {user.name?.charAt(0).toUpperCase() || "U"}
        </div>
      </div>
    </header>
  );
}
