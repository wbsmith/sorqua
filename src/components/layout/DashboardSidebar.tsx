"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { signOut } from "next-auth/react";
import Image from "next/image";
import {
  LayoutDashboard,
  FileText,
  Fingerprint,
  MessageSquare,
  Mail,
  Settings,
  LogOut,
  Link2,
  Users,
} from "lucide-react";

const adminLinks = [
  { label: "Overview", href: "/dashboard", icon: LayoutDashboard },
  { label: "Inquiries", href: "/dashboard/inquiries", icon: Mail },
  { label: "Users", href: "/dashboard/users", icon: Users },
  { label: "Connections", href: "/dashboard/connections", icon: Link2 },
  { label: "Agreements", href: "/dashboard/agreements", icon: FileText },
  { label: "Identity", href: "/dashboard/identity", icon: Fingerprint },
  { label: "Settings", href: "#", icon: Settings },
];

const userLinks = [
  { label: "Overview", href: "/dashboard", icon: LayoutDashboard },
  { label: "Messages", href: "/dashboard/inquiries", icon: MessageSquare },
  { label: "Connections", href: "/dashboard/connections", icon: Link2 },
  { label: "Agreements", href: "/dashboard/agreements", icon: FileText },
  { label: "Identity", href: "/dashboard/identity", icon: Fingerprint },
  { label: "Settings", href: "#", icon: Settings },
];

interface DashboardSidebarProps {
  user: { name: string; email: string; role: string };
}

export default function DashboardSidebar({ user }: DashboardSidebarProps) {
  const pathname = usePathname();
  const links = user.role === "admin" ? adminLinks : userLinks;

  return (
    <aside className="w-64 min-h-screen bg-surface-elevated border-r border-border flex flex-col">
      {/* Logo */}
      <div className="p-6 border-b border-border">
        <Link href="/" className="flex items-center gap-2">
          <Image src="/sorqua-logo.svg" alt="sorqua" width={24} height={24} className="rounded-full" />
          <span className="text-lg font-semibold text-foreground">
            user<span className="text-primary">data</span>
          </span>
        </Link>
      </div>

      {/* Navigation */}
      <nav className="flex-1 p-4 space-y-1">
        {links.map((link) => {
          const isActive =
            link.href === "/dashboard"
              ? pathname === "/dashboard"
              : pathname.startsWith(link.href);
          return (
            <Link
              key={link.label}
              href={link.href}
              className={`flex items-center gap-3 px-4 py-3 rounded-lg text-sm font-medium transition-colors ${
                isActive
                  ? "bg-primary/10 text-primary-light"
                  : "text-text-secondary hover:text-foreground hover:bg-surface"
              }`}
            >
              <link.icon className="w-5 h-5" />
              {link.label}
            </Link>
          );
        })}
      </nav>

      {/* User section */}
      <div className="p-4 border-t border-border">
        <div className="flex items-center gap-3 px-4 py-3">
          <div className="w-8 h-8 rounded-full bg-primary/20 flex items-center justify-center text-primary-light text-sm font-medium">
            {user.name?.charAt(0).toUpperCase() || "U"}
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-sm font-medium text-foreground truncate">
              {user.name}
            </p>
            <p className="text-xs text-text-muted truncate">{user.email}</p>
          </div>
          <button
            onClick={() => signOut({ callbackUrl: "/" })}
            className="text-text-muted hover:text-foreground transition-colors"
            title="Sign out"
          >
            <LogOut className="w-4 h-4" />
          </button>
        </div>
      </div>
    </aside>
  );
}
