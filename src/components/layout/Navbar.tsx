"use client";

import { useState } from "react";
import Link from "next/link";
import Image from "next/image";
import { Menu, X } from "lucide-react";
import Button from "@/components/ui/Button";
import SolutionsDropdown from "@/components/marketing/SolutionsDropdown";

const navLinks = [
  { label: "About", href: "/about" },
  { label: "Research", href: "/research" },
  { label: "Contact", href: "/contact" },
];

export default function Navbar() {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 glass">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo */}
          <Link href="/" className="flex items-center gap-2">
            <Image src="/sorqua-logo.svg" alt="sorqua" width={44} height={44} className="rounded-full" />
            <span className="text-2xl font-semibold text-foreground">
              sor<span className="text-primary">qua</span>
            </span>
          </Link>

          {/* Desktop links */}
          <div className="hidden md:flex items-center gap-8">
            {navLinks.slice(0, 1).map((link) => (
              <Link
                key={link.href}
                href={link.href}
                className="text-sm text-text-secondary hover:text-foreground transition-colors"
              >
                {link.label}
              </Link>
            ))}
            <SolutionsDropdown />
            {navLinks.slice(1).map((link) => (
              <Link
                key={link.href}
                href={link.href}
                className="text-sm text-text-secondary hover:text-foreground transition-colors"
              >
                {link.label}
              </Link>
            ))}
          </div>

          {/* Desktop CTAs */}
          <div className="hidden md:flex items-center gap-3">
            <Link href="/login">
              <Button variant="ghost" size="sm">
                Login
              </Button>
            </Link>
            <Link href="/contact">
              <Button variant="primary" size="sm">
                Talk to Us
              </Button>
            </Link>
          </div>

          {/* Mobile menu button */}
          <button
            className="md:hidden text-text-secondary hover:text-foreground"
            onClick={() => setMobileOpen(!mobileOpen)}
          >
            {mobileOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}
          </button>
        </div>
      </div>

      {/* Mobile menu */}
      {mobileOpen && (
        <div className="md:hidden glass border-t border-border">
          <div className="px-4 py-4 space-y-3">
            <Link
              href="/about"
              className="block text-text-secondary hover:text-foreground transition-colors py-2"
              onClick={() => setMobileOpen(false)}
            >
              About
            </Link>
            <SolutionsDropdown mobile onNavigate={() => setMobileOpen(false)} />
            <Link
              href="/research"
              className="block text-text-secondary hover:text-foreground transition-colors py-2"
              onClick={() => setMobileOpen(false)}
            >
              Research
            </Link>
            <Link
              href="/contact"
              className="block text-text-secondary hover:text-foreground transition-colors py-2"
              onClick={() => setMobileOpen(false)}
            >
              Contact
            </Link>
            <div className="flex gap-3 pt-3 border-t border-border">
              <Link href="/login" className="flex-1">
                <Button variant="outline" size="sm" className="w-full">
                  Login
                </Button>
              </Link>
              <Link href="/contact" className="flex-1">
                <Button variant="primary" size="sm" className="w-full">
                  Talk to Us
                </Button>
              </Link>
            </div>
          </div>
        </div>
      )}
    </nav>
  );
}
