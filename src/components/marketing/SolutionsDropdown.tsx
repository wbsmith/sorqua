"use client";

import { useState, useRef, useEffect } from "react";
import Link from "next/link";
import { ChevronDown } from "lucide-react";

const solutions = [
  { label: "Investors", href: "/solutions/investors" },
  { label: "Enterprise", href: "/solutions/enterprise" },
  { label: "Small Business", href: "/solutions/small-business" },
  { label: "Personal", href: "/solutions/personal" },
];

export default function SolutionsDropdown({
  mobile = false,
  onNavigate,
}: {
  mobile?: boolean;
  onNavigate?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (mobile) return;
    function handleClick(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, [mobile]);

  if (mobile) {
    return (
      <div>
        <button
          className="flex items-center justify-between w-full text-text-secondary hover:text-foreground transition-colors py-2"
          onClick={() => setOpen(!open)}
        >
          Solutions
          <ChevronDown
            className={`w-4 h-4 transition-transform ${open ? "rotate-180" : ""}`}
          />
        </button>
        {open && (
          <div className="pl-4 space-y-1 pb-2">
            {solutions.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className="block text-text-secondary hover:text-foreground transition-colors py-1.5 text-sm"
                onClick={onNavigate}
              >
                {item.label}
              </Link>
            ))}
            <Link
              href="/solutions"
              className="block text-text-muted hover:text-text-secondary transition-colors py-1.5 text-sm"
              onClick={onNavigate}
            >
              View all →
            </Link>
          </div>
        )}
      </div>
    );
  }

  return (
    <div
      ref={ref}
      className="relative"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        className="flex items-center gap-1 text-sm text-text-secondary hover:text-foreground transition-colors"
        onClick={() => setOpen(!open)}
      >
        Solutions
        <ChevronDown
          className={`w-3.5 h-3.5 transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>
      {open && (
        <div className="absolute top-full left-0 pt-2 z-50">
          <div className="rounded-lg border border-border py-2 min-w-[180px] bg-[#0f172a]/95 backdrop-blur-xl">
            {solutions.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className="block px-4 py-2 text-sm text-text-secondary hover:text-foreground hover:bg-white/5 transition-colors"
              >
                {item.label}
              </Link>
            ))}
            <div className="border-t border-border mt-1 pt-1">
              <Link
                href="/solutions"
                className="block px-4 py-2 text-sm text-text-muted hover:text-text-secondary transition-colors"
              >
                View all →
              </Link>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
