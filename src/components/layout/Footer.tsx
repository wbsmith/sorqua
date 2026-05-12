import Link from "next/link";
import Image from "next/image";

const footerLinks = {
  Solutions: [
    { label: "Investors", href: "/solutions/investors" },
    { label: "Enterprise", href: "/solutions/enterprise" },
    { label: "Small Business", href: "/solutions/small-business" },
    { label: "Personal", href: "/solutions/personal" },
  ],
  Company: [
    { label: "About", href: "/about" },
    { label: "Contact", href: "/contact" },
  ],
  Legal: [
    { label: "Privacy Policy", href: "/privacy" },
    { label: "Terms of Service", href: "/terms" },
    { label: "Cookie Policy", href: "/cookies" },
  ],
};

export default function Footer() {
  return (
    <footer className="border-t border-border bg-surface-elevated">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
          {/* Brand */}
          <div className="col-span-2 md:col-span-1">
            <Link href="/" className="flex items-center gap-2 mb-4">
              <Image src="/sorqua-logo.svg" alt="sorqua" width={24} height={24} className="rounded-full" />
              <span className="text-lg font-semibold text-foreground">
                sor<span className="text-primary">qua</span>
              </span>
            </Link>
            <p className="text-sm text-text-muted max-w-xs">
              Tech enablement for the AI era.
            </p>
          </div>

          {/* Link columns */}
          {Object.entries(footerLinks).map(([title, links]) => (
            <div key={title}>
              <h3 className="text-sm font-semibold text-foreground mb-4">
                {title}
              </h3>
              <ul className="space-y-2">
                {links.map((link) => (
                  <li key={link.label}>
                    <Link
                      href={link.href}
                      className="text-sm text-text-muted hover:text-text-secondary transition-colors"
                    >
                      {link.label}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        <div className="mt-12 pt-8 border-t border-border flex flex-col sm:flex-row items-center justify-between gap-4">
          <p className="text-sm text-text-muted">
            &copy; {new Date().getFullYear()} sorqua. All rights reserved.
          </p>
          <div className="flex items-center gap-6">
            <Link href="/privacy" className="text-text-muted hover:text-text-secondary transition-colors text-sm">
              Privacy
            </Link>
            <Link href="/terms" className="text-text-muted hover:text-text-secondary transition-colors text-sm">
              Terms
            </Link>
          </div>
        </div>
      </div>
    </footer>
  );
}
