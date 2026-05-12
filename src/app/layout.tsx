import type { Metadata } from "next";
import { Inter } from "next/font/google";
import Script from "next/script";
import { SessionProvider } from "next-auth/react";
import JsonLd from "@/components/seo/JsonLd";
import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
});

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "https://sorqua.com";
const CF_TOKEN = process.env.NEXT_PUBLIC_CF_BEACON;

const TITLE_DEFAULT =
  "sorqua — Find the value thread in your data, BI, and AI";
const DESCRIPTION =
  "Enterprise AI consulting that maps your data, BI, and AI spend to measurable outcomes. Open-weight models on infrastructure you own, privacy-enhancing tech where it counts, provable attribution end-to-end.";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: { default: TITLE_DEFAULT, template: "%s | sorqua" },
  description: DESCRIPTION,
  openGraph: {
    title: TITLE_DEFAULT,
    description: DESCRIPTION,
    url: SITE_URL,
    siteName: "sorqua",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: TITLE_DEFAULT,
    description: DESCRIPTION,
  },
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
      "max-snippet": -1,
      "max-image-preview": "large",
      "max-video-preview": -1,
    },
  },
};

const organizationSchema = {
  "@context": "https://schema.org",
  "@type": "Organization",
  name: "sorqua",
  url: SITE_URL,
  logo: `${SITE_URL}/sorqua-logo.svg`,
  description: DESCRIPTION,
  founder: {
    "@type": "Person",
    name: "W. Bryan Smith",
    url: "https://www.wbryansmith.org",
  },
  sameAs: ["https://www.wbryansmith.org"],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={`${inter.variable} antialiased font-sans`}>
        <SessionProvider>{children}</SessionProvider>
        <JsonLd data={organizationSchema} />
        {CF_TOKEN && (
          <Script
            id="cloudflare-analytics"
            strategy="afterInteractive"
            src="https://static.cloudflareinsights.com/beacon.min.js"
            data-cf-beacon={`{"token": "${CF_TOKEN}"}`}
          />
        )}
      </body>
    </html>
  );
}
