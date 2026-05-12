import type { Metadata } from "next";

const TITLE = "Contact";
const DESCRIPTION =
  "Get in touch with sorqua. 30-minute scoping call, no pitch deck — an honest conversation about where your data and AI spend can deliver more.";

export const metadata: Metadata = {
  title: TITLE,
  description: DESCRIPTION,
  alternates: { canonical: "/contact" },
  openGraph: { title: TITLE, description: DESCRIPTION, type: "website" },
};

export default function ContactLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return <>{children}</>;
}
