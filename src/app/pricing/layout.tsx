import type { Metadata } from "next";
import JsonLd from "@/components/seo/JsonLd";

const TITLE = "Pricing";
const DESCRIPTION =
  "Pricing for individuals and enterprises. Free and Pro plans for personal data protection. Starter, Business, and Enterprise plans for organizations.";

export const metadata: Metadata = {
  title: TITLE,
  description: DESCRIPTION,
  alternates: { canonical: "/pricing" },
  openGraph: { title: TITLE, description: DESCRIPTION, type: "website" },
};

const faqSchema = {
  "@context": "https://schema.org",
  "@type": "FAQPage",
  mainEntity: [
    {
      "@type": "Question",
      name: "Can I switch plans at any time?",
      acceptedAnswer: {
        "@type": "Answer",
        text: "Yes, you can upgrade or downgrade your plan at any time. Changes take effect at the start of your next billing cycle.",
      },
    },
    {
      "@type": "Question",
      name: "Is there a free trial for paid plans?",
      acceptedAnswer: {
        "@type": "Answer",
        text: "Yes, all paid plans come with a 14-day free trial. No credit card required to start.",
      },
    },
    {
      "@type": "Question",
      name: "What payment methods do you accept?",
      acceptedAnswer: {
        "@type": "Answer",
        text: "We accept all major credit cards, ACH transfers, and wire transfers for enterprise plans.",
      },
    },
    {
      "@type": "Question",
      name: "Do you offer discounts for nonprofits?",
      acceptedAnswer: {
        "@type": "Answer",
        text: "Yes, we offer 50% discounts for qualified nonprofit organizations. Contact us for details.",
      },
    },
    {
      "@type": "Question",
      name: "What happens to my data if I cancel?",
      acceptedAnswer: {
        "@type": "Answer",
        text: "Your data remains yours. Upon cancellation, you can export all your data. We delete it from our servers within 30 days.",
      },
    },
  ],
};

export default function PricingLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <>
      {children}
      <JsonLd data={faqSchema} />
    </>
  );
}
