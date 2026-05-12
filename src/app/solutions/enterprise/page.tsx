import type { Metadata } from "next";
import Link from "next/link";
import {
  Building2,
  Scale,
  TrendingUp,
  Lock,
  Fingerprint,
  BarChart3,
  ArrowRight,
  CheckCircle2,
} from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "Solutions for Enterprise",
  description:
    "Data management and data asset valuation to maximize the value of your AI spend.",
};

const features = [
  {
    icon: BarChart3,
    title: "Data Maturity Assessment",
    description:
      "Comprehensive diagnostic of your data infrastructure — quality, governance, integration, and AI readiness. Know exactly where you stand and what to fix first.",
  },
  {
    icon: TrendingUp,
    title: "AI Spend Optimization",
    description:
      "Map your AI investments to measurable outcomes. Identify which initiatives are delivering ROI and which are burning budget on poor data foundations.",
  },
  {
    icon: Scale,
    title: "Data Asset Valuation",
    description:
      "Framework for valuing your data assets — what you have, what it's worth, and how to maximize its contribution to AI-driven decision making.",
  },
  {
    icon: Lock,
    title: "Secure Data Operations",
    description:
      "Enterprise-grade security with encrypted, auditable data channels. Every transfer logged, time-bound, and revocable. GDPR, CCPA, HIPAA compliant.",
  },
  {
    icon: Fingerprint,
    title: "Identity & Access Governance",
    description:
      "Verify identities and manage access without storing sensitive documents. Zero-knowledge proofs ensure compliance without liability.",
  },
  {
    icon: Building2,
    title: "Multi-Tenant Architecture",
    description:
      "Manage data for multiple departments, subsidiaries, or clients from a single platform with granular access controls.",
  },
];

const roi = [
  { metric: "60%", label: "reduction in compliance costs" },
  { metric: "3x", label: "faster data subject requests" },
  { metric: "99.9%", label: "uptime SLA guaranteed" },
  { metric: "24h", label: "average onboarding time" },
];

const benefits = [
  "Data maturity diagnostic with actionable roadmap",
  "AI spend analysis with ROI mapping",
  "Data asset valuation framework",
  "Automated regulatory compliance (GDPR, CCPA, HIPAA)",
  "Comprehensive audit logs for every data operation",
  "Custom integrations and API access",
];

export default function EnterprisePage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              Enterprise
            </h2>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Maximize the value of your{" "}
              <span className="gradient-text">AI spend.</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-3xl mx-auto mb-10">
              Data management and data asset valuation that turns your AI
              budget from a cost center into a compounding advantage. Know
              what your data is worth, fix what&apos;s broken, and get real
              ROI from every dollar spent on AI.
            </p>
            <Link href="/contact?audience=enterprise">
              <Button size="lg">
                Schedule a Consultation <ArrowRight className="w-5 h-5 ml-2" />
              </Button>
            </Link>
          </div>
        </section>

        {/* ROI */}
        <FadeIn>
          <section className="py-16 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
                {roi.map((item) => (
                  <div key={item.label} className="text-center">
                    <div className="text-3xl sm:text-4xl font-bold gradient-text mb-2">
                      {item.metric}
                    </div>
                    <p className="text-sm text-text-muted">{item.label}</p>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Features */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-7xl mx-auto">
              <h2 className="text-3xl font-bold mb-12 text-center">
                Enterprise-grade data operations
              </h2>
              <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-8">
                {features.map((feature) => (
                  <Card key={feature.title} glow>
                    <feature.icon className="w-10 h-10 text-primary mb-4" />
                    <h3 className="text-lg font-semibold mb-2">{feature.title}</h3>
                    <p className="text-text-secondary text-sm">
                      {feature.description}
                    </p>
                  </Card>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Benefits */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-4xl mx-auto">
              <h2 className="text-3xl font-bold mb-12 text-center">
                Why enterprises choose sorqua
              </h2>
              <div className="grid sm:grid-cols-2 gap-4">
                {benefits.map((benefit) => (
                  <div
                    key={benefit}
                    className="flex items-start gap-3 p-4 rounded-lg border border-border bg-surface/30"
                  >
                    <CheckCircle2 className="w-5 h-5 text-secondary shrink-0 mt-0.5" />
                    <span className="text-text-secondary">{benefit}</span>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* CTA */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-4xl mx-auto text-center">
              <div className="rounded-2xl border border-border bg-gradient-to-b from-primary/5 to-transparent p-12">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  Let&apos;s assess your data maturity.
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  30-minute call. We&apos;ll walk through the diagnostic and
                  show you where AI can deliver the most value for your
                  organization.
                </p>
                <Link href="/contact?audience=enterprise">
                  <Button size="lg">
                    Schedule a Consultation{" "}
                    <ArrowRight className="w-5 h-5 ml-2" />
                  </Button>
                </Link>
              </div>
            </div>
          </section>
        </FadeIn>
      </main>
      <Footer />
    </>
  );
}
