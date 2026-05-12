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
  title: "For Enterprises",
  description:
    "Comply with data regulations, enable secure data sharing, and unlock new revenue through consent-driven data operations.",
};

const features = [
  {
    icon: Scale,
    title: "Compliance Dashboard",
    description:
      "Stay ahead of GDPR, CCPA, HIPAA, and other regulations with automated compliance tracking, audit logs, and real-time reporting.",
  },
  {
    icon: TrendingUp,
    title: "Data Monetization",
    description:
      "Create new revenue streams by enabling consent-driven data sharing with partners. Users opt-in, you earn — transparently and ethically.",
  },
  {
    icon: Lock,
    title: "Secure Sharing",
    description:
      "Share data with partners through encrypted, auditable channels. Every transfer is logged, time-bound, and revocable.",
  },
  {
    icon: Fingerprint,
    title: "Identity Verification",
    description:
      "Verify user identities without storing sensitive documents. Zero-knowledge proofs ensure compliance without liability.",
  },
  {
    icon: BarChart3,
    title: "Analytics & Insights",
    description:
      "Understand your data landscape with comprehensive analytics. See how data flows, identify risks, and optimize operations.",
  },
  {
    icon: Building2,
    title: "Multi-Tenant Architecture",
    description:
      "Manage data for multiple departments, subsidiaries, or clients from a single platform with granular access controls.",
  },
];

const roi = [
  {
    metric: "60%",
    label: "reduction in compliance costs",
  },
  {
    metric: "3x",
    label: "faster data subject requests",
  },
  {
    metric: "99.9%",
    label: "uptime SLA guaranteed",
  },
  {
    metric: "24h",
    label: "average onboarding time",
  },
];

const benefits = [
  "Automated regulatory compliance (GDPR, CCPA, HIPAA)",
  "Consent-driven data monetization pipeline",
  "Enterprise-grade security and encryption",
  "Comprehensive audit logs for every data operation",
  "Dedicated support and onboarding",
  "Custom integrations and API access",
];

export default function EnterprisesPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full border border-border bg-surface/50 mb-8">
              <Building2 className="w-4 h-4 text-secondary" />
              <span className="text-sm text-text-secondary">
                For Enterprises & Government
              </span>
            </div>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Data governance,{" "}
              <span className="gradient-text-green">simplified</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-2xl mx-auto mb-10">
              Comply with regulations, enable secure data sharing, and unlock
              new value through consent-driven data operations — all from one
              platform.
            </p>
            <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
              <Link href="/contact">
                <Button variant="secondary" size="lg">
                  Contact Sales <ArrowRight className="w-5 h-5 ml-2" />
                </Button>
              </Link>
              <Link href="/pricing">
                <Button variant="outline" size="lg">
                  View Pricing
                </Button>
              </Link>
            </div>
          </div>
        </section>

        {/* ROI */}
        <FadeIn>
          <section className="py-16 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
                {roi.map((item) => (
                  <div key={item.label} className="text-center">
                    <div className="text-3xl sm:text-4xl font-bold gradient-text-green mb-2">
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
                    <feature.icon className="w-10 h-10 text-secondary mb-4" />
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
              <h2 className="text-3xl font-bold mb-4">
                Ready to transform your data operations?
              </h2>
              <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                Talk to our team to see how sorqua can help your organization
                comply, protect, and grow.
              </p>
              <Link href="/contact">
                <Button variant="secondary" size="lg">
                  Schedule a Demo <ArrowRight className="w-5 h-5 ml-2" />
                </Button>
              </Link>
            </div>
          </section>
        </FadeIn>
      </main>
      <Footer />
    </>
  );
}
