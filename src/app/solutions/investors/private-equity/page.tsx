import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, Target, Zap, Layers, Lock, BarChart3, Repeat } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "Solutions for Private Equity",
  description:
    "Standardize operational efficiency across your portfolio with secure, private, proprietary AI implementations.",
};

export default function PrivateEquityPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              Private Equity
            </h2>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Standardize operational efficiency across your{" "}
              <span className="gradient-text">entire portfolio.</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-3xl mx-auto mb-10">
              Customized AI and data implementations — secure, private, and
              proprietary to your firm. On your portcos&apos; infrastructure,
              with models they control, building capability they keep.
            </p>
            <Link href="/contact?audience=private-equity">
              <Button size="lg">
                Schedule a Consultation <ArrowRight className="w-5 h-5 ml-2" />
              </Button>
            </Link>
          </div>
        </section>

        {/* Pain points */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  The <span className="gradient-text">standardization</span>{" "}
                  problem
                </h2>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                {[
                  {
                    icon: Layers,
                    title: "Every portco on a different stack",
                    description:
                      "Five portfolio companies, five ERP systems, five reporting formats, five ways of doing everything. No shared infrastructure, no cross-portfolio leverage, no economies of scale.",
                  },
                  {
                    icon: Repeat,
                    title: "No shared operational playbooks",
                    description:
                      "Best practices discovered at one portco stay there. There's no mechanism to standardize what works and deploy it across the portfolio — every company reinvents the wheel.",
                  },
                  {
                    icon: BarChart3,
                    title: "Value creation plans lack tech",
                    description:
                      "Your value creation playbook covers pricing, sales, and cost structure. But tech enablement — the lever that compounds all the others — is either missing or delegated to expensive consultants.",
                  },
                ].map((item) => (
                  <Card key={item.title} glow>
                    <item.icon className="w-10 h-10 text-text-muted mb-4" />
                    <h3 className="text-xl font-semibold mb-2">{item.title}</h3>
                    <p className="text-text-secondary">{item.description}</p>
                  </Card>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* How we help */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  How we <span className="gradient-text">help</span>
                </h2>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                {[
                  {
                    step: "01",
                    icon: Target,
                    title: "Operational efficiency baseline",
                    description:
                      "Standardized assessment across your portfolio: where are the common inefficiencies, which processes can be automated, and what does the cost structure look like company by company.",
                  },
                  {
                    step: "02",
                    icon: Lock,
                    title: "Secure, proprietary implementation",
                    description:
                      "Open-weight models deployed on each portco's own infrastructure. Your data never leaves your environment. Your implementations are proprietary to your firm — not shared with the vendor's other clients.",
                  },
                  {
                    step: "03",
                    icon: Zap,
                    title: "Standardization that compounds",
                    description:
                      "Patterns that work at one portco become reusable playbooks for the next. Shared tooling, common data standards, and a platform approach that makes each subsequent engagement faster and cheaper.",
                  },
                ].map((item) => (
                  <div key={item.step} className="text-center">
                    <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-primary/10 text-primary mb-6">
                      <item.icon className="w-7 h-7" />
                    </div>
                    <div className="text-sm font-mono text-primary mb-2">
                      STEP {item.step}
                    </div>
                    <h3 className="text-xl font-semibold mb-2">{item.title}</h3>
                    <p className="text-text-secondary">{item.description}</p>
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
                  Let&apos;s talk about your portfolio.
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  30-minute call. We&apos;ll walk through the operational
                  efficiency baseline and what standardization looks like for
                  your specific portfolio.
                </p>
                <Link href="/contact?audience=private-equity">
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
