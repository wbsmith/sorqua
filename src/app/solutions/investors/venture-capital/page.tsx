import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, Eye, Target, Zap, AlertTriangle, Layers, TrendingUp } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "Solutions for Venture Capital",
  description:
    "Assess your portfolio for AI disruption risk and margin management through internal AI tooling.",
};

export default function VentureCapitalPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              Venture Capital
            </h2>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Assess your portfolio&apos;s{" "}
              <span className="gradient-text">AI readiness</span> before
              disruption finds it.
            </h1>
            <p className="text-xl text-text-secondary max-w-3xl mx-auto mb-10">
              Your portfolio companies face AI-driven disruption whether
              they&apos;re ready or not. We help you identify which ones are
              exposed, which ones can leverage AI for margin improvement, and
              where to intervene first.
            </p>
            <Link href="/contact?audience=venture-capital">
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
                  The <span className="gradient-text">visibility</span> problem
                </h2>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                {[
                  {
                    icon: Eye,
                    title: "No tech maturity baseline",
                    description:
                      "You know your portcos' financials inside out. But you have no standardized view of their tech maturity — who has real data infrastructure and who is running on spreadsheets and duct tape.",
                  },
                  {
                    icon: AlertTriangle,
                    title: "AI disruption risk is uneven",
                    description:
                      "Some portfolio companies are in sectors where AI competitors are already shipping. Others have years of runway. Without a systematic assessment, you're guessing which ones need help now.",
                  },
                  {
                    icon: Layers,
                    title: "No way to benchmark",
                    description:
                      "Every portco describes its tech capabilities differently. There's no common framework to compare readiness across the portfolio or track improvement over time.",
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
                    title: "Portfolio-wide AI readiness audit",
                    description:
                      "Standardized diagnostic deployed across your portfolio in days, not months. Every portco scored on data maturity, AI adoption, talent readiness, and disruption exposure.",
                  },
                  {
                    step: "02",
                    icon: TrendingUp,
                    title: "Risk-scored ranking",
                    description:
                      "Your portfolio ranked by AI exposure — which companies are most vulnerable to disruption, which have the highest ROI opportunity from AI adoption, and which need intervention now.",
                  },
                  {
                    step: "03",
                    icon: Zap,
                    title: "Intervention roadmap",
                    description:
                      "For each high-priority portco, a concrete plan: what to fix first, what it costs, what the expected margin improvement is, and how long it takes. Built for board-level presentation.",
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
                  Let&apos;s assess your portfolio.
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  30-minute call. We&apos;ll walk through how the readiness
                  audit works and what the output looks like — no pitch deck.
                </p>
                <Link href="/contact?audience=venture-capital">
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
