import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, Target, Zap, Clock, DollarSign, Wrench, TrendingUp } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "Solutions for Small Business",
  description:
    "Optimize margins through custom admin automation that frees you up to focus on growing your business, not running it.",
};

export default function SmallBusinessPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              Small Business
            </h2>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Stop <span className="gradient-text">running</span> your
              business. Start <span className="gradient-text">growing</span>{" "}
              it.
            </h1>
            <p className="text-xl text-text-secondary max-w-3xl mx-auto mb-10">
              Custom automation that eliminates the admin work eating your
              margins — built for your specific workflows, running on your
              infrastructure, at a price that makes sense.
            </p>
            <Link href="/contact?audience=small-business">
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
                  Where your <span className="gradient-text">margins</span> go
                </h2>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                {[
                  {
                    icon: Clock,
                    title: "Buried in admin",
                    description:
                      "Invoicing, scheduling, follow-ups, reporting, data entry — the work that keeps the business running is the work that keeps you from growing it. You didn't start a company to do admin.",
                  },
                  {
                    icon: DollarSign,
                    title: "Manual processes eat margin",
                    description:
                      "Every hour spent on tasks a machine could do is an hour not spent on revenue. The cost isn't just the time — it's the opportunities you never get to.",
                  },
                  {
                    icon: Wrench,
                    title: "Enterprise tools don't fit",
                    description:
                      "The AI solutions built for large companies are too expensive, too complex, and too generic for your business. You need something custom, but you can't afford a six-figure consulting engagement.",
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
                    title: "Find the highest-ROI automation",
                    description:
                      "We map your workflows and identify which manual processes are costing you the most — in time, in errors, and in missed opportunities. No jargon, no fluff.",
                  },
                  {
                    step: "02",
                    icon: Zap,
                    title: "Build custom automation",
                    description:
                      "Not off-the-shelf SaaS with features you don't need. Custom implementations tailored to your specific workflows — invoicing, scheduling, customer follow-up, reporting, whatever eats your time.",
                  },
                  {
                    step: "03",
                    icon: TrendingUp,
                    title: "Measurable margin improvement",
                    description:
                      "Hours saved per week, errors eliminated, revenue recovered. We track the numbers so you can see exactly what the automation is worth — and so you can reinvest the time in growth.",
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
                  Let&apos;s find your automation opportunities.
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  30-minute call. Tell us what eats your time and we&apos;ll
                  tell you what we can automate and what it&apos;s worth.
                </p>
                <Link href="/contact?audience=small-business">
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
