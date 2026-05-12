import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, TrendingUp, BarChart3 } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "Solutions for Investors",
  description:
    "Help your portfolio companies become tech-enabled — AI readiness audits, operational standardization, and implementation on their infrastructure.",
};

const investorTypes = [
  {
    icon: TrendingUp,
    title: "Venture Capital",
    description:
      "Assess your portfolio for AI disruption risk and identify where internal AI tooling can drive margin improvement — before the market does it for you.",
    href: "/solutions/investors/venture-capital",
    color: "text-primary",
  },
  {
    icon: BarChart3,
    title: "Private Equity",
    description:
      "Standardize operational efficiency across your portfolio with customized implementations — secure, private, and proprietary to your firm.",
    href: "/solutions/investors/private-equity",
    color: "text-secondary",
  },
];

export default function InvestorsPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center mb-16">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              Solutions for investors
            </h2>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Your portfolio companies need to be{" "}
              <span className="gradient-text">tech-enabled.</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-3xl mx-auto">
              Whether you&apos;re managing disruption risk or driving
              operational value, it starts with getting the data and AI
              foundations right — across the portfolio, not one company at a
              time.
            </p>
          </div>

          <FadeIn>
            <div className="max-w-5xl mx-auto grid md:grid-cols-2 gap-8">
              {investorTypes.map((t) => (
                <Link key={t.href} href={t.href} className="block group">
                  <Card glow className="p-8 h-full">
                    <t.icon className={`w-10 h-10 ${t.color} mb-4`} />
                    <h2 className="text-2xl font-bold mb-3">{t.title}</h2>
                    <p className="text-text-secondary mb-6">{t.description}</p>
                    <span
                      className={`${t.color} font-medium inline-flex items-center gap-1 group-hover:gap-2 transition-all`}
                    >
                      Learn more <ArrowRight className="w-4 h-4" />
                    </span>
                  </Card>
                </Link>
              ))}
            </div>
          </FadeIn>
        </section>
      </main>
      <Footer />
    </>
  );
}
