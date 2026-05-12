import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, TrendingUp, Building2, Store, User } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "Solutions",
  description:
    "Tech enablement solutions for investors, enterprises, small businesses, and individuals.",
};

const personas = [
  {
    icon: TrendingUp,
    title: "Investors",
    hook: "Assess and enable your portfolio companies for AI-driven value creation.",
    href: "/solutions/investors",
    color: "text-primary",
  },
  {
    icon: Building2,
    title: "Enterprise",
    hook: "Maximize the value of your AI spend through data management and asset valuation.",
    href: "/solutions/enterprise",
    color: "text-secondary",
  },
  {
    icon: Store,
    title: "Small Business",
    hook: "Optimize margins through custom automation that frees you to focus on growth.",
    href: "/solutions/small-business",
    color: "text-primary-light",
  },
  {
    icon: User,
    title: "Personal",
    hook: "Stop giving away your personal information — one of your most valuable assets — for free.",
    href: "/solutions/personal",
    color: "text-secondary",
  },
];

export default function SolutionsPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center mb-16">
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              How can we <span className="gradient-text">help you?</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-2xl mx-auto">
              We work with organizations of every size — from growth-stage
              portfolio companies to individual consumers. Choose the path
              that fits.
            </p>
          </div>

          <FadeIn>
            <div className="max-w-5xl mx-auto grid md:grid-cols-2 gap-8">
              {personas.map((p) => (
                <Link key={p.href} href={p.href} className="block group">
                  <Card glow className="p-8 h-full">
                    <p.icon className={`w-10 h-10 ${p.color} mb-4`} />
                    <h2 className="text-2xl font-bold mb-3">{p.title}</h2>
                    <p className="text-text-secondary mb-6">{p.hook}</p>
                    <span
                      className={`${p.color} font-medium inline-flex items-center gap-1 group-hover:gap-2 transition-all`}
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
