import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, Calendar, Rss, Lock } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import FadeIn from "@/components/marketing/FadeIn";
import { getAllResearch } from "@/lib/research";

export const metadata: Metadata = {
  title: "Research",
  description:
    "Research and writing from sorqua on AI value realization, privacy-enhancing technology, provable attribution, and enterprise AI cost optimization.",
  alternates: { canonical: "/research" },
};

export default function ResearchPage() {
  const entries = getAllResearch();

  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto">
            <div className="text-center mb-16">
              <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
                <span className="gradient-text">Research</span>
              </h1>
              <p className="text-xl text-text-secondary max-w-2xl mx-auto mb-6">
                Writing on AI value realization, privacy-enhancing technology,
                provable attribution, and enterprise AI cost optimization.
              </p>
              <Link
                href="/research/rss.xml"
                className="inline-flex items-center gap-2 text-sm text-text-muted hover:text-foreground transition-colors"
              >
                <Rss className="w-4 h-4" />
                Subscribe via RSS
              </Link>
            </div>

            {entries.length === 0 ? (
              <div className="text-center py-12 text-text-muted">
                New writing is in production. Check back soon, or{" "}
                <Link
                  href="/contact"
                  className="text-primary hover:underline"
                >
                  reach out
                </Link>{" "}
                to be notified when the first pieces publish.
              </div>
            ) : (
              <FadeIn>
                <ul className="space-y-6">
                  {entries.map((entry) => (
                    <li
                      key={entry.slug}
                      className="group rounded-lg border border-border bg-surface/30 hover:bg-surface/50 transition-colors"
                    >
                      <Link
                        href={`/research/${entry.slug}`}
                        className="block p-6"
                      >
                        <div className="flex flex-col gap-3">
                          <div className="flex items-center gap-3 text-xs text-text-muted">
                            <Calendar className="w-3.5 h-3.5" />
                            <time dateTime={entry.frontmatter.date}>
                              {new Date(
                                entry.frontmatter.date,
                              ).toLocaleDateString("en-US", {
                                year: "numeric",
                                month: "long",
                                day: "numeric",
                              })}
                            </time>
                            {entry.frontmatter.tags &&
                              entry.frontmatter.tags.length > 0 && (
                                <>
                                  <span>·</span>
                                  <span>
                                    {entry.frontmatter.tags.join(" · ")}
                                  </span>
                                </>
                              )}
                          </div>
                          <h2 className="text-2xl font-bold tracking-tight group-hover:text-primary transition-colors">
                            {entry.frontmatter.title}
                          </h2>
                          <p className="text-text-secondary">
                            {entry.frontmatter.description}
                          </p>
                          <div className="inline-flex items-center gap-1 text-sm text-primary opacity-80 group-hover:opacity-100 transition-opacity">
                            {entry.frontmatter.gated ? (
                              <>
                                <Lock className="w-3.5 h-3.5 mr-0.5" />
                                View Abstract
                              </>
                            ) : (
                              "Read"
                            )}
                            <ArrowRight className="w-4 h-4 group-hover:translate-x-0.5 transition-transform" />
                          </div>
                        </div>
                      </Link>
                    </li>
                  ))}
                </ul>
              </FadeIn>
            )}
          </div>
        </section>
      </main>
      <Footer />
    </>
  );
}
