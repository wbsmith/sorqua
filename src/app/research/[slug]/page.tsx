import type { Metadata } from "next";
import { notFound } from "next/navigation";
import Link from "next/link";
import { ArrowLeft, Calendar, Tag } from "lucide-react";
import { MDXRemote } from "next-mdx-remote/rsc";
import remarkGfm from "remark-gfm";
import rehypeSlug from "rehype-slug";
import rehypeAutolinkHeadings from "rehype-autolink-headings";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import JsonLd from "@/components/seo/JsonLd";
import {
  getResearchEntry,
  getResearchSlugs,
} from "@/lib/research";
import RequestAccessForm from "@/components/research/RequestAccessForm";

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "https://sorqua.com";

export function generateStaticParams() {
  return getResearchSlugs().map((slug) => ({ slug }));
}

type Params = { slug: string };

export async function generateMetadata({
  params,
}: {
  params: Promise<Params>;
}): Promise<Metadata> {
  const { slug } = await params;
  const entry = getResearchEntry(slug);
  if (!entry) return {};
  const { title, description, canonical } = entry.frontmatter;
  return {
    title,
    description,
    alternates: { canonical: canonical ?? `/research/${slug}` },
    openGraph: {
      title,
      description,
      type: "article",
      url: `${SITE_URL}/research/${slug}`,
    },
  };
}

const mdxComponents = {
  h1: (props: React.HTMLAttributes<HTMLHeadingElement>) => (
    <h1
      className="text-3xl sm:text-4xl font-bold tracking-tight mt-12 mb-4 scroll-mt-24"
      {...props}
    />
  ),
  h2: (props: React.HTMLAttributes<HTMLHeadingElement>) => (
    <h2
      className="text-2xl sm:text-3xl font-bold tracking-tight mt-10 mb-3 scroll-mt-24"
      {...props}
    />
  ),
  h3: (props: React.HTMLAttributes<HTMLHeadingElement>) => (
    <h3
      className="text-xl sm:text-2xl font-semibold mt-8 mb-3 scroll-mt-24"
      {...props}
    />
  ),
  p: (props: React.HTMLAttributes<HTMLParagraphElement>) => (
    <p className="text-text-secondary leading-relaxed mb-5" {...props} />
  ),
  ul: (props: React.HTMLAttributes<HTMLUListElement>) => (
    <ul
      className="list-disc list-outside ml-6 space-y-2 mb-5 text-text-secondary"
      {...props}
    />
  ),
  ol: (props: React.HTMLAttributes<HTMLOListElement>) => (
    <ol
      className="list-decimal list-outside ml-6 space-y-2 mb-5 text-text-secondary"
      {...props}
    />
  ),
  li: (props: React.HTMLAttributes<HTMLLIElement>) => (
    <li className="leading-relaxed" {...props} />
  ),
  a: (props: React.AnchorHTMLAttributes<HTMLAnchorElement>) => (
    <a
      className="text-primary hover:underline"
      target={props.href?.startsWith("http") ? "_blank" : undefined}
      rel={props.href?.startsWith("http") ? "noopener noreferrer" : undefined}
      {...props}
    />
  ),
  blockquote: (props: React.HTMLAttributes<HTMLQuoteElement>) => (
    <blockquote
      className="border-l-4 border-primary/50 pl-4 italic text-text-secondary my-6"
      {...props}
    />
  ),
  code: (props: React.HTMLAttributes<HTMLElement>) => (
    <code
      className="px-1.5 py-0.5 rounded bg-surface-elevated text-sm font-mono text-foreground"
      {...props}
    />
  ),
  pre: (props: React.HTMLAttributes<HTMLPreElement>) => (
    <pre
      className="p-4 rounded-lg bg-surface-elevated overflow-x-auto text-sm font-mono mb-5 border border-border"
      {...props}
    />
  ),
  hr: () => <hr className="my-10 border-border" />,
  table: (props: React.HTMLAttributes<HTMLTableElement>) => (
    <div className="overflow-x-auto mb-6">
      <table
        className="w-full text-sm border-collapse border border-border"
        {...props}
      />
    </div>
  ),
  th: (props: React.HTMLAttributes<HTMLTableCellElement>) => (
    <th
      className="border border-border px-3 py-2 text-left font-semibold bg-surface-elevated"
      {...props}
    />
  ),
  td: (props: React.HTMLAttributes<HTMLTableCellElement>) => (
    <td className="border border-border px-3 py-2 align-top" {...props} />
  ),
  strong: (props: React.HTMLAttributes<HTMLElement>) => (
    <strong className="text-foreground font-semibold" {...props} />
  ),
};

export default async function ResearchPostPage({
  params,
}: {
  params: Promise<Params>;
}) {
  const { slug } = await params;
  const entry = getResearchEntry(slug);
  if (!entry) notFound();

  const { frontmatter, content } = entry;

  const articleSchema = {
    "@context": "https://schema.org",
    "@type": "Article",
    headline: frontmatter.title,
    description: frontmatter.description,
    datePublished: frontmatter.date,
    dateModified: frontmatter.date,
    author: {
      "@type": "Person",
      name: frontmatter.author ?? "W. Bryan Smith",
      url: "https://www.wbryansmith.org",
    },
    publisher: {
      "@type": "Organization",
      name: "sorqua",
      url: SITE_URL,
      logo: {
        "@type": "ImageObject",
        url: `${SITE_URL}/sorqua-logo.svg`,
      },
    },
    mainEntityOfPage: `${SITE_URL}/research/${slug}`,
    keywords: frontmatter.tags?.join(", "),
  };

  return (
    <>
      <JsonLd data={articleSchema} />
      <Navbar />
      <main className="min-h-screen pt-24">
        <article className="py-16 px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl mx-auto">
            <Link
              href="/research"
              className="inline-flex items-center gap-2 text-sm text-text-muted hover:text-foreground transition-colors mb-8"
            >
              <ArrowLeft className="w-4 h-4" />
              Back to Research
            </Link>
            <header className="mb-12">
              <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-4">
                {frontmatter.title}
              </h1>
              <p className="text-xl text-text-secondary mb-6">
                {frontmatter.description}
              </p>
              <div className="flex flex-wrap items-center gap-4 text-sm text-text-muted">
                <span className="inline-flex items-center gap-1.5">
                  <Calendar className="w-4 h-4" />
                  <time dateTime={frontmatter.date}>
                    {new Date(frontmatter.date).toLocaleDateString("en-US", {
                      year: "numeric",
                      month: "long",
                      day: "numeric",
                    })}
                  </time>
                </span>
                {frontmatter.tags && frontmatter.tags.length > 0 && (
                  <span className="inline-flex items-center gap-1.5">
                    <Tag className="w-4 h-4" />
                    {frontmatter.tags.join(" · ")}
                  </span>
                )}
              </div>
            </header>
            <div className="text-base sm:text-lg">
              <MDXRemote
                source={content}
                components={{
                  ...mdxComponents,
                  RequestAccessForm: () => (
                    <RequestAccessForm paper={frontmatter.paper ?? slug} />
                  ),
                }}
                options={{
                  mdxOptions: {
                    remarkPlugins: [remarkGfm],
                    rehypePlugins: [
                      rehypeSlug,
                      [
                        rehypeAutolinkHeadings,
                        { behavior: "wrap", properties: { className: ["no-underline"] } },
                      ],
                    ],
                  },
                }}
              />
            </div>
          </div>
        </article>
      </main>
      <Footer />
    </>
  );
}
