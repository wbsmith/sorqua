import { getAllResearch } from "@/lib/research";

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "https://sorqua.com";

function escapeXml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

export async function GET() {
  const entries = getAllResearch();
  const buildDate = new Date().toUTCString();

  const items = entries
    .map((e) => {
      const url = `${SITE_URL}/research/${e.slug}`;
      const pubDate = new Date(e.frontmatter.date).toUTCString();
      return `    <item>
      <title>${escapeXml(e.frontmatter.title)}</title>
      <link>${url}</link>
      <guid isPermaLink="true">${url}</guid>
      <pubDate>${pubDate}</pubDate>
      <description>${escapeXml(e.frontmatter.description)}</description>
    </item>`;
    })
    .join("\n");

  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>sorqua · Research</title>
    <link>${SITE_URL}/research</link>
    <description>Research and writing on AI value realization, privacy-enhancing technology, provable attribution, and enterprise AI cost optimization.</description>
    <language>en-us</language>
    <lastBuildDate>${buildDate}</lastBuildDate>
    <atom:link href="${SITE_URL}/research/rss.xml" rel="self" type="application/rss+xml"/>
${items}
  </channel>
</rss>`;

  return new Response(xml, {
    headers: {
      "Content-Type": "application/rss+xml; charset=utf-8",
      "Cache-Control": "public, s-maxage=3600, stale-while-revalidate=86400",
    },
  });
}
