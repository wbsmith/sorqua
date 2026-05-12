import type { MetadataRoute } from "next";
import { getResearchSlugs } from "@/lib/research";

const BASE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "https://sorqua.com";

type ChangeFreq = NonNullable<MetadataRoute.Sitemap[number]["changeFrequency"]>;

const staticRoutes: { path: string; priority: number; changeFrequency: ChangeFreq }[] = [
  { path: "/", priority: 1.0, changeFrequency: "weekly" },
  { path: "/about", priority: 0.7, changeFrequency: "monthly" },
  { path: "/about/enterprise", priority: 0.9, changeFrequency: "monthly" },
  { path: "/about/consumer", priority: 0.6, changeFrequency: "monthly" },
  { path: "/solutions", priority: 0.7, changeFrequency: "monthly" },
  { path: "/solutions/enterprise", priority: 0.9, changeFrequency: "monthly" },
  { path: "/solutions/enterprise/value-audit", priority: 0.95, changeFrequency: "weekly" },
  { path: "/solutions/enterprise/capability-audit", priority: 0.95, changeFrequency: "weekly" },
  { path: "/solutions/investors", priority: 0.7, changeFrequency: "monthly" },
  { path: "/solutions/investors/private-equity", priority: 0.85, changeFrequency: "monthly" },
  { path: "/solutions/investors/venture-capital", priority: 0.85, changeFrequency: "monthly" },
  { path: "/solutions/personal", priority: 0.5, changeFrequency: "monthly" },
  { path: "/solutions/small-business", priority: 0.5, changeFrequency: "monthly" },
  { path: "/pricing", priority: 0.7, changeFrequency: "monthly" },
  { path: "/research", priority: 0.85, changeFrequency: "weekly" },
  { path: "/contact", priority: 0.6, changeFrequency: "monthly" },
  { path: "/privacy", priority: 0.3, changeFrequency: "yearly" },
  { path: "/terms", priority: 0.3, changeFrequency: "yearly" },
  { path: "/cookies", priority: 0.3, changeFrequency: "yearly" },
];

export default function sitemap(): MetadataRoute.Sitemap {
  const now = new Date();

  const research = getResearchSlugs().map((slug) => ({
    url: `${BASE_URL}/research/${slug}`,
    lastModified: now,
    changeFrequency: "monthly" as ChangeFreq,
    priority: 0.75,
  }));

  return [
    ...staticRoutes.map((r) => ({
      url: `${BASE_URL}${r.path}`,
      lastModified: now,
      changeFrequency: r.changeFrequency,
      priority: r.priority,
    })),
    ...research,
  ];
}
