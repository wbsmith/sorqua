import fs from "node:fs";
import path from "node:path";

const RESEARCH_DIR = path.join(
  /* turbopackIgnore: true */ process.cwd(),
  "content",
  "research",
);

export type ResearchFrontmatter = {
  title: string;
  description: string;
  date: string;
  tags?: string[];
  canonical?: string;
  author?: string;
  gated?: boolean;
  paper?: string;
};

export type ResearchEntry = {
  slug: string;
  frontmatter: ResearchFrontmatter;
};

function safeReaddir(): string[] {
  try {
    return fs.readdirSync(RESEARCH_DIR);
  } catch {
    return [];
  }
}

export function getResearchSlugs(): string[] {
  return safeReaddir()
    .filter((f) => f.endsWith(".mdx") || f.endsWith(".md"))
    .map((f) => f.replace(/\.mdx?$/, ""));
}

function parseFrontmatter(raw: string): { frontmatter: ResearchFrontmatter; content: string } {
  const match = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!match) {
    return {
      frontmatter: { title: "", description: "", date: "" },
      content: raw,
    };
  }
  const fm: Record<string, unknown> = {};
  for (const line of match[1].split("\n")) {
    const [key, ...rest] = line.split(":");
    if (!key) continue;
    const value = rest.join(":").trim().replace(/^["']|["']$/g, "");
    if (value.startsWith("[") && value.endsWith("]")) {
      fm[key.trim()] = value
        .slice(1, -1)
        .split(",")
        .map((s) => s.trim().replace(/^["']|["']$/g, ""))
        .filter(Boolean);
    } else {
      fm[key.trim()] = value;
    }
  }
  if (fm["gated"] !== undefined) fm["gated"] = String(fm["gated"]) === "true";
  return {
    frontmatter: fm as unknown as ResearchFrontmatter,
    content: match[2],
  };
}

export function getResearchEntry(slug: string): { frontmatter: ResearchFrontmatter; content: string } | null {
  const tryPaths = [
    path.join(RESEARCH_DIR, `${slug}.mdx`),
    path.join(RESEARCH_DIR, `${slug}.md`),
  ];
  for (const p of tryPaths) {
    try {
      const raw = fs.readFileSync(p, "utf-8");
      return parseFrontmatter(raw);
    } catch {
      continue;
    }
  }
  return null;
}

export function getAllResearch(): ResearchEntry[] {
  return getResearchSlugs()
    .map((slug) => {
      const entry = getResearchEntry(slug);
      return entry ? { slug, frontmatter: entry.frontmatter } : null;
    })
    .filter((e): e is ResearchEntry => e !== null)
    .sort((a, b) => (a.frontmatter.date < b.frontmatter.date ? 1 : -1));
}
