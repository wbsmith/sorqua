import type { ParsedImport } from "../zip-processor";

// Meta's JSON exports encode UTF-8 as escaped byte sequences (e.g. \u00c3\u00a9 for "é")
function fixMetaEncoding(str: string): string {
  try {
    return Buffer.from(
      str.replace(/\\u00([0-9a-f]{2})/gi, (_, hex) => String.fromCharCode(parseInt(hex, 16))),
      "latin1"
    ).toString("utf-8");
  } catch {
    return str;
  }
}

function safeJsonParse(buffer: Buffer): unknown {
  return JSON.parse(buffer.toString("utf-8"));
}

function extractProfile(data: unknown): Record<string, string | undefined> {
  const profile: Record<string, string | undefined> = {};
  if (!data || typeof data !== "object") return profile;

  const obj = data as Record<string, unknown>;

  // Meta profile_information.json structure
  if (obj.profile_v2 && typeof obj.profile_v2 === "object") {
    const p = obj.profile_v2 as Record<string, unknown>;
    if (typeof p.name === "object" && p.name) {
      const nameObj = p.name as Record<string, unknown>;
      if (typeof nameObj.full_name === "string") profile.name = fixMetaEncoding(nameObj.full_name);
    }
    if (typeof p.email_address === "string") profile.email = p.email_address;
    if (Array.isArray(p.emails) && p.emails.length > 0) {
      const first = p.emails[0];
      if (typeof first === "string") profile.email = first;
    }
  }

  // Flat structure alternative
  if (typeof obj.name === "string") profile.name = fixMetaEncoding(obj.name);
  if (typeof obj.email === "string") profile.email = obj.email;

  return profile;
}

export function parseMetaExport(files: Map<string, Buffer>): ParsedImport {
  const profile: Record<string, string | undefined> = {};
  const categories = new Set<string>();
  let itemCount = 0;

  for (const [path, content] of files) {
    // Extract profile info
    if (path.includes("profile_information") && path.endsWith(".json")) {
      try {
        const data = safeJsonParse(content);
        Object.assign(profile, extractProfile(data));
      } catch { /* skip invalid JSON */ }
    }

    // Count categories from top-level directories
    // Typical: your_activity_across_facebook/, messages/, photos_and_videos/, etc.
    const parts = path.split("/");
    if (parts.length > 1) {
      categories.add(parts[0]);
      itemCount++;
    }
  }

  return {
    provider: "meta",
    profile,
    categories: Array.from(categories).sort(),
    itemCount,
  };
}
