import type { ParsedImport } from "../zip-processor";

function safeJsonParse(buffer: Buffer): unknown {
  return JSON.parse(buffer.toString("utf-8"));
}

// TikTok export is a single user_data.json with top-level keys as categories
// e.g. { "Profile": { "Profile Information": { ... } }, "Activity": { ... }, ... }

const PROFILE_SECTION_KEYS = ["Profile", "Profile Information"] as const;

function extractProfile(data: unknown): Record<string, string | undefined> {
  const profile: Record<string, string | undefined> = {};
  if (!data || typeof data !== "object") return profile;

  const obj = data as Record<string, unknown>;

  // Try direct fields
  if (typeof obj.userName === "string") profile.name = obj.userName;
  if (typeof obj.name === "string") profile.name = obj.name;
  if (typeof obj.emailAddress === "string") profile.email = obj.emailAddress;
  if (typeof obj.email === "string") profile.email = obj.email;
  if (typeof obj.telephoneNumber === "string") profile.phone = obj.telephoneNumber;

  // Nested "Profile Information" → "ProfileMap"
  if (obj["Profile Information"] && typeof obj["Profile Information"] === "object") {
    const pi = obj["Profile Information"] as Record<string, unknown>;
    if (pi.ProfileMap && typeof pi.ProfileMap === "object") {
      const pm = pi.ProfileMap as Record<string, unknown>;
      if (typeof pm.userName === "string") profile.name = pm.userName;
      if (typeof pm.emailAddress === "string") profile.email = pm.emailAddress;
      if (typeof pm.telephoneNumber === "string") profile.phone = pm.telephoneNumber;
    }
  }

  return profile;
}

export function parseTikTokExport(files: Map<string, Buffer>): ParsedImport {
  const profile: Record<string, string | undefined> = {};
  const categories = new Set<string>();
  let itemCount = 0;

  for (const [path, content] of files) {
    if (!path.endsWith("user_data.json")) continue;

    try {
      const data = safeJsonParse(content);
      if (!data || typeof data !== "object") continue;

      const obj = data as Record<string, unknown>;

      // Extract categories from top-level keys
      for (const key of Object.keys(obj)) {
        categories.add(key);
        const val = obj[key];
        if (val && typeof val === "object") {
          itemCount += Object.keys(val as object).length;
        }
      }

      // Extract profile from Profile section
      for (const sectionKey of PROFILE_SECTION_KEYS) {
        if (obj[sectionKey] && typeof obj[sectionKey] === "object") {
          Object.assign(profile, extractProfile(obj[sectionKey]));
        }
      }

      // Also try root level
      Object.assign(profile, extractProfile(obj));

    } catch { /* skip invalid JSON */ }
  }

  return {
    provider: "tiktok",
    profile,
    categories: Array.from(categories).sort(),
    itemCount: Math.max(itemCount, categories.size),
  };
}
