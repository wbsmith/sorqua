import type { ParsedImport } from "../zip-processor";

// Google Takeout JSON structure allowlist
const PROFILE_FIELDS = ["name", "displayName", "email", "gender", "birthday"] as const;

function safeJsonParse(buffer: Buffer): unknown {
  return JSON.parse(buffer.toString("utf-8"));
}

function extractProfile(data: unknown): Record<string, string | undefined> {
  const profile: Record<string, string | undefined> = {};
  if (!data || typeof data !== "object") return profile;

  const obj = data as Record<string, unknown>;

  // Google Profile.json has a nested structure
  if (obj.name && typeof obj.name === "object") {
    const nameObj = obj.name as Record<string, unknown>;
    profile.name = typeof nameObj.formattedName === "string" ? nameObj.formattedName : undefined;
  }
  if (typeof obj.displayName === "string") profile.name = obj.displayName;
  if (typeof obj.email === "string") profile.email = obj.email;

  // Handle emails array
  if (Array.isArray(obj.emails) && obj.emails.length > 0) {
    const first = obj.emails[0];
    if (typeof first === "object" && first && typeof (first as Record<string, unknown>).value === "string") {
      profile.email = (first as Record<string, unknown>).value as string;
    }
  }

  return profile;
}

export function parseGoogleExport(files: Map<string, Buffer>): ParsedImport {
  const profile: Record<string, string | undefined> = {};
  const categories = new Set<string>();
  let itemCount = 0;

  for (const [path, content] of files) {
    // Extract profile info
    if (path.includes("Profile/Profile.json") || path.includes("profile/Profile.json")) {
      try {
        const data = safeJsonParse(content);
        Object.assign(profile, extractProfile(data));
      } catch { /* skip invalid JSON */ }
    }

    // Count categories based on Takeout directory structure
    // Pattern: Takeout/ServiceName/...
    const match = path.match(/^Takeout\/([^/]+)\//);
    if (match) {
      categories.add(match[1]);
      itemCount++;
    }
  }

  return {
    provider: "google",
    profile,
    categories: Array.from(categories).sort(),
    itemCount,
  };
}
