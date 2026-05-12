import type { ParsedImport } from "../zip-processor";

function safeJsonParse(buffer: Buffer): unknown {
  return JSON.parse(buffer.toString("utf-8"));
}

function extractProfile(data: unknown): Record<string, string | undefined> {
  const profile: Record<string, string | undefined> = {};
  if (!data || typeof data !== "object") return profile;

  const obj = data as Record<string, unknown>;

  if (typeof obj.FirstName === "string" || typeof obj.LastName === "string") {
    const parts = [obj.FirstName, obj.LastName].filter(Boolean);
    profile.name = parts.join(" ");
  }
  if (typeof obj.name === "string") profile.name = obj.name;
  if (typeof obj.Email === "string") profile.email = obj.Email;
  if (typeof obj.email === "string") profile.email = obj.email;

  // Array format from Microsoft privacy export
  if (Array.isArray(data)) {
    for (const item of data) {
      if (typeof item !== "object" || !item) continue;
      const entry = item as Record<string, unknown>;
      if (typeof entry.FirstName === "string") {
        const parts = [entry.FirstName, entry.LastName].filter(Boolean);
        profile.name = parts.join(" ");
      }
      if (typeof entry.Email === "string") profile.email = entry.Email;
    }
  }

  return profile;
}

export function parseMicrosoftExport(files: Map<string, Buffer>): ParsedImport {
  const profile: Record<string, string | undefined> = {};
  const categories = new Set<string>();
  let itemCount = 0;

  for (const [path, content] of files) {
    // Extract profile info from AccountInfo or similar files
    if (
      path.toLowerCase().includes("accountinfo") ||
      path.toLowerCase().includes("account_info") ||
      path.toLowerCase().includes("profile")
    ) {
      if (path.endsWith(".json")) {
        try {
          const data = safeJsonParse(content);
          Object.assign(profile, extractProfile(data));
        } catch { /* skip invalid JSON */ }
      }
    }

    // Identify categories from file/directory names
    const parts = path.split("/");
    if (parts.length > 1) {
      categories.add(parts[0]);
    } else {
      // Top-level files indicate category by name
      const baseName = path.replace(/\.(json|csv)$/i, "");
      categories.add(baseName);
    }
    itemCount++;
  }

  return {
    provider: "microsoft",
    profile,
    categories: Array.from(categories).sort(),
    itemCount,
  };
}
