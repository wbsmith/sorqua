import type { ParsedImport } from "../zip-processor";

function parseCSV(buffer: Buffer): string[][] {
  const text = buffer.toString("utf-8");
  const lines = text.split("\n").filter(line => line.trim());
  return lines.map(line => {
    const values: string[] = [];
    let current = "";
    let inQuotes = false;
    for (const char of line) {
      if (char === '"') {
        inQuotes = !inQuotes;
      } else if (char === "," && !inQuotes) {
        values.push(current.trim());
        current = "";
      } else {
        current += char;
      }
    }
    values.push(current.trim());
    // Treat all values as strings, never evaluate
    return values;
  });
}

function safeJsonParse(buffer: Buffer): unknown {
  return JSON.parse(buffer.toString("utf-8"));
}

export function parseAmazonExport(files: Map<string, Buffer>): ParsedImport {
  const profile: Record<string, string | undefined> = {};
  const categories = new Set<string>();
  let itemCount = 0;

  for (const [path, content] of files) {
    // Extract profile info from customer info files
    const lowerPath = path.toLowerCase();
    if (lowerPath.includes("customer") && lowerPath.endsWith(".csv")) {
      try {
        const rows = parseCSV(content);
        if (rows.length >= 2) {
          const headers = rows[0].map(h => h.toLowerCase());
          const values = rows[1];
          const nameIdx = headers.findIndex(h => h.includes("name"));
          const emailIdx = headers.findIndex(h => h.includes("email"));
          if (nameIdx >= 0 && values[nameIdx]) profile.name = String(values[nameIdx]);
          if (emailIdx >= 0 && values[emailIdx]) profile.email = String(values[emailIdx]);
        }
      } catch { /* skip invalid CSV */ }
    }

    if (lowerPath.endsWith(".json") && (lowerPath.includes("customer") || lowerPath.includes("profile"))) {
      try {
        const data = safeJsonParse(content);
        if (data && typeof data === "object") {
          const obj = data as Record<string, unknown>;
          if (typeof obj.name === "string") profile.name = obj.name;
          if (typeof obj.email === "string") profile.email = obj.email;
        }
      } catch { /* skip invalid JSON */ }
    }

    // Count categories from top-level directories
    // Amazon exports: Retail.OrderHistory.1/, Digital-Ordering.1/, etc.
    const parts = path.split("/");
    if (parts.length > 1) {
      // Strip trailing version numbers like ".1"
      const category = parts[0].replace(/\.\d+$/, "");
      categories.add(category);
    }
    itemCount++;
  }

  return {
    provider: "amazon",
    profile,
    categories: Array.from(categories).sort(),
    itemCount,
  };
}
