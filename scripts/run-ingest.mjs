// One-shot runner for the email ingester. Loads env from .aws-outputs.local
// and invokes ingestIncoming(). Run from repo root:
//   npx tsx scripts/run-ingest.mjs
import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const lines = readFileSync(resolve(root, ".aws-outputs.local"), "utf8")
  .split("\n")
  .filter((l) => l && !l.trim().startsWith("#"));
for (const l of lines) {
  const eq = l.indexOf("=");
  if (eq < 0) continue;
  const k = l.slice(0, eq).trim();
  const v = l.slice(eq + 1).trim();
  if (k && !process.env[k]) process.env[k] = v;
}

const { ingestIncoming } = await import(resolve(root, "src/lib/email-ingest.ts"));
console.log(await ingestIncoming());
