import yauzl from "yauzl";
import { Readable } from "stream";
import { getUploadStream, deleteUpload, type ImportProvider } from "@/lib/upload";
import { parseGoogleExport } from "./parsers/google";
import { parseMetaExport } from "./parsers/meta";
import { parseMicrosoftExport } from "./parsers/microsoft";
import { parseAmazonExport } from "./parsers/amazon";
import { parseTikTokExport } from "./parsers/tiktok";

const MAX_UNCOMPRESSED_SIZE = 2 * 1024 * 1024 * 1024; // 2 GB
const MAX_COMPRESSION_RATIO = 100;
const MAX_ENTRY_COUNT = 100_000;

export interface ParsedImport {
  provider: ImportProvider;
  profile: Record<string, string | undefined>;
  categories: string[];
  itemCount: number;
}

interface ZipEntry {
  fileName: string;
  uncompressedSize: number;
  compressedSize: number;
  isDirectory: boolean;
  isSymlink: boolean;
}

function validateEntryPath(fileName: string): boolean {
  // Reject absolute paths
  if (fileName.startsWith("/")) return false;
  // Reject path traversal
  const parts = fileName.split("/");
  for (const part of parts) {
    if (part === "..") return false;
  }
  return true;
}

async function readEntryContent(zipfile: yauzl.ZipFile, entry: yauzl.Entry): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    zipfile.openReadStream(entry, (err, readStream) => {
      if (err || !readStream) {
        reject(err || new Error("No read stream"));
        return;
      }
      const chunks: Buffer[] = [];
      readStream.on("data", (chunk: Buffer) => chunks.push(chunk));
      readStream.on("end", () => resolve(Buffer.concat(chunks)));
      readStream.on("error", reject);
    });
  });
}

async function extractFiles(buffer: Buffer): Promise<Map<string, Buffer>> {
  return new Promise((resolve, reject) => {
    yauzl.fromBuffer(buffer, { lazyEntries: true }, (err, zipfile) => {
      if (err || !zipfile) {
        reject(err || new Error("Failed to open ZIP"));
        return;
      }

      const files = new Map<string, Buffer>();
      let entryCount = 0;
      let totalUncompressed = 0;

      zipfile.readEntry();
      zipfile.on("entry", async (entry: yauzl.Entry) => {
        entryCount++;

        // Security checks
        if (entryCount > MAX_ENTRY_COUNT) {
          reject(new Error("ZIP contains too many entries"));
          zipfile.close();
          return;
        }

        const entryInfo: ZipEntry = {
          fileName: entry.fileName,
          uncompressedSize: entry.uncompressedSize,
          compressedSize: entry.compressedSize,
          isDirectory: entry.fileName.endsWith("/"),
          isSymlink: (entry.externalFileAttributes >>> 16 & 0o170000) === 0o120000,
        };

        // Reject symlinks
        if (entryInfo.isSymlink) {
          reject(new Error("ZIP contains symlinks, which are not allowed"));
          zipfile.close();
          return;
        }

        // Validate path
        if (!validateEntryPath(entryInfo.fileName)) {
          reject(new Error(`Invalid path in ZIP: ${entryInfo.fileName}`));
          zipfile.close();
          return;
        }

        // Check total size
        totalUncompressed += entryInfo.uncompressedSize;
        if (totalUncompressed > MAX_UNCOMPRESSED_SIZE) {
          reject(new Error("ZIP uncompressed size exceeds 2 GB limit"));
          zipfile.close();
          return;
        }

        // Check compression ratio
        if (entryInfo.compressedSize > 0) {
          const ratio = entryInfo.uncompressedSize / entryInfo.compressedSize;
          if (ratio > MAX_COMPRESSION_RATIO) {
            reject(new Error("Suspicious compression ratio detected"));
            zipfile.close();
            return;
          }
        }

        // Skip directories
        if (entryInfo.isDirectory) {
          zipfile.readEntry();
          return;
        }

        // Only read JSON and CSV files
        const lowerName = entryInfo.fileName.toLowerCase();
        if (lowerName.endsWith(".json") || lowerName.endsWith(".csv")) {
          try {
            const content = await readEntryContent(zipfile, entry);
            files.set(entryInfo.fileName, content);
          } catch (readErr) {
            reject(readErr);
            zipfile.close();
            return;
          }
        }

        zipfile.readEntry();
      });

      zipfile.on("end", () => resolve(files));
      zipfile.on("error", reject);
    });
  });
}

function detectProvider(files: Map<string, Buffer>): ImportProvider | null {
  const paths = Array.from(files.keys());

  // Google Takeout: has "Takeout/" prefix
  if (paths.some(p => p.startsWith("Takeout/"))) return "google";

  // TikTok: has user_data.json at root or in a folder
  if (paths.some(p => p.endsWith("user_data.json"))) return "tiktok";

  // Meta: has specific Facebook/Instagram directory patterns
  if (paths.some(p =>
    p.includes("personal_information/") ||
    p.includes("your_activity_across_facebook/") ||
    p.includes("messages/") && p.includes("profile_information")
  )) return "meta";

  // Amazon: has CSV files with specific naming
  if (paths.some(p =>
    p.includes("Retail.OrderHistory") ||
    p.includes("Digital-Ordering")
  )) return "amazon";

  // Microsoft: JSON/CSV in privacy export structure
  if (paths.some(p =>
    p.includes("SearchRequestsAndQuery") ||
    p.includes("BrowseHistory") ||
    p.includes("AccountInfo")
  )) return "microsoft";

  return null;
}

export async function processUpload(
  userId: string,
  provider: ImportProvider,
  s3Key: string
): Promise<ParsedImport> {
  // Download the ZIP from S3
  const s3Result = await getUploadStream(s3Key);
  if (!s3Result.Body) {
    throw new Error("Empty file in S3");
  }

  // Read the full buffer (needed for yauzl)
  const stream = s3Result.Body as Readable;
  const chunks: Buffer[] = [];
  for await (const chunk of stream) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  const buffer = Buffer.concat(chunks);

  try {
    // Extract and validate ZIP contents
    const files = await extractFiles(buffer);

    if (files.size === 0) {
      throw new Error("No JSON or CSV files found in the ZIP");
    }

    // Detect or confirm provider
    const detected = detectProvider(files);
    if (detected && detected !== provider) {
      // Use detected provider if different from claimed (auto-correct)
    }
    const actualProvider = detected || provider;

    // Route to provider-specific parser
    let result: ParsedImport;
    switch (actualProvider) {
      case "google":
        result = parseGoogleExport(files);
        break;
      case "meta":
        result = parseMetaExport(files);
        break;
      case "microsoft":
        result = parseMicrosoftExport(files);
        break;
      case "amazon":
        result = parseAmazonExport(files);
        break;
      case "tiktok":
        result = parseTikTokExport(files);
        break;
      default:
        throw new Error(`Unsupported provider: ${actualProvider}`);
    }

    return result;
  } finally {
    // Always clean up the raw ZIP
    try {
      await deleteUpload(s3Key);
    } catch {
      console.error("Failed to delete upload:", s3Key);
    }
  }
}
