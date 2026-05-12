import { getS3Client, BUCKET, PutObjectCommand, GetObjectCommand } from "./s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";
import { DeleteObjectCommand } from "@aws-sdk/client-s3";

const IMPORT_PREFIX = "imports";
const MAX_SIZE_BYTES = 2 * 1024 * 1024 * 1024; // 2 GB
const URL_EXPIRES_IN = 900; // 15 minutes

const VALID_PROVIDERS = ["google", "meta", "microsoft", "amazon", "tiktok"] as const;
export type ImportProvider = (typeof VALID_PROVIDERS)[number];

export function isValidProvider(provider: string): provider is ImportProvider {
  return VALID_PROVIDERS.includes(provider as ImportProvider);
}

export async function getUploadUrl(userId: string, provider: ImportProvider): Promise<{ url: string; key: string }> {
  const s3 = getS3Client();
  const timestamp = Date.now();
  const key = `${IMPORT_PREFIX}/${userId}/${provider}/${timestamp}.zip`;

  const command = new PutObjectCommand({
    Bucket: BUCKET,
    Key: key,
    ContentType: "application/zip",
  });

  const url = await getSignedUrl(s3, command, {
    expiresIn: URL_EXPIRES_IN,
    signableHeaders: new Set(["content-type"]),
  });

  return { url, key };
}

export async function getUploadStream(key: string) {
  const s3 = getS3Client();
  const result = await s3.send(new GetObjectCommand({
    Bucket: BUCKET,
    Key: key,
  }));
  return result;
}

export async function deleteUpload(key: string): Promise<void> {
  const s3 = getS3Client();
  await s3.send(new DeleteObjectCommand({
    Bucket: BUCKET,
    Key: key,
  }));
}

export { MAX_SIZE_BYTES };
