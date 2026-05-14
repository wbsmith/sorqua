import { simpleParser } from "mailparser";
import {
  getS3Client,
  BUCKET,
  GetObjectCommand,
  PutObjectCommand,
  ListObjectsV2Command,
} from "@/lib/s3";

const SELF_DOMAINS = ["sorqua.com"];
const INCOMING_PREFIX = "incoming/";
const PROCESSED_PREFIX = "incoming-processed/";

export type IngestStats = {
  scanned: number;
  alreadyProcessed: number;
  appendedToInquiry: number;
  createdInquiry: number;
  skippedSelfDomain: number;
  errors: number;
};

function stripReplyPrefixes(subject: string): string {
  return subject.replace(/^(Re|RE|Fwd|FW|Fw):\s*/g, "").trim();
}

function isSelfDomain(email: string): boolean {
  const lower = email.toLowerCase();
  return SELF_DOMAINS.some((d) => lower.endsWith("@" + d));
}

type Inquiry = {
  id: string;
  from: string;
  email: string;
  org: string;
  type: string;
  subject: string;
  status: string;
  created: string;
  updated: string;
};

async function findMatchingInquiry(
  s3: ReturnType<typeof getS3Client>,
  senderEmail: string,
  subject: string,
): Promise<Inquiry | null> {
  const listResult = await s3.send(
    new ListObjectsV2Command({
      Bucket: BUCKET,
      Prefix: "inquiries/",
      Delimiter: "/",
    }),
  );

  const prefixes = listResult.CommonPrefixes || [];
  const normalized = stripReplyPrefixes(subject).toLowerCase();

  for (const prefix of prefixes) {
    try {
      const metaObj = await s3.send(
        new GetObjectCommand({
          Bucket: BUCKET,
          Key: `${prefix.Prefix}metadata.json`,
        }),
      );
      const meta = JSON.parse(
        await metaObj.Body!.transformToString(),
      ) as Inquiry;
      if (meta.status === "closed") continue;
      if (meta.email.toLowerCase() !== senderEmail.toLowerCase()) continue;

      const existing = stripReplyPrefixes(meta.subject).toLowerCase();
      if (
        normalized === existing ||
        normalized.includes(existing) ||
        existing.includes(normalized)
      ) {
        return meta;
      }
    } catch {
      continue;
    }
  }
  return null;
}

async function processOne(
  s3: ReturnType<typeof getS3Client>,
  key: string,
  stats: IngestStats,
): Promise<void> {
  const raw = await s3.send(
    new GetObjectCommand({ Bucket: BUCKET, Key: key }),
  );
  const rawText = await raw.Body!.transformToString();
  const parsed = await simpleParser(rawText);

  const senderAddress = parsed.from?.value?.[0]?.address || "";
  const senderName = parsed.from?.value?.[0]?.name || senderAddress;
  const subject = parsed.subject || "(no subject)";
  const textBody = parsed.text || "";
  const now = new Date().toISOString();
  const ts = now.replace(/[:.]/g, "-");
  const basename = key.slice(INCOMING_PREFIX.length);
  const sidecarKey = `${PROCESSED_PREFIX}${basename}.json`;

  if (!senderAddress) {
    await s3.send(
      new PutObjectCommand({
        Bucket: BUCKET,
        Key: sidecarKey,
        Body: JSON.stringify({
          rawKey: key,
          routedAt: now,
          action: "skipped_no_sender",
        }),
        ContentType: "application/json",
      }),
    );
    stats.errors++;
    return;
  }

  if (isSelfDomain(senderAddress)) {
    await s3.send(
      new PutObjectCommand({
        Bucket: BUCKET,
        Key: sidecarKey,
        Body: JSON.stringify({
          rawKey: key,
          routedAt: now,
          action: "skipped_self_domain",
          sender: senderAddress,
        }),
        ContentType: "application/json",
      }),
    );
    stats.skippedSelfDomain++;
    return;
  }

  const inMsg = {
    direction: "in" as const,
    from: senderName,
    email: senderAddress,
    message: textBody,
    timestamp: now,
  };

  const existing = await findMatchingInquiry(s3, senderAddress, subject);

  let routedInquiryId: string;
  let action: "appended" | "created";

  if (existing) {
    routedInquiryId = existing.id;
    action = "appended";
    existing.status = "new";
    existing.updated = now;
    await Promise.all([
      s3.send(
        new PutObjectCommand({
          Bucket: BUCKET,
          Key: `inquiries/${existing.id}/messages/${ts}-in.json`,
          Body: JSON.stringify(inMsg),
          ContentType: "application/json",
        }),
      ),
      s3.send(
        new PutObjectCommand({
          Bucket: BUCKET,
          Key: `inquiries/${existing.id}/metadata.json`,
          Body: JSON.stringify(existing),
          ContentType: "application/json",
        }),
      ),
    ]);
    stats.appendedToInquiry++;
  } else {
    routedInquiryId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    action = "created";
    const meta: Inquiry = {
      id: routedInquiryId,
      from: senderName,
      email: senderAddress,
      org: "",
      type: "email",
      subject,
      status: "new",
      created: now,
      updated: now,
    };
    await Promise.all([
      s3.send(
        new PutObjectCommand({
          Bucket: BUCKET,
          Key: `inquiries/${routedInquiryId}/metadata.json`,
          Body: JSON.stringify(meta),
          ContentType: "application/json",
        }),
      ),
      s3.send(
        new PutObjectCommand({
          Bucket: BUCKET,
          Key: `inquiries/${routedInquiryId}/messages/${ts}-in.json`,
          Body: JSON.stringify(inMsg),
          ContentType: "application/json",
        }),
      ),
    ]);
    stats.createdInquiry++;
  }

  await s3.send(
    new PutObjectCommand({
      Bucket: BUCKET,
      Key: sidecarKey,
      Body: JSON.stringify({
        rawKey: key,
        routedAt: now,
        action,
        inquiryId: routedInquiryId,
        sender: senderAddress,
      }),
      ContentType: "application/json",
    }),
  );
}

async function listAllKeys(
  s3: ReturnType<typeof getS3Client>,
  prefix: string,
): Promise<string[]> {
  const keys: string[] = [];
  let token: string | undefined;
  do {
    const res = await s3.send(
      new ListObjectsV2Command({
        Bucket: BUCKET,
        Prefix: prefix,
        ContinuationToken: token,
      }),
    );
    (res.Contents || []).forEach((o) => o.Key && keys.push(o.Key));
    token = res.IsTruncated ? res.NextContinuationToken : undefined;
  } while (token);
  return keys;
}

export async function ingestIncoming(): Promise<IngestStats> {
  const s3 = getS3Client();
  const stats: IngestStats = {
    scanned: 0,
    alreadyProcessed: 0,
    appendedToInquiry: 0,
    createdInquiry: 0,
    skippedSelfDomain: 0,
    errors: 0,
  };

  const [incomingKeys, processedKeys] = await Promise.all([
    listAllKeys(s3, INCOMING_PREFIX),
    listAllKeys(s3, PROCESSED_PREFIX),
  ]);

  const processedBasenames = new Set(
    processedKeys.map((k) =>
      k.slice(PROCESSED_PREFIX.length).replace(/\.json$/, ""),
    ),
  );

  for (const key of incomingKeys) {
    stats.scanned++;
    const basename = key.slice(INCOMING_PREFIX.length);
    if (processedBasenames.has(basename)) {
      stats.alreadyProcessed++;
      continue;
    }
    try {
      await processOne(s3, key, stats);
    } catch (err) {
      console.error("Ingest error for", key, err);
      stats.errors++;
    }
  }

  return stats;
}
