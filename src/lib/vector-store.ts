import { RDSDataClient, ExecuteStatementCommand } from "@aws-sdk/client-rds-data";
import { generateEmbedding } from "./embeddings";

function getRDSClient() {
  return new RDSDataClient({
    region: process.env.SES_REGION || "us-east-1",
    credentials: {
      accessKeyId: process.env.SES_ACCESS_KEY_ID!,
      secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
    },
  });
}

function getClusterArn() {
  return process.env.AURORA_CLUSTER_ARN!;
}

function getSecretArn() {
  return process.env.AURORA_SECRET_ARN!;
}

function getDatabase() {
  return process.env.AURORA_DATABASE || "sorqua";
}

export async function storeEmbedding(
  userId: string,
  provider: string,
  contentType: string,
  contentText: string,
  embedding: number[],
  metadata?: Record<string, unknown>
): Promise<void> {
  const client = getRDSClient();
  const vectorStr = `[${embedding.join(",")}]`;

  await client.send(new ExecuteStatementCommand({
    resourceArn: getClusterArn(),
    secretArn: getSecretArn(),
    database: getDatabase(),
    sql: `INSERT INTO embeddings (user_id, provider, content_type, content_text, embedding, metadata)
          VALUES (:user_id, :provider, :content_type, :content_text, :embedding::vector, :metadata::jsonb)
          ON CONFLICT (id) DO NOTHING`,
    parameters: [
      { name: "user_id", value: { stringValue: userId } },
      { name: "provider", value: { stringValue: provider } },
      { name: "content_type", value: { stringValue: contentType } },
      { name: "content_text", value: { stringValue: contentText } },
      { name: "embedding", value: { stringValue: vectorStr } },
      { name: "metadata", value: { stringValue: JSON.stringify(metadata || {}) } },
    ],
  }));
}

export async function queryByText(
  userId: string,
  queryText: string,
  limit: number = 10
): Promise<Array<{ contentType: string; contentText: string; provider: string; similarity: number; metadata: Record<string, unknown> }>> {
  const client = getRDSClient();
  const embedding = await generateEmbedding(queryText);
  const vectorStr = `[${embedding.join(",")}]`;

  const result = await client.send(new ExecuteStatementCommand({
    resourceArn: getClusterArn(),
    secretArn: getSecretArn(),
    database: getDatabase(),
    sql: `SELECT content_type, content_text, provider, metadata,
            1 - (embedding <=> :embedding::vector) AS similarity
          FROM embeddings
          WHERE user_id = :user_id
          ORDER BY embedding <=> :embedding::vector
          LIMIT :limit`,
    parameters: [
      { name: "user_id", value: { stringValue: userId } },
      { name: "embedding", value: { stringValue: vectorStr } },
      { name: "limit", value: { longValue: limit } },
    ],
  }));

  return (result.records || []).map((row) => ({
    contentType: row[0]?.stringValue || "",
    contentText: row[1]?.stringValue || "",
    provider: row[2]?.stringValue || "",
    metadata: JSON.parse(row[3]?.stringValue || "{}"),
    similarity: row[4]?.doubleValue || 0,
  }));
}
