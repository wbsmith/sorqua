import { getGoogleConfig, syncData as syncGoogle } from "./google";
import { getMetaConfig, syncData as syncMeta } from "./meta";
import { getMicrosoftConfig, syncData as syncMicrosoft } from "./microsoft";
import { getAmazonConfig, syncData as syncAmazon } from "./amazon";
import { getTikTokConfig, syncData as syncTikTok } from "./tiktok";
import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { QueryCommand, DeleteCommand } from "@aws-sdk/lib-dynamodb";
import type { OAuthConfig, ProviderName, SyncSummary } from "./types";

export const PROVIDER_DISPLAY: Record<string, { label: string; color: string; description: string }> = {
  google: { label: "Google", color: "#4285F4", description: "Email, profile, contacts" },
  meta: { label: "Meta", color: "#1877F2", description: "Profile, friends, activity" },
  microsoft: { label: "Microsoft", color: "#00A4EF", description: "Email, profile, documents" },
  amazon: { label: "Amazon", color: "#FF9900", description: "Profile, orders, addresses" },
  tiktok: { label: "TikTok", color: "#000000", description: "Profile, videos, stats" },
  hibp: { label: "Have I Been Pwned", color: "#E53E3E", description: "Breach monitoring" },
};

export const OAUTH_PROVIDERS = ["google", "meta", "microsoft", "amazon", "tiktok"] as const;

export function getProviderConfig(provider: string): OAuthConfig {
  switch (provider) {
    case "google": return getGoogleConfig();
    case "meta": return getMetaConfig();
    case "microsoft": return getMicrosoftConfig();
    case "amazon": return getAmazonConfig();
    case "tiktok": return getTikTokConfig();
    default: throw new Error(`Unknown provider: ${provider}`);
  }
}

export function syncProviderData(
  provider: string,
  userId: string,
  accessToken: string,
  tokens: { access_token: string; refresh_token?: string; expires_in?: number }
): Promise<SyncSummary> {
  switch (provider) {
    case "google": return syncGoogle(userId, accessToken, tokens);
    case "meta": return syncMeta(userId, accessToken, tokens);
    case "microsoft": return syncMicrosoft(userId, accessToken, tokens);
    case "amazon": return syncAmazon(userId, accessToken, tokens);
    case "tiktok": return syncTikTok(userId, accessToken, tokens);
    default: throw new Error(`Unknown provider: ${provider}`);
  }
}

export async function getUserConnections(userId: string) {
  const db = getDynamoDBClient();

  const result = await db.send(new QueryCommand({
    TableName: TABLE,
    KeyConditionExpression: "PK = :pk AND begins_with(SK, :sk)",
    ExpressionAttributeValues: {
      ":pk": `USER#${userId}`,
      ":sk": "CONNECTION#",
    },
  }));

  return (result.Items || []).map((item) => ({
    provider: item.provider as ProviderName,
    status: item.status as string,
    connectedAt: item.connectedAt as string,
    lastSyncAt: item.lastSyncAt as string,
  }));
}

export async function getUserProfiles(userId: string) {
  const db = getDynamoDBClient();

  const result = await db.send(new QueryCommand({
    TableName: TABLE,
    KeyConditionExpression: "PK = :pk AND begins_with(SK, :sk)",
    ExpressionAttributeValues: {
      ":pk": `USER#${userId}`,
      ":sk": "PROFILE#",
    },
  }));

  return result.Items || [];
}

export async function getUserSummaries(userId: string) {
  const db = getDynamoDBClient();

  const result = await db.send(new QueryCommand({
    TableName: TABLE,
    KeyConditionExpression: "PK = :pk AND begins_with(SK, :sk)",
    ExpressionAttributeValues: {
      ":pk": `USER#${userId}`,
      ":sk": "SUMMARY#",
    },
  }));

  return result.Items || [];
}

export async function disconnectProvider(userId: string, provider: string) {
  const db = getDynamoDBClient();

  await db.send(new DeleteCommand({
    TableName: TABLE,
    Key: { PK: `USER#${userId}`, SK: `CONNECTION#${provider}` },
  }));
}

export async function deleteProviderData(userId: string, provider: string) {
  const db = getDynamoDBClient();

  const keys = [
    { PK: `USER#${userId}`, SK: `CONNECTION#${provider}` },
    { PK: `USER#${userId}`, SK: `PROFILE#${provider}` },
    { PK: `USER#${userId}`, SK: `SUMMARY#${provider}` },
  ];

  await Promise.all(
    keys.map((Key) => db.send(new DeleteCommand({ TableName: TABLE, Key })))
  );
}

export async function deleteAllUserData(userId: string): Promise<number> {
  const db = getDynamoDBClient();

  // Query all items for this user
  const result = await db.send(new QueryCommand({
    TableName: TABLE,
    KeyConditionExpression: "PK = :pk",
    ExpressionAttributeValues: {
      ":pk": `USER#${userId}`,
    },
    ProjectionExpression: "PK, SK",
  }));

  const items = result.Items || [];
  if (items.length === 0) return 0;

  // Delete all items (DynamoDB BatchWrite has 25-item limit, but DeleteCommand is simpler here)
  await Promise.all(
    items.map((item) =>
      db.send(new DeleteCommand({
        TableName: TABLE,
        Key: { PK: item.PK, SK: item.SK },
      }))
    )
  );

  return items.length;
}
