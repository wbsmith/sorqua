import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { PutCommand } from "@aws-sdk/lib-dynamodb";
import { storeConnection } from "./oauth";
import type { OAuthConfig, ProviderProfile, SyncSummary } from "./types";

export function getAmazonConfig(): OAuthConfig {
  return {
    provider: "amazon",
    clientId: process.env.AMAZON_CLIENT_ID!,
    clientSecret: process.env.AMAZON_CLIENT_SECRET!,
    authUrl: "https://www.amazon.com/ap/oa",
    tokenUrl: "https://api.amazon.com/auth/O2/token",
    scopes: ["profile", "postal_code"],
    profileUrl: "https://api.amazon.com/user/profile",
  };
}

export async function fetchProfile(accessToken: string): Promise<ProviderProfile> {
  const res = await fetch("https://api.amazon.com/user/profile", {
    headers: { Authorization: `Bearer ${accessToken}` },
  });

  if (!res.ok) throw new Error(`Amazon profile fetch failed: ${res.status}`);

  const data = await res.json();
  return {
    id: data.user_id,
    name: data.name,
    email: data.email,
    raw: data,
  };
}

export async function syncData(
  userId: string,
  accessToken: string,
  tokens: { access_token: string; refresh_token?: string; expires_in?: number }
): Promise<SyncSummary> {
  try {
    const profile = await fetchProfile(accessToken);

    await storeConnection(userId, "amazon", tokens, {
      name: profile.name,
      email: profile.email,
      amazonId: profile.id,
      postalCode: profile.raw?.postal_code,
    });

    const db = getDynamoDBClient();
    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `SUMMARY#amazon`,
        GSI1PK: `PROVIDER#amazon`,
        GSI1SK: `USER#${userId}`,
        provider: "amazon",
        type: "summary",
        itemCount: 1,
        lastSyncAt: new Date().toISOString(),
        status: "success",
        updatedAt: new Date().toISOString(),
      },
    }));

    return {
      provider: "amazon",
      type: "profile",
      itemCount: 1,
      lastSyncAt: new Date().toISOString(),
      status: "success",
    };
  } catch (error) {
    return {
      provider: "amazon",
      type: "profile",
      itemCount: 0,
      lastSyncAt: new Date().toISOString(),
      status: "error",
      error: error instanceof Error ? error.message : "Unknown error",
    };
  }
}
