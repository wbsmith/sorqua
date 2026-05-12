import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { PutCommand } from "@aws-sdk/lib-dynamodb";
import { storeConnection } from "./oauth";
import type { OAuthConfig, ProviderProfile, SyncSummary } from "./types";

export function getMetaConfig(): OAuthConfig {
  return {
    provider: "meta",
    clientId: process.env.META_CLIENT_ID!,
    clientSecret: process.env.META_CLIENT_SECRET!,
    authUrl: "https://www.facebook.com/v22.0/dialog/oauth",
    tokenUrl: "https://graph.facebook.com/v22.0/oauth/access_token",
    scopes: ["public_profile", "email"],
    profileUrl: "https://graph.facebook.com/me",
  };
}

export async function fetchProfile(accessToken: string): Promise<ProviderProfile> {
  const res = await fetch(
    `https://graph.facebook.com/me?fields=id,name,email,picture.type(large)&access_token=${accessToken}`
  );

  if (!res.ok) throw new Error(`Meta profile fetch failed: ${res.status}`);

  const data = await res.json();
  return {
    id: data.id,
    name: data.name,
    email: data.email,
    picture: data.picture?.data?.url,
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

    await storeConnection(userId, "meta", tokens, {
      name: profile.name,
      email: profile.email,
      picture: profile.picture,
      metaId: profile.id,
    });

    const db = getDynamoDBClient();
    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `SUMMARY#meta`,
        GSI1PK: `PROVIDER#meta`,
        GSI1SK: `USER#${userId}`,
        provider: "meta",
        type: "summary",
        itemCount: 1,
        lastSyncAt: new Date().toISOString(),
        status: "success",
        updatedAt: new Date().toISOString(),
      },
    }));

    return {
      provider: "meta",
      type: "profile",
      itemCount: 1,
      lastSyncAt: new Date().toISOString(),
      status: "success",
    };
  } catch (error) {
    return {
      provider: "meta",
      type: "profile",
      itemCount: 0,
      lastSyncAt: new Date().toISOString(),
      status: "error",
      error: error instanceof Error ? error.message : "Unknown error",
    };
  }
}
