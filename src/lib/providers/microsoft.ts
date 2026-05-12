import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { PutCommand } from "@aws-sdk/lib-dynamodb";
import { storeConnection } from "./oauth";
import type { OAuthConfig, ProviderProfile, SyncSummary } from "./types";

export function getMicrosoftConfig(): OAuthConfig {
  return {
    provider: "microsoft",
    clientId: process.env.MICROSOFT_CLIENT_ID!,
    clientSecret: process.env.MICROSOFT_CLIENT_SECRET!,
    authUrl: "https://login.microsoftonline.com/consumers/oauth2/v2.0/authorize",
    tokenUrl: "https://login.microsoftonline.com/consumers/oauth2/v2.0/token",
    scopes: ["User.Read", "openid", "email", "profile"],
    profileUrl: "https://graph.microsoft.com/v1.0/me",
  };
}

export async function fetchProfile(accessToken: string): Promise<ProviderProfile> {
  const res = await fetch("https://graph.microsoft.com/v1.0/me", {
    headers: { Authorization: `Bearer ${accessToken}` },
  });

  if (!res.ok) throw new Error(`Microsoft profile fetch failed: ${res.status}`);

  const data = await res.json();
  return {
    id: data.id,
    name: data.displayName,
    email: data.mail || data.userPrincipalName,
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

    await storeConnection(userId, "microsoft", tokens, {
      name: profile.name,
      email: profile.email,
      microsoftId: profile.id,
    });

    const db = getDynamoDBClient();
    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `SUMMARY#microsoft`,
        GSI1PK: `PROVIDER#microsoft`,
        GSI1SK: `USER#${userId}`,
        provider: "microsoft",
        type: "summary",
        itemCount: 1,
        lastSyncAt: new Date().toISOString(),
        status: "success",
        updatedAt: new Date().toISOString(),
      },
    }));

    return {
      provider: "microsoft",
      type: "profile",
      itemCount: 1,
      lastSyncAt: new Date().toISOString(),
      status: "success",
    };
  } catch (error) {
    return {
      provider: "microsoft",
      type: "profile",
      itemCount: 0,
      lastSyncAt: new Date().toISOString(),
      status: "error",
      error: error instanceof Error ? error.message : "Unknown error",
    };
  }
}
