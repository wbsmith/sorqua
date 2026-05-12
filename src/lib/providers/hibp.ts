import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { PutCommand, QueryCommand } from "@aws-sdk/lib-dynamodb";
import type { BreachRecord, SyncSummary } from "./types";

const HIBP_API = "https://haveibeenpwned.com/api/v3";

// HIBP API returns PascalCase
interface HibpBreach {
  Name: string;
  Title: string;
  Domain: string;
  BreachDate: string;
  AddedDate: string;
  ModifiedDate: string;
  PwnCount: number;
  Description: string;
  DataClasses: string[];
  IsVerified: boolean;
  IsSensitive: boolean;
  IsRetired: boolean;
  IsSpamList: boolean;
  IsMalware: boolean;
  LogoPath?: string;
}

export async function checkBreaches(email: string): Promise<HibpBreach[]> {
  const apiKey = process.env.HIBP_API_KEY;
  if (!apiKey) throw new Error("HIBP_API_KEY not configured");

  const res = await fetch(`${HIBP_API}/breachedaccount/${encodeURIComponent(email)}?truncateResponse=false`, {
    headers: {
      "hibp-api-key": apiKey,
      "user-agent": "sorqua.com",
    },
  });

  if (res.status === 404) return [];
  if (!res.ok) throw new Error(`HIBP API error: ${res.status}`);

  return res.json();
}

export async function syncBreaches(userId: string, email: string): Promise<SyncSummary> {
  const db = getDynamoDBClient();

  try {
    const breaches = await checkBreaches(email);

    for (const breach of breaches) {
      await db.send(new PutCommand({
        TableName: TABLE,
        Item: {
          PK: `USER#${userId}`,
          SK: `BREACH#${breach.Name}`,
          GSI1PK: `PROVIDER#hibp`,
          GSI1SK: `USER#${userId}`,
          provider: "hibp",
          type: "breach",
          name: breach.Name,
          title: breach.Title,
          domain: breach.Domain,
          breachDate: breach.BreachDate,
          addedDate: breach.AddedDate,
          modifiedDate: breach.ModifiedDate,
          pwnCount: breach.PwnCount,
          description: breach.Description,
          dataClasses: breach.DataClasses,
          isVerified: breach.IsVerified,
          isSensitive: breach.IsSensitive,
          isRetired: breach.IsRetired,
          isSpamList: breach.IsSpamList,
          isMalware: breach.IsMalware,
          logoPath: breach.LogoPath,
          updatedAt: new Date().toISOString(),
        },
      }));
    }

    const summary: SyncSummary = {
      provider: "hibp",
      type: "breach",
      itemCount: breaches.length,
      lastSyncAt: new Date().toISOString(),
      status: "success",
    };

    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `SUMMARY#hibp`,
        GSI1PK: `PROVIDER#hibp`,
        GSI1SK: `USER#${userId}`,
        ...summary,
        updatedAt: new Date().toISOString(),
      },
    }));

    return summary;
  } catch (error) {
    const summary: SyncSummary = {
      provider: "hibp",
      type: "breach",
      itemCount: 0,
      lastSyncAt: new Date().toISOString(),
      status: "error",
      error: error instanceof Error ? error.message : "Unknown error",
    };

    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `SUMMARY#hibp`,
        GSI1PK: `PROVIDER#hibp`,
        GSI1SK: `USER#${userId}`,
        ...summary,
        updatedAt: new Date().toISOString(),
      },
    }));

    return summary;
  }
}

export async function getBreaches(userId: string): Promise<BreachRecord[]> {
  const db = getDynamoDBClient();

  const result = await db.send(new QueryCommand({
    TableName: TABLE,
    KeyConditionExpression: "PK = :pk AND begins_with(SK, :sk)",
    ExpressionAttributeValues: {
      ":pk": `USER#${userId}`,
      ":sk": "BREACH#",
    },
  }));

  return (result.Items || []) as unknown as BreachRecord[];
}
