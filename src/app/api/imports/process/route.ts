import { NextResponse } from "next/server";
import { auth } from "@/auth";
import { isValidProvider, type ImportProvider } from "@/lib/upload";
import { processUpload } from "@/lib/import/zip-processor";
import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { PutCommand } from "@aws-sdk/lib-dynamodb";

export async function POST(req: Request) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const body = await req.json();
  const { provider, s3Key } = body;

  if (!provider || !isValidProvider(provider)) {
    return NextResponse.json(
      { error: "Invalid provider" },
      { status: 400 }
    );
  }

  if (!s3Key || typeof s3Key !== "string") {
    return NextResponse.json(
      { error: "Missing s3Key" },
      { status: 400 }
    );
  }

  // Verify the s3Key belongs to this user
  const userId = session.user.id;
  if (!s3Key.startsWith(`imports/${userId}/`)) {
    return NextResponse.json(
      { error: "Invalid s3Key" },
      { status: 403 }
    );
  }

  try {
    const result = await processUpload(userId, provider as ImportProvider, s3Key);
    const now = new Date().toISOString();
    const db = getDynamoDBClient();

    // Store connection record
    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `CONNECTION#${result.provider}`,
        GSI1PK: `PROVIDER#${result.provider}`,
        GSI1SK: `USER#${userId}`,
        provider: result.provider,
        type: "connection",
        connectionType: "import",
        status: "connected",
        connectedAt: now,
        lastSyncAt: now,
        updatedAt: now,
      },
    }));

    // Store profile record
    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `PROFILE#${result.provider}`,
        GSI1PK: `PROVIDER#${result.provider}`,
        GSI1SK: `USER#${userId}`,
        provider: result.provider,
        type: "profile",
        connectionType: "import",
        ...result.profile,
        categories: result.categories,
        updatedAt: now,
      },
    }));

    // Store summary record
    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `SUMMARY#${result.provider}`,
        GSI1PK: `PROVIDER#${result.provider}`,
        GSI1SK: `USER#${userId}`,
        provider: result.provider,
        type: "summary",
        connectionType: "import",
        itemCount: result.itemCount,
        categories: result.categories,
        lastSyncAt: now,
        status: "success",
        updatedAt: now,
      },
    }));

    return NextResponse.json({
      success: true,
      provider: result.provider,
      profile: result.profile,
      categories: result.categories,
      itemCount: result.itemCount,
    });
  } catch (error) {
    console.error("Import processing error:", error instanceof Error ? error.message : error);
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Failed to process import" },
      { status: 500 }
    );
  }
}
