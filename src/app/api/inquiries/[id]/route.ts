import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/auth";
import {
  getS3Client,
  BUCKET,
  GetObjectCommand,
  PutObjectCommand,
  ListObjectsV2Command,
} from "@/lib/s3";

export async function GET(
  _request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const session = await auth();
  if (!session?.user) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  try {
    const { id } = await params;
    const s3 = getS3Client();

    // Get metadata
    const metaObj = await s3.send(
      new GetObjectCommand({
        Bucket: BUCKET,
        Key: `inquiries/${id}/metadata.json`,
      })
    );
    const metadata = JSON.parse(await metaObj.Body!.transformToString());

    // Non-admin users can only see their own inquiries
    if (session.user.role !== "admin" && metadata.email !== session.user.email) {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }

    // List messages
    const msgList = await s3.send(
      new ListObjectsV2Command({
        Bucket: BUCKET,
        Prefix: `inquiries/${id}/messages/`,
      })
    );

    const messageKeys = (msgList.Contents || [])
      .filter((obj) => obj.Key!.endsWith(".json"))
      .sort(
        (a, b) =>
          (a.LastModified?.getTime() || 0) - (b.LastModified?.getTime() || 0)
      );

    const messages = await Promise.all(
      messageKeys.map(async (obj) => {
        try {
          const msgObj = await s3.send(
            new GetObjectCommand({ Bucket: BUCKET, Key: obj.Key! })
          );
          return JSON.parse(await msgObj.Body!.transformToString());
        } catch {
          return null;
        }
      })
    );

    // Update status to "read" if it was "new" and viewer is admin
    if (metadata.status === "new" && session.user.role === "admin") {
      metadata.status = "read";
      metadata.updated = new Date().toISOString();
      await s3.send(
        new PutObjectCommand({
          Bucket: BUCKET,
          Key: `inquiries/${id}/metadata.json`,
          Body: JSON.stringify(metadata),
          ContentType: "application/json",
        })
      );
    }

    return NextResponse.json({
      ...metadata,
      messages: messages.filter(Boolean),
    });
  } catch (error) {
    console.error("Get inquiry error:", error);
    return NextResponse.json(
      { error: "Failed to load inquiry" },
      { status: 500 }
    );
  }
}

export async function PATCH(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const session = await auth();
  if (!session?.user || session.user.role !== "admin") {
    return NextResponse.json({ error: "Forbidden" }, { status: 403 });
  }

  try {
    const { id } = await params;
    const { status } = await request.json();
    const validStatuses = ["new", "read", "replied", "closed"];
    if (!validStatuses.includes(status)) {
      return NextResponse.json({ error: "Invalid status" }, { status: 400 });
    }

    const s3 = getS3Client();

    // Get current metadata
    const metaObj = await s3.send(
      new GetObjectCommand({
        Bucket: BUCKET,
        Key: `inquiries/${id}/metadata.json`,
      })
    );
    const metadata = JSON.parse(await metaObj.Body!.transformToString());

    // Update
    metadata.status = status;
    metadata.updated = new Date().toISOString();

    await s3.send(
      new PutObjectCommand({
        Bucket: BUCKET,
        Key: `inquiries/${id}/metadata.json`,
        Body: JSON.stringify(metadata),
        ContentType: "application/json",
      })
    );

    return NextResponse.json(metadata);
  } catch (error) {
    console.error("Update inquiry error:", error);
    return NextResponse.json(
      { error: "Failed to update inquiry" },
      { status: 500 }
    );
  }
}
