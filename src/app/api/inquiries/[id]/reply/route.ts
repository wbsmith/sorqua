import { NextRequest, NextResponse } from "next/server";
import { SESClient, SendEmailCommand } from "@aws-sdk/client-ses";
import { auth } from "@/auth";
import { getS3Client, BUCKET, PutObjectCommand, GetObjectCommand } from "@/lib/s3";

export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const session = await auth();
  if (!session?.user || session.user.role !== "admin") {
    return NextResponse.json({ error: "Forbidden" }, { status: 403 });
  }

  try {
    const { id } = await params;
    const { message } = await request.json();

    if (!message?.trim()) {
      return NextResponse.json(
        { error: "Message is required" },
        { status: 400 }
      );
    }

    const s3 = getS3Client();

    // Get inquiry metadata for recipient info
    const metaObj = await s3.send(
      new GetObjectCommand({
        Bucket: BUCKET,
        Key: `inquiries/${id}/metadata.json`,
      })
    );
    const metadata = JSON.parse(await metaObj.Body!.transformToString());

    // Send email via SES
    const ses = new SESClient({
      region: process.env.SES_REGION || "us-east-1",
      credentials: {
        accessKeyId: process.env.SES_ACCESS_KEY_ID!,
        secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
      },
    });

    await ses.send(
      new SendEmailCommand({
        Source: '"Real Intelligence · sorqua" <hello@sorqua.com>',
        Destination: { ToAddresses: [metadata.email] },
        Message: {
          Subject: { Data: `Re: ${metadata.subject}` },
          Body: {
            Html: {
              Data: `<div style="font-family: sans-serif;">${message.replace(/\n/g, "<br>")}</div>`,
            },
            Text: { Data: message },
          },
        },
      })
    );

    // Store outgoing message in S3
    const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    const outMsg = {
      direction: "out",
      from: session.user.email,
      to: metadata.email,
      message,
      timestamp: new Date().toISOString(),
    };

    await s3.send(
      new PutObjectCommand({
        Bucket: BUCKET,
        Key: `inquiries/${id}/messages/${timestamp}-out.json`,
        Body: JSON.stringify(outMsg),
        ContentType: "application/json",
      })
    );

    // Update inquiry status to "replied"
    metadata.status = "replied";
    metadata.updated = new Date().toISOString();
    await s3.send(
      new PutObjectCommand({
        Bucket: BUCKET,
        Key: `inquiries/${id}/metadata.json`,
        Body: JSON.stringify(metadata),
        ContentType: "application/json",
      })
    );

    return NextResponse.json({ success: true });
  } catch (error) {
    console.error("Reply error:", error);
    const detail = error instanceof Error ? error.message : String(error);
    const code = error instanceof Error ? error.name : undefined;
    return NextResponse.json(
      { error: "Failed to send reply", detail, code },
      { status: 500 }
    );
  }
}
