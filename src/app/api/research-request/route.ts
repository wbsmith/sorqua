import { NextRequest, NextResponse } from "next/server";
import { SESClient, SendEmailCommand } from "@aws-sdk/client-ses";
import { getS3Client, BUCKET, PutObjectCommand } from "@/lib/s3";

export async function POST(request: NextRequest) {
  try {
    const { name, email, organization, role, paper } = await request.json();

    if (!name || !email || !paper) {
      return NextResponse.json(
        { error: "Name, email, and paper are required" },
        { status: 400 }
      );
    }

    const requestId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const now = new Date().toISOString();

    const metadata = {
      id: requestId,
      from: name,
      email,
      org: organization || "",
      role: role || "",
      paper,
      status: "new",
      created: now,
      updated: now,
    };

    const s3 = getS3Client();

    await s3.send(
      new PutObjectCommand({
        Bucket: BUCKET,
        Key: `paper-requests/${requestId}/metadata.json`,
        Body: JSON.stringify(metadata),
        ContentType: "application/json",
      })
    );

    const ses = new SESClient({
      region: process.env.SES_REGION || "us-east-1",
      credentials: {
        accessKeyId: process.env.SES_ACCESS_KEY_ID!,
        secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
      },
    });

    const paperTitle = paper.replace(/-/g, " ").replace(/\b\w/g, (c: string) => c.toUpperCase());

    await ses.send(
      new SendEmailCommand({
        Source: "hello@sorqua.com",
        Destination: { ToAddresses: ["hello@sorqua.com"] },
        ReplyToAddresses: [email],
        Message: {
          Subject: {
            Data: `[sorqua.com] Paper request: ${paperTitle} from ${name}`,
          },
          Body: {
            Html: {
              Data: `
                <h2>Paper Access Request</h2>
                <table style="border-collapse: collapse; width: 100%;">
                  <tr><td style="padding: 8px; font-weight: bold;">Name</td><td style="padding: 8px;">${name}</td></tr>
                  <tr><td style="padding: 8px; font-weight: bold;">Email</td><td style="padding: 8px;"><a href="mailto:${email}">${email}</a></td></tr>
                  <tr><td style="padding: 8px; font-weight: bold;">Organization</td><td style="padding: 8px;">${organization || "N/A"}</td></tr>
                  <tr><td style="padding: 8px; font-weight: bold;">Role</td><td style="padding: 8px;">${role || "N/A"}</td></tr>
                  <tr><td style="padding: 8px; font-weight: bold;">Paper</td><td style="padding: 8px;">${paperTitle}</td></tr>
                </table>
                <p><small>Request ID: ${requestId}</small></p>
              `,
            },
            Text: {
              Data: `Paper Access Request\n\nName: ${name}\nEmail: ${email}\nOrganization: ${organization || "N/A"}\nRole: ${role || "N/A"}\nPaper: ${paperTitle}\n\nRequest ID: ${requestId}`,
            },
          },
        },
      })
    );

    return NextResponse.json({ success: true, requestId });
  } catch (error) {
    console.error("Paper request error:", error);
    return NextResponse.json(
      { error: "Failed to submit request" },
      { status: 500 }
    );
  }
}
