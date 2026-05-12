import { NextRequest, NextResponse } from "next/server";
import { SESClient, SendEmailCommand } from "@aws-sdk/client-ses";
import { getS3Client, BUCKET, PutObjectCommand } from "@/lib/s3";

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const { name, email, organization, audienceType, message } = body;

    if (!name || !email || !message) {
      return NextResponse.json(
        { error: "Name, email, and message are required" },
        { status: 400 }
      );
    }

    const region = process.env.SES_REGION || "us-east-1";

    // Create inquiry in S3
    const inquiryId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const now = new Date().toISOString();
    const subject = `${audienceType || "General"} inquiry from ${name}`;

    const metadata = {
      id: inquiryId,
      from: name,
      email,
      org: organization || "",
      type: audienceType || "general",
      subject,
      status: "new",
      created: now,
      updated: now,
    };

    const incomingMessage = {
      direction: "in",
      from: name,
      email,
      message,
      timestamp: now,
    };

    const s3 = getS3Client();

    await Promise.all([
      s3.send(
        new PutObjectCommand({
          Bucket: BUCKET,
          Key: `inquiries/${inquiryId}/metadata.json`,
          Body: JSON.stringify(metadata),
          ContentType: "application/json",
        })
      ),
      s3.send(
        new PutObjectCommand({
          Bucket: BUCKET,
          Key: `inquiries/${inquiryId}/messages/${now.replace(/[:.]/g, "-")}-in.json`,
          Body: JSON.stringify(incomingMessage),
          ContentType: "application/json",
        })
      ),
    ]);

    // Send notification email via SES
    const ses = new SESClient({
      region,
      credentials: {
        accessKeyId: process.env.SES_ACCESS_KEY_ID!,
        secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
      },
    });

    const htmlBody = `
      <h2>New Contact Form Submission</h2>
      <table style="border-collapse: collapse; width: 100%;">
        <tr><td style="padding: 8px; font-weight: bold;">Name</td><td style="padding: 8px;">${name}</td></tr>
        <tr><td style="padding: 8px; font-weight: bold;">Email</td><td style="padding: 8px;"><a href="mailto:${email}">${email}</a></td></tr>
        <tr><td style="padding: 8px; font-weight: bold;">Organization</td><td style="padding: 8px;">${organization || "N/A"}</td></tr>
        <tr><td style="padding: 8px; font-weight: bold;">Audience Type</td><td style="padding: 8px;">${audienceType || "Not specified"}</td></tr>
      </table>
      <h3>Message</h3>
      <p>${message.replace(/\n/g, "<br>")}</p>
      <hr>
      <p><small>Inquiry ID: ${inquiryId} — <a href="https://sorqua.com/dashboard/inquiries/${inquiryId}">View in Dashboard</a></small></p>
    `;

    const textBody = `New Contact Form Submission\n\nName: ${name}\nEmail: ${email}\nOrganization: ${organization || "N/A"}\nAudience Type: ${audienceType || "Not specified"}\n\nMessage:\n${message}\n\nInquiry ID: ${inquiryId}`;

    await ses.send(
      new SendEmailCommand({
        Source: "hello@sorqua.com",
        Destination: {
          ToAddresses: ["hello@sorqua.com"],
        },
        ReplyToAddresses: [email],
        Message: {
          Subject: { Data: `[sorqua.com Contact] ${subject}` },
          Body: {
            Html: { Data: htmlBody },
            Text: { Data: textBody },
          },
        },
      })
    );

    return NextResponse.json({ success: true, inquiryId });
  } catch (error) {
    console.error("Contact form error:", error);
    return NextResponse.json(
      { error: "Failed to send message" },
      { status: 500 }
    );
  }
}
