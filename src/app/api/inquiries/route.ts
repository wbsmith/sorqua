import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/auth";
import { getS3Client, BUCKET, ListObjectsV2Command, GetObjectCommand } from "@/lib/s3";

export async function GET(request: NextRequest) {
  const session = await auth();
  if (!session?.user) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  try {
    const s3 = getS3Client();
    const { searchParams } = new URL(request.url);
    const statusFilter = searchParams.get("status");

    // List all inquiry metadata files
    const listResult = await s3.send(
      new ListObjectsV2Command({
        Bucket: BUCKET,
        Prefix: "inquiries/",
        Delimiter: "/",
      })
    );

    const prefixes = listResult.CommonPrefixes || [];
    if (prefixes.length === 0) {
      return NextResponse.json({ inquiries: [] });
    }

    // Fetch metadata for each inquiry
    const inquiries = await Promise.all(
      prefixes.map(async (prefix) => {
        try {
          const key = `${prefix.Prefix}metadata.json`;
          const obj = await s3.send(
            new GetObjectCommand({ Bucket: BUCKET, Key: key })
          );
          const raw = await obj.Body!.transformToString();
          return JSON.parse(raw);
        } catch {
          return null;
        }
      })
    );

    let filtered = inquiries.filter(Boolean);

    // For non-admin users, only show their own inquiries
    if (session.user.role !== "admin") {
      filtered = filtered.filter(
        (inq) => inq.email === session.user.email
      );
    }

    // Apply status filter
    if (statusFilter) {
      filtered = filtered.filter((inq) => inq.status === statusFilter);
    }

    // Sort newest first
    filtered.sort(
      (a, b) =>
        new Date(b.created).getTime() - new Date(a.created).getTime()
    );

    return NextResponse.json({ inquiries: filtered });
  } catch (error) {
    console.error("List inquiries error:", error);
    return NextResponse.json(
      { error: "Failed to load inquiries" },
      { status: 500 }
    );
  }
}
