import { NextResponse } from "next/server";
import { auth } from "@/auth";
import { getUploadUrl, isValidProvider } from "@/lib/upload";

export async function POST(req: Request) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const body = await req.json();
  const { provider } = body;

  if (!provider || !isValidProvider(provider)) {
    return NextResponse.json(
      { error: "Invalid provider. Must be one of: google, meta, microsoft, amazon, tiktok" },
      { status: 400 }
    );
  }

  try {
    const { url, key } = await getUploadUrl(session.user.id, provider);
    return NextResponse.json({ url, key });
  } catch (error) {
    console.error("Upload URL error:", error instanceof Error ? error.message : error);
    return NextResponse.json({ error: "Failed to generate upload URL" }, { status: 500 });
  }
}
