import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/auth";
import { deleteProviderData } from "@/lib/providers";

export async function DELETE(
  _req: NextRequest,
  { params }: { params: Promise<{ provider: string }> }
) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { provider } = await params;
  const validProviders = ["google", "meta", "microsoft", "amazon", "tiktok"];
  if (!validProviders.includes(provider)) {
    return NextResponse.json({ error: "Invalid provider" }, { status: 400 });
  }

  try {
    await deleteProviderData(session.user.id, provider);
    return NextResponse.json({ success: true });
  } catch (error) {
    console.error("Delete provider data error:", error instanceof Error ? error.message : error);
    return NextResponse.json({ error: "Failed to delete provider data" }, { status: 500 });
  }
}
