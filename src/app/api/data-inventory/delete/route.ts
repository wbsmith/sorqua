import { NextResponse } from "next/server";
import { auth } from "@/auth";
import { deleteAllUserData } from "@/lib/providers";

export async function DELETE() {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  try {
    const count = await deleteAllUserData(session.user.id);
    return NextResponse.json({ success: true, deletedCount: count });
  } catch (error) {
    console.error("Delete all data error:", error instanceof Error ? error.message : error);
    return NextResponse.json({ error: "Failed to delete data" }, { status: 500 });
  }
}
