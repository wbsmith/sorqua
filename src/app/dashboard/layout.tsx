import { redirect } from "next/navigation";
import { auth } from "@/auth";
import DashboardSidebar from "@/components/layout/DashboardSidebar";
import DashboardTopBar from "@/components/layout/DashboardTopBar";
import IdleTimeout from "@/components/layout/IdleTimeout";

export default async function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const session = await auth();

  if (!session?.user) {
    redirect("/login");
  }

  const user = {
    name: session.user.name || session.user.email?.split("@")[0] || "User",
    email: session.user.email || "",
    role: session.user.role || "user",
  };

  return (
    <div className="flex min-h-screen">
      <IdleTimeout />
      <DashboardSidebar user={user} />
      <div className="flex-1 flex flex-col">
        <DashboardTopBar user={user} />
        <main className="flex-1 p-6 bg-background overflow-y-auto">
          {children}
        </main>
      </div>
    </div>
  );
}
