import { handlers } from "@/auth";
import { NextRequest } from "next/server";

// Amplify SSR Lambda receives requests with req.url pointing to
// localhost:3000 internally. Rewrite to the actual host so Auth.js
// constructs correct OAuth redirect_uri for token exchange.
function fixUrl(req: NextRequest): NextRequest {
  const host = req.headers.get("x-forwarded-host") || req.headers.get("host");
  const proto = req.headers.get("x-forwarded-proto") || "https";
  if (host && host !== "localhost:3000") {
    const url = new URL(req.url);
    url.hostname = host;
    url.port = "";
    url.protocol = proto;
    return new NextRequest(url, req);
  }
  return req;
}

async function GET(req: NextRequest) {
  return handlers.GET(fixUrl(req));
}

async function POST(req: NextRequest) {
  return handlers.POST(fixUrl(req));
}

export { GET, POST };
