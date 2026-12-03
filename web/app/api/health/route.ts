import { connection } from "next/server";

import { backendUrl } from "@/lib/backend";

export const maxDuration = 120;

export async function GET() {
  await connection();
  try {
    // A cold container loads the OCR and LayoutLMv3 models before answering.
    const res = await fetch(backendUrl("health"), {
      cache: "no-store",
      signal: AbortSignal.timeout(110_000),
    });
    return Response.json(await res.json(), { status: res.status });
  } catch {
    return Response.json({ status: "unavailable" }, { status: 503 });
  }
}
