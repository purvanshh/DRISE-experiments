import { ACCEPTED_TYPES, MAX_UPLOAD_BYTES, backendUrl } from "@/lib/backend";

export const maxDuration = 300;

export async function POST(request: Request) {
  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return Response.json({ error: "Expected a multipart form with a file." }, { status: 400 });
  }

  const file = form.get("file");
  if (!(file instanceof File)) {
    return Response.json({ error: "No file was attached." }, { status: 400 });
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return Response.json({ error: "Files must be 4 MB or smaller." }, { status: 413 });
  }
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return Response.json({ error: "Use a PDF, PNG, JPEG or TIFF file." }, { status: 415 });
  }

  const upstream = new FormData();
  upstream.append("file", file, file.name);

  try {
    const res = await fetch(backendUrl("parse-document?debug=true"), {
      method: "POST",
      body: upstream,
      signal: AbortSignal.timeout(290_000),
    });
    const payload = await res.json().catch(() => ({ error: "The parser returned an invalid response." }));
    return Response.json(payload, { status: res.status });
  } catch {
    return Response.json(
      { error: "The parser did not answer. It may be starting up; try again in a minute." },
      { status: 504 },
    );
  }
}
