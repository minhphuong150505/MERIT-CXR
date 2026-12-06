export async function GET(request: Request) {
  if (process.env.MERIT_DASHBOARD_ENABLED !== "1") return new Response(null, { status: 404 });
  const base = process.env.MERIT_MONITOR_API_URL;
  const token = process.env.MERIT_MONITOR_TOKEN;
  if (!base || !token) return new Response(null, { status: 503 });
  try {
    const upstream = await fetch(`${base.replace(/\/+$/, "")}/api/monitor`, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
      redirect: "error",
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(4000)]),
    });
    if (upstream.ok) {
      return Response.json(await upstream.json(), { headers: { "Cache-Control": "no-store" } });
    }
  } catch {
    // The dashboard preserves the last successful snapshot on a transient failure.
  }
  return new Response(null, { status: 503 });
}
