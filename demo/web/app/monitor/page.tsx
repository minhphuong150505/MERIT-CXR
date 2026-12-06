import { notFound } from "next/navigation";
import { connection } from "next/server";
import { Suspense } from "react";

import { Monitor } from "./monitor";

async function PrivateMonitor() {
  await connection();
  if (process.env.MERIT_DASHBOARD_ENABLED !== "1") notFound();
  return <Monitor />;
}

export default function MonitorPage() {
  return <Suspense fallback={null}><PrivateMonitor /></Suspense>;
}
