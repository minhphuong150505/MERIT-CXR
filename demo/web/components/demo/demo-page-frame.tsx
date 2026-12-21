import Link from "next/link";
import type { ReactNode } from "react";

import { ArrowRight } from "@/components/icons";
import { ETHICS_URL } from "@/lib/site";

// The live demo is invite-only, so public pages do not advertise it: only the live page itself
// shows its tab, and the illustrative page keeps one small "Have an invite code?" line.
const links = [
  { href: "/demo/cases", label: "Illustrative cases", mode: "cases" },
  { href: "/demo/live", label: "Live inference", mode: "live" },
] as const;

export function InviteLine() {
  return (
    <p className="mt-10 text-center text-xs text-muted">
      <Link href="/demo/live" className="underline underline-offset-2 hover:text-ink">Have an invite code?</Link>
    </p>
  );
}

export function DemoPageFrame({ mode, title, description, children }: {
  mode: "cases" | "live";
  title: string;
  description: string;
  children: ReactNode;
}) {
  return (
    <div className="mx-auto max-w-6xl px-5 pb-20 pt-7 sm:px-8 md:pt-10">
      <nav aria-label="Demo" className="flex flex-wrap items-center justify-between gap-x-5 gap-y-3 border-b border-line pb-3">
        <Link href="/demo" className="inline-flex min-h-11 items-center gap-2 text-sm font-medium text-accent hover:underline">
          <ArrowRight aria-hidden="true" className="size-4 rotate-180" /> All demos
        </Link>
        <ul className="flex flex-wrap gap-1.5">
          {links.filter((link) => link.mode === "cases" || mode === "live").map((link) => (
            <li key={link.mode}>
              <Link href={link.href} aria-current={link.mode === mode ? "page" : undefined}
                className={`inline-flex min-h-11 items-center rounded-lg px-3 text-sm font-semibold ${link.mode === mode
                  ? "bg-accent-soft text-accent-ink" : "text-ink-2 hover:bg-paper-2 hover:text-ink"}`}>
                {link.label}
              </Link>
            </li>
          ))}
        </ul>
      </nav>
      <header className="mt-8 max-w-3xl sm:mt-10">
        <h1 className="font-display text-4xl font-medium text-ink sm:text-5xl">{title}</h1>
        <p className="mt-3 text-base leading-relaxed text-ink-2 sm:text-lg">{description}</p>
      </header>
      <aside aria-label="Research use"
        className="mt-5 rounded-lg border border-unc-line bg-unc-bg px-4 py-3 text-sm leading-relaxed text-unc">
        {mode === "cases"
          ? "The educational X-rays are from Wikimedia Commons. The findings and reports are illustrative."
          : "For research use only. Upload only chest X-rays with all identifying information removed."}{" "}
        <a href={ETHICS_URL} className="font-semibold underline underline-offset-2">Ethics statement</a>
      </aside>
      <div className="mt-7 sm:mt-9">{children}</div>
      {mode === "cases" ? <InviteLine /> : null}
    </div>
  );
}
