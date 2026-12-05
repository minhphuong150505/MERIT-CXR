"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

import { NAV_LINKS, REPO_URL } from "@/lib/site";
import { Close, Github, Menu } from "./icons";

function Wordmark() {
  return (
    <Link href="/" className="group inline-flex items-center gap-2.5" aria-label="MERIT-CXR home">
      <span
        aria-hidden
        className="grid size-8 place-items-center rounded-lg bg-accent text-paper shadow-[inset_0_-2px_0_rgb(0_0_0/0.18)]"
      >
        <svg viewBox="0 0 24 24" className="size-5" fill="none" stroke="currentColor" strokeWidth="1.6">
          <path d="M12 3.5v17" strokeLinecap="round" />
          <path d="M12 7c-2.2-1.6-6-1.4-6.8 2.2C4.4 13 5 17.4 7.6 18.3c1.9.6 3.6-1 4.4-2.9" strokeLinecap="round" />
          <path d="M12 7c2.2-1.6 6-1.4 6.8 2.2.8 3.8.2 8.2-2.4 9.1-1.9.6-3.6-1-4.4-2.9" strokeLinecap="round" />
        </svg>
      </span>
      <span className="font-display text-[1.15rem] font-semibold tracking-tight text-ink">MERIT-CXR</span>
    </Link>
  );
}

export function SiteHeader() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  const linkClass = (href: string) =>
    `rounded-md px-3 py-2 text-sm font-medium transition-colors ${
      pathname === href ? "text-accent-ink bg-accent-soft" : "text-ink-2 hover:text-ink hover:bg-paper-2"
    }`;

  return (
    <header className="sticky top-0 z-40 border-b border-line/80 bg-paper/85 backdrop-blur-md supports-[backdrop-filter]:bg-paper/75">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-5 sm:px-8">
        <Wordmark />
        <nav aria-label="Main" className="hidden items-center gap-1 md:flex">
          {NAV_LINKS.map((l) => (
            <Link key={l.href} href={l.href} className={linkClass(l.href)} aria-current={pathname === l.href ? "page" : undefined}>
              {l.label}
            </Link>
          ))}
          <a
            href={REPO_URL}
            className="ml-2 inline-flex items-center gap-2 rounded-md border border-line-strong bg-surface px-3 py-2 text-sm font-medium text-ink shadow-sm transition-colors hover:border-ink-2"
          >
            <Github className="size-4" />
            GitHub
          </a>
        </nav>
        <button
          type="button"
          className="inline-flex size-10 items-center justify-center rounded-md text-ink hover:bg-paper-2 md:hidden"
          aria-expanded={open}
          aria-controls="mobile-nav"
          aria-label={open ? "Close menu" : "Open menu"}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? <Close className="size-5" /> : <Menu className="size-5" />}
        </button>
      </div>
      {open ? (
        <nav id="mobile-nav" aria-label="Main" className="border-t border-line bg-paper px-5 pb-4 pt-2 md:hidden">
          <ul className="flex flex-col gap-1">
            {NAV_LINKS.map((l) => (
              <li key={l.href}>
                <Link
                  href={l.href}
                  className={`block ${linkClass(l.href)}`}
                  aria-current={pathname === l.href ? "page" : undefined}
                  onClick={() => setOpen(false)}
                >
                  {l.label}
                </Link>
              </li>
            ))}
            <li>
              <a href={REPO_URL} className="flex items-center gap-2 rounded-md px-3 py-2 text-sm font-medium text-ink-2 hover:bg-paper-2">
                <Github className="size-4" /> GitHub
              </a>
            </li>
          </ul>
        </nav>
      ) : null}
    </header>
  );
}
