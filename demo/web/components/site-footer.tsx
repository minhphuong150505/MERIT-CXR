import Link from "next/link";

import { ETHICS_URL, LICENSE_URL, NOTICES_URL, REPO_URL } from "@/lib/site";

export function SiteFooter() {
  return (
    <footer className="mt-auto border-t border-line bg-paper-2/60">
      <div className="mx-auto grid max-w-6xl gap-10 px-5 py-12 sm:px-8 md:grid-cols-[1.4fr_1fr_1fr]">
        <div className="max-w-sm">
          <p className="font-display text-lg font-semibold">MERIT-CXR</p>
          <p className="mt-2 text-sm leading-6 text-muted">
            A research prototype from the University of Information Technology (UIT), Vietnam National
            University Ho Chi Minh City. Not a medical device.
          </p>
        </div>
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">Project</p>
          <ul className="mt-3 space-y-2 text-sm">
            <li><Link className="text-ink-2 hover:text-ink hover:underline" href="/demo">Demo</Link></li>
            <li><Link className="text-ink-2 hover:text-ink hover:underline" href="/results">Results</Link></li>
            <li><Link className="text-ink-2 hover:text-ink hover:underline" href="/about">About &amp; team</Link></li>
            <li><a className="text-ink-2 hover:text-ink hover:underline" href={REPO_URL}>Source on GitHub</a></li>
          </ul>
        </div>
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">Terms</p>
          <ul className="mt-3 space-y-2 text-sm">
            <li><a className="text-ink-2 hover:text-ink hover:underline" href={LICENSE_URL}>MIT License</a></li>
            <li><a className="text-ink-2 hover:text-ink hover:underline" href={NOTICES_URL}>Third-party notices</a></li>
            <li><a className="text-ink-2 hover:text-ink hover:underline" href={ETHICS_URL}>Ethics &amp; intended use</a></li>
          </ul>
        </div>
      </div>
      <div className="border-t border-line">
        <p className="mx-auto max-w-6xl px-5 py-5 text-xs leading-5 text-muted sm:px-8">
          © 2026 Nguyen Minh Phuong, Le Nguyen Gia Han, Duong Phi Long and UIT (VNU-HCM). Code under the MIT
          License; third-party components keep their own terms. Built on META-CXR (Edirisinghe et al., IEEE
          Access 2025).
        </p>
      </div>
    </footer>
  );
}
