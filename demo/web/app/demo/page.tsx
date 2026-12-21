import type { Metadata } from "next";
import Link from "next/link";
import { redirect } from "next/navigation";
import { Suspense } from "react";

import { InviteLine } from "@/components/demo/demo-page-frame";
import { ArrowRight } from "@/components/icons";

export const metadata: Metadata = {
  title: "Demo",
  description: "Browse illustrative chest X-ray cases with example MERIT-CXR findings and reports.",
};

async function LinkedCase({ searchParams }: {
  searchParams: Promise<{ case?: string | string[] }>;
}) {
  const { case: requested } = await searchParams;
  const id = Array.isArray(requested) ? requested[0] : requested;
  if (id) redirect(`/demo/cases?case=${encodeURIComponent(id)}`);
  return null;
}

const caseImages = ["/cases/clear-chest.jpg", "/cases/effusion-basal.jpg", "/cases/lobar-pneumonia.jpg"];
const card = "group flex h-full flex-col overflow-hidden rounded-2xl border border-line bg-surface shadow-card transition-colors hover:border-accent";

export default function DemoPage({ searchParams }: {
  searchParams: Promise<{ case?: string | string[] }>;
}) {
  return (
    <div className="mx-auto max-w-6xl px-5 pb-20 pt-12 sm:px-8 sm:pt-16 lg:pt-20">
      <Suspense fallback={null}><LinkedCase searchParams={searchParams} /></Suspense>
      <header className="mx-auto mb-9 max-w-2xl text-center sm:mb-12">
        <h1 className="font-display text-4xl font-medium text-ink sm:text-6xl">Try MERIT-CXR</h1>
        <p className="mt-4 text-base leading-relaxed text-ink-2 sm:text-lg">
          Explore the three-class findings table and the report format with a sample case.
        </p>
      </header>

      <ul aria-label="Demo options" className="mx-auto grid max-w-xl grid-cols-1 gap-5">
        <li>
          <Link href="/demo/cases" className={card}>
            <div aria-hidden="true" className="flex h-44 items-center justify-center gap-2 overflow-hidden bg-ink px-5 pt-4 sm:h-52 sm:gap-3">
              {caseImages.map((src, index) => (
                // eslint-disable-next-line @next/next/no-img-element -- available local educational radiographs
                <img key={src} src={src} alt="" width={124} height={148}
                  className={`min-w-0 flex-1 rounded-lg border border-white/20 object-cover ${index === 1 ? "h-34 max-w-34 opacity-100 sm:h-40" : "h-28 max-w-31 opacity-75 sm:h-34"}`} />
              ))}
            </div>
            <div className="flex flex-1 flex-col p-5 sm:p-7">
              <h2 className="font-display text-2xl font-medium text-ink sm:text-3xl">Illustrative cases</h2>
              <p className="mt-2 text-sm leading-relaxed text-ink-2 sm:text-base">
                See six educational X-rays with example findings and reports.
              </p>
              <span className="mt-auto flex items-center justify-between gap-3 pt-6 text-sm font-semibold text-accent">
                Browse cases <ArrowRight aria-hidden="true" className="size-4 transition-transform group-hover:translate-x-1" />
              </span>
            </div>
          </Link>
        </li>
      </ul>
      <InviteLine />
    </div>
  );
}
