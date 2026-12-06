import type { Metadata } from "next";
import { Suspense } from "react";

import { CasePickerSkeleton } from "@/components/demo/case-picker";
import { CasesWorkbench } from "@/components/demo/demo-workbench";
import { DemoPageFrame } from "@/components/demo/demo-page-frame";

export const metadata: Metadata = {
  title: "Illustrative cases",
  description: "Explore illustrative chest X-ray cases with sample findings and reports.",
};

export default function CasesPage() {
  return (
    <DemoPageFrame mode="cases" title="Illustrative cases"
      description="Choose a chest X-ray to see its 14 findings and example report.">
      <Suspense fallback={<div className="max-w-sm"><CasePickerSkeleton /></div>}>
        <CasesWorkbench />
      </Suspense>
    </DemoPageFrame>
  );
}
