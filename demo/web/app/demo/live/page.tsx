import type { Metadata } from "next";

import { LiveWorkbench } from "@/components/demo/demo-workbench";
import { DemoPageFrame } from "@/components/demo/demo-page-frame";

export const metadata: Metadata = {
  title: "Live inference",
  description: "Generate a MERIT-CXR findings report from a frontal chest X-ray and an optional lateral view.",
};

export default function LivePage() {
  return (
    <DemoPageFrame mode="live" title="Live inference"
      description="Generate a findings report from a frontal chest X-ray and an optional lateral view.">
      <LiveWorkbench />
    </DemoPageFrame>
  );
}
