import type { Metadata } from "next";

import { DemoPageFrame } from "@/components/demo/demo-page-frame";
import { LiveGate } from "@/components/demo/live-gate";

export const metadata: Metadata = {
  title: "Live inference",
  description: "Invite-only research demo of MERIT-CXR live inference.",
  robots: { index: false, follow: false },
};

export default function LivePage() {
  return (
    <DemoPageFrame mode="live" title="Live inference"
      description="Invite-only. Generate a research findings report from a frontal chest X-ray and an optional lateral view.">
      <LiveGate />
    </DemoPageFrame>
  );
}
