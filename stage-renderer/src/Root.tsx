import React from "react";
import { Composition } from "remotion";
import manifestJson from "../public/job/manifest.json";
import { ManzaiStage, buildTimeline } from "./ManzaiStage";
import type { ManifestData } from "./types";

const manifest = manifestJson as unknown as ManifestData;

export const RemotionRoot: React.FC = () => {
  const { totalFrames } = buildTimeline(manifest.shots);

  return (
    <Composition
      id="ManzaiStage"
      component={ManzaiStage}
      durationInFrames={totalFrames}
      fps={30}
      width={1080}
      height={1920}
      defaultProps={{ manifest }}
    />
  );
};
