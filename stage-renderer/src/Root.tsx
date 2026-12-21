import React from "react";
import { Composition } from "remotion";
import manifestJson from "../public/job/manifest.json";
import { GalgameStage, buildGalgameTimeline } from "./GalgameStage";
import { ManzaiStage, buildTimeline } from "./ManzaiStage";
import type { ManifestData } from "./types";

const manifest = manifestJson as unknown as ManifestData;

export const RemotionRoot: React.FC = () => {
  const { totalFrames: manzaiFrames } = buildTimeline(manifest.shots);
  const { totalFrames: galgameFrames } = buildGalgameTimeline(manifest.shots);

  return (
    <>
      <Composition
        id="ManzaiStage"
        component={ManzaiStage}
        durationInFrames={manzaiFrames}
        fps={30}
        width={1080}
        height={1920}
        defaultProps={{ manifest }}
      />
      <Composition
        id="GalgameStage"
        component={GalgameStage}
        durationInFrames={galgameFrames}
        fps={30}
        width={1920}
        height={1080}
        defaultProps={{ manifest }}
      />
    </>
  );
};
