export interface SubtitleChunk {
  text: string;
  start_sec: number;
  end_sec: number;
}

export interface MidCue {
  at_sec: number;
  emotion?: string | null;
  motion?: string | null;
}

export interface StageSlot {
  character: string;
  emotion: string;
  speaking: boolean;
  image?: string | null;
  motion?: string | null;
  action?: string | null;
  action_at_sec?: number | null;
  mid_cues?: MidCue[];
}

export interface StageLayout {
  left?: StageSlot | null;
  right?: StageSlot | null;
  center?: StageSlot | null;
}

export interface PropItem {
  id: string;
  image?: string | null;
  prop_prompt?: string | null;
  source_query?: string | null;
  slot?: string | null;
  style?: string | null;
  caption?: string | null;
  show_caption?: boolean;
  anim: string;
  physics?: string | null;
  count?: number;
  pos: [number, number];
  scale: number;
  at_sec: number;
}

export type CameraFraming =
  | "wide"
  | "medium"
  | "close_up"
  | "extreme_closeup"
  | "hard_cut_closeup";

export type CameraMove =
  | "none"
  | "slow_push"
  | "shift_return"
  | "slow_pan"
  | "dutch_left"
  | "dutch_right";

export type CameraTarget = "auto" | "left" | "right" | "center";

export interface CameraSpec {
  framing?: CameraFraming;
  move?: CameraMove;
  target?: CameraTarget;
  intensity?: number;
  transition_frames?: number;
}

export interface DirectorCue {
  type: "close_up" | "overlap" | "dead_air";
  target?: string | null;
  zoom?: number;
  sec?: number;
  effect?: string | null;
}

export interface SfxCue {
  name: string;
  at_sec: number;
  volume?: number;
}

export interface ShotArtifact {
  shot_id: string;
  character: string;
  display_name: string;
  text: string;
  emotion: string;
  pause_after: number;
  audio_path: string;
  duration_sec: number;
  visual_mode: string;
  image_path?: string | null;
  video_clip?: string | null;
  mouth_envelope_fps: number;
  mouth_envelope: number[];
  subtitle_chunks: SubtitleChunk[];
  background?: string | null;
  theater_bg?: string | null;
  stage?: StageLayout | null;
  props: PropItem[];
  sfx: SfxCue[];
  director?: DirectorCue[];
  camera?: CameraSpec | string | null;
  timeline_start_sec?: number;
  timeline_end_sec?: number;
  overlap_sec?: number;
  dead_air_sec?: number;
}

export interface DynamicClipMeta {
  character: string;
  emotion: string;
  motion?: string | null;
  frames: number;
}

export interface ManifestData {
  project_id: string;
  title: string;
  aspect_ratio: string;
  template?: string;
  bgm?: string | null;
  default_bg?: string | null;
  dynamic_clips?: {
    fps: number;
    source_project_id?: string;
    clips: Record<string, DynamicClipMeta>;
  } | null;
  dynamic_video_tracks?: {
    left?: string | null;
    right?: string | null;
    fps: number;
  } | null;
  shots: ShotArtifact[];
}
