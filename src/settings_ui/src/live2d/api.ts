const HEADERS = {
  "X-Comfy-Settings": "1",
  "X-Comfy-Settings-Schema": "2",
};

export type Precision = "bf16" | "nf4";
export type MemoryMode = "auto" | "standard" | "block_swap" | "group_offload";

export interface PrecisionStatus {
  precision: Precision;
  label: string;
  binding: string;
  workflow_filename: string;
  workflow_installed: boolean;
  models_installed: boolean;
  ready: boolean;
  model_count: number;
  total_bytes: number;
  missing_count: number;
  missing_bytes: number;
}

export interface Live2dJobLog {
  seq: number;
  level: string;
  message: string;
}

export interface Live2dJobState {
  state: "idle" | "running" | "succeeded" | "failed" | "cancelled";
  job_id: string;
  project_id: string;
  precision: string;
  phase: string;
  progress: number;
  total: number;
  error: string;
  cancel_requested: boolean;
  prompt_id: string;
  started_at: string;
  finished_at: string;
  logs: Live2dJobLog[];
}

export interface Live2dStatus {
  precisions: Record<Precision, PrecisionStatus>;
  comfy: {
    running: boolean;
    url: string;
    instance_id: number | null;
    node_available: boolean;
  };
  ffmpeg_ready: boolean;
  job: Live2dJobState;
}

export interface Live2dProjectSummary {
  id: string;
  name: string;
  source_type: string;
  precision: string;
  width: number;
  height: number;
  layer_count: number;
  has_psd: boolean;
  has_preview: boolean;
  has_source: boolean;
  created_at: string;
  updated_at: string;
}

export interface Live2dProjectLayer {
  id: string;
  name: string;
  tag: string;
  file: string;
  left: number;
  top: number;
  width: number;
  height: number;
  depth_median: number;
  visible: boolean;
  opacity: number;
}

export interface Live2dProjectDetail extends Live2dProjectSummary {
  settings: Record<string, unknown>;
  layers: Live2dProjectLayer[];
  rig_settings: Record<string, unknown> | null;
}

export interface Live2dAssetCharacter {
  character: string;
  items: {
    outfit: string;
    expression: string;
    filename: string;
    relative_path: string;
  }[];
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api/lab/live2d${path}`, {
    cache: "no-store",
    ...init,
    headers: {
      ...HEADERS,
      ...(init?.headers || {}),
    },
  });
  const value = await response.json().catch(() => null);
  if (!response.ok || !value) {
    throw new Error(value?.error || `요청 처리에 실패했습니다. (HTTP ${response.status})`);
  }
  return value as T;
}

export function fetchLive2dStatus(): Promise<Live2dStatus> {
  return apiJson<Live2dStatus>("/status");
}

export function fetchLive2dProjects(): Promise<{ projects: Live2dProjectSummary[] }> {
  return apiJson<{ projects: Live2dProjectSummary[] }>("/projects");
}

export function fetchLive2dProject(projectId: string): Promise<{ project: Live2dProjectDetail }> {
  return apiJson<{ project: Live2dProjectDetail }>(`/projects/${encodeURIComponent(projectId)}`);
}

export function saveLive2dRigSettings(
  projectId: string,
  rigSettings: Record<string, unknown>,
): Promise<{ project: Live2dProjectDetail }> {
  return apiJson<{ project: Live2dProjectDetail }>(`/projects/${encodeURIComponent(projectId)}/rig`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rig_settings: rigSettings }),
  });
}

export function deleteLive2dProject(projectId: string): Promise<{ deleted: boolean }> {
  return apiJson<{ deleted: boolean }>(`/projects/${encodeURIComponent(projectId)}`, {
    method: "DELETE",
  });
}

export function fetchLive2dAssets(): Promise<{ characters: Live2dAssetCharacter[] }> {
  return apiJson<{ characters: Live2dAssetCharacter[] }>("/assets");
}

export function importLive2dPsd(file: File): Promise<{ project: Live2dProjectDetail }> {
  const form = new FormData();
  form.append("file", file);
  return apiJson<{ project: Live2dProjectDetail }>("/import-psd", {
    method: "POST",
    body: form,
  });
}

export interface DecomposeOptions {
  file?: File | null;
  assetPath?: string;
  name?: string;
  precision: Precision;
  memoryMode: MemoryMode;
  resolution: number;
  depthResolution: number;
  steps: number;
  seed: number;
  tblrSplit: boolean;
  garmentFbSplit?: boolean;
}

export function startLive2dDecompose(options: DecomposeOptions): Promise<{ job: Live2dJobState }> {
  const form = new FormData();
  if (options.file) form.append("image", options.file);
  if (options.assetPath) form.append("asset_path", options.assetPath);
  if (options.name) form.append("name", options.name);
  form.append("precision", options.precision);
  form.append("memory_mode", options.memoryMode);
  form.append("resolution", String(options.resolution));
  form.append("depth_resolution", String(options.depthResolution));
  form.append("steps", String(options.steps));
  form.append("seed", String(options.seed));
  form.append("tblr_split", options.tblrSplit ? "true" : "false");
  form.append("garment_fb_split", options.garmentFbSplit ? "true" : "false");
  return apiJson<{ job: Live2dJobState }>("/decompose", {
    method: "POST",
    body: form,
  });
}

export function cancelLive2dDecompose(): Promise<{ job: Live2dJobState }> {
  return apiJson<{ job: Live2dJobState }>("/decompose/cancel", {
    method: "POST",
  });
}

export async function exportLive2dAnimation(params: {
  framesZip: Uint8Array;
  format: "webp" | "webm";
  fps: number;
  quality: number;
  name: string;
}): Promise<Blob> {
  const form = new FormData();
  const zipBytes = new Uint8Array(params.framesZip.byteLength);
  zipBytes.set(params.framesZip);
  form.append("frames_zip", new Blob([zipBytes], { type: "application/zip" }), "frames.zip");
  form.append("format", params.format);
  form.append("fps", String(params.fps));
  form.append("quality", String(params.quality));
  form.append("name", params.name);
  const response = await fetch("/api/lab/live2d/export/animation", {
    method: "POST",
    headers: HEADERS,
    body: form,
    cache: "no-store",
  });
  if (!response.ok) {
    const err = await response.json().catch(() => null);
    throw new Error(err?.error || `애니메이션 인코딩에 실패했습니다. (HTTP ${response.status})`);
  }
  return response.blob();
}

export function live2dProjectFileUrl(projectId: string, subpath: string): string {
  const encodedSub = subpath.split("/").map(encodeURIComponent).join("/");
  return `/api/lab/live2d/projects/${encodeURIComponent(projectId)}/files/${encodedSub}`;
}

export function live2dProjectPsdUrl(projectId: string): string {
  return `/api/lab/live2d/projects/${encodeURIComponent(projectId)}/psd`;
}

export function live2dProjectPartsZipUrl(projectId: string): string {
  return `/api/lab/live2d/projects/${encodeURIComponent(projectId)}/parts-zip`;
}

export function live2dAssetFileUrl(relativePath: string): string {
  const encoded = relativePath.split("/").map(encodeURIComponent).join("/");
  return `/api/lab/live2d/asset-file/${encoded}`;
}
