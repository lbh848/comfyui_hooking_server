import { useCallback, useEffect, useRef, useState } from "react";
import type { ModelPresetWorkshop } from "./ModelSettingsScope";

export const modelPresetTransferApi = "/api/setting/model-preset-transfer";
const headers = { "X-Comfy-Settings": "1", "X-Comfy-Settings-Schema": "2" };

export type TransferSource = "civitai" | "huggingface" | "civarchive" | "";

export type ExportLora = {
  key: string;
  name: string;
  lora_path: string;
  size: number;
  file_exists: boolean;
  has_link: boolean;
  source: TransferSource;
  source_url: string;
  link_note: string;
  internal: boolean;
  has_thumbnail: boolean;
  thumbnail_url: string;
  can_include_file: boolean;
  include_file: boolean;
  include_thumbnail: boolean;
};

export type ExportPlan = {
  preset: { id: string; name: string };
  workshop: ModelPresetWorkshop;
  revision: string;
  workflow: { name: string };
  blockers: string[];
  warnings: string[];
  loras: ExportLora[];
  style_ref_image_count: number;
};

export type ExportSelection = { key: string; include_file: boolean; include_thumbnail: boolean };

export type ImportAction = "reuse" | "install" | "download" | "unavailable";

export type ImportLora = {
  key: string;
  name: string;
  size: number;
  action: ImportAction;
  source: TransferSource;
  source_url: string;
  target_path: string;
  renamed: boolean;
  thumbnail_url: string;
};

export type ImportPlan = {
  workshop: ModelPresetWorkshop;
  preset_name: string;
  suggested_name: string;
  workflow: { name: string };
  blockers: string[];
  warnings: string[];
  requires_civitai_key: boolean;
  download_size: number;
  install_size: number;
  loras: ImportLora[];
  style_ref_image_count: number;
};

export type InspectedPreset = { import_id: string; plan: ImportPlan };

export type ImportJobItem = {
  key: string;
  name: string;
  action: ImportAction;
  status: "queued" | "running" | "completed" | "failed" | "skipped";
  percent: number;
  downloaded: number;
  size: number;
  error: string;
};

export type ImportJob = {
  job_id: string;
  import_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  phase: "loras" | "preset" | "completed" | "failed" | "cancelled";
  percent: number;
  items: ImportJobItem[];
  preset: { id: string; name: string } | null;
  error: string;
  cancel_requested: boolean;
  elapsed_seconds: number;
};

export const errorStatus = (error: unknown) => (error as { status?: number })?.status;
const errorMessage = (error: unknown) => error instanceof Error ? error.message : String(error);
// A proxy can answer with these while the server is still handling the request.
const gatewayStatuses = [502, 503, 504, 524];
/** Without a refusal from the server, the request may still have been carried out. */
export const rejectedByServer = (error: unknown) => (errorStatus(error) ?? 0) >= 400 && !(error as { fromGateway?: boolean }).fromGateway;
export const uploadCancelled = (error: unknown) => error instanceof DOMException && error.name === "AbortError";
export const importJobMissing = "임포트 작업을 찾을 수 없습니다. 프리셋 목록을 확인한 뒤 필요하면 ZIP 파일을 다시 선택하세요.";

export async function transferResponse(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  method = body === undefined ? "GET" : "POST",
  acceptedStatuses: number[] = [],
): Promise<Response> {
  const response = await fetch(`${modelPresetTransferApi}/${path}`, {
    method, cache: "no-store", signal,
    headers: { ...headers, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok && !acceptedStatuses.includes(response.status)) {
    const result = await response.json().catch(() => null);
    throw Object.assign(new Error(result?.error || `요청을 처리할 수 없습니다 (${response.status}).`), {
      status: response.status,
      fromGateway: gatewayStatuses.includes(response.status) && !(result?.success === false && result.error),
    });
  }
  return response;
}

async function transferRequest<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await transferResponse(path, body, signal);
  const result = await response.json().catch(() => null);
  if (!result || result.success === false) throw Object.assign(new Error(result?.error || "서버 응답을 확인할 수 없습니다."), { status: response.status });
  return result as T;
}

export async function loadExportPlan(workshop: ModelPresetWorkshop, presetId: string, signal: AbortSignal): Promise<ExportPlan> {
  return (await transferRequest<{ plan: ExportPlan }>("export/plan", { workshop, preset_id: presetId }, signal)).plan;
}

/** Evaluate an uploaded ZIP again, for example after an API key was saved. */
export function reloadImportPlan(importId: string): Promise<InspectedPreset> {
  return transferRequest<InspectedPreset>("import/plan", { import_id: importId });
}

export function discardImport(importId: string): void {
  void transferRequest("import/discard", { import_id: importId }).catch(() => {});
}

export function uploadPresetZip(
  workshop: ModelPresetWorkshop,
  file: File,
  onProgress: (percent: number | null) => void,
): { promise: Promise<InspectedPreset>; abort: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<InspectedPreset>((resolve, reject) => {
    const formData = new FormData();
    // The server reads the workshop before it receives the file.
    formData.append("workshop", workshop);
    formData.append("file", file, file.name);
    xhr.open("POST", `${modelPresetTransferApi}/import/inspect`);
    for (const [name, value] of Object.entries(headers)) xhr.setRequestHeader(name, value);
    xhr.upload.onprogress = event => onProgress(event.lengthComputable && event.total > 0
      ? Math.min(100, Math.round((event.loaded / event.total) * 100)) : null);
    xhr.upload.onload = () => onProgress(100);
    xhr.onload = () => {
      let result: (Partial<InspectedPreset> & { success?: boolean; error?: string }) | null = null;
      try { result = JSON.parse(xhr.responseText); } catch { /* Reported below. */ }
      if (xhr.status < 200 || xhr.status >= 300 || !result?.import_id || !result.plan) {
        reject(new Error(result?.error || `ZIP 파일을 검사하지 못했습니다 (${xhr.status}).`));
        return;
      }
      resolve(result as InspectedPreset);
    };
    xhr.onerror = () => reject(new Error("ZIP 파일 업로드 중 연결이 끊어졌습니다."));
    xhr.onabort = () => reject(new DOMException("ZIP 파일 업로드를 취소했습니다.", "AbortError"));
    xhr.send(formData);
  });
  return { promise, abort: () => xhr.abort() };
}

const POLL_INTERVAL_MS = 500;
const RETRY_INTERVAL_MS = 1000;
const MAX_TRANSIENT_POLL_ERRORS = 5;

export const isImportJobActive = (job: ImportJob | null) => !!job && (job.status === "queued" || job.status === "running");

/** Follow one import job until it ends, including while its dialog is in the background. */
export function useModelPresetImportJob(onCompleted: (job: ImportJob) => void) {
  const [job, setJob] = useState<ImportJob | null>(null);
  const [requesting, setRequesting] = useState(false);
  const [error, setError] = useState("");
  // The job may still run on the server when its state cannot be read.
  const [disconnected, setDisconnected] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const controller = useRef<AbortController | null>(null);
  const mounted = useRef(true);
  const finishedJob = useRef("");
  const completed = useRef(onCompleted);
  completed.current = onCompleted;

  const stop = useCallback(() => {
    if (timer.current !== null) clearTimeout(timer.current);
    timer.current = null;
    controller.current?.abort();
    controller.current = null;
  }, []);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; stop(); };
  }, [stop]);

  const follow = useCallback((next: ImportJob) => {
    stop();
    // A start, retry or cancel can be answered after the dialog is gone.
    if (!mounted.current) return;
    let failures = 0;
    const accept = (value: ImportJob) => {
      setJob(value);
      setDisconnected(false);
      if (isImportJobActive(value)) {
        timer.current = setTimeout(() => void poll(value.job_id), POLL_INTERVAL_MS);
      } else if (value.status === "completed" && finishedJob.current !== value.job_id) {
        finishedJob.current = value.job_id;
        completed.current(value);
      }
    };
    const poll = async (jobId: string) => {
      const current = new AbortController();
      controller.current = current;
      try {
        const result = await transferRequest<{ job: ImportJob }>(`import/jobs/${encodeURIComponent(jobId)}`, undefined, current.signal);
        if (current.signal.aborted) return;
        failures = 0;
        accept(result.job);
      } catch (cause) {
        if (current.signal.aborted) return;
        if (errorStatus(cause) === 404) {
          setDisconnected(false);
          setJob(null);
          setError(importJobMissing);
          return;
        }
        if (failures++ < MAX_TRANSIENT_POLL_ERRORS) {
          timer.current = setTimeout(() => void poll(jobId), RETRY_INTERVAL_MS);
          return;
        }
        setDisconnected(true);
        setError(`임포트 진행 상태를 확인하지 못했습니다. ${errorMessage(cause)}`);
      }
    };
    accept(next);
  }, [stop]);

  const send = useCallback(async (path: string, body: unknown, lostMessage: string) => {
    setRequesting(true);
    setError("");
    try {
      const result = await transferRequest<{ job: ImportJob }>(path, body);
      if (path.endsWith("/retry")) finishedJob.current = "";
      follow(result.job);
    } catch (cause) {
      setError(rejectedByServer(cause) ? errorMessage(cause) : lostMessage);
      throw cause;
    } finally { setRequesting(false); }
  }, [follow]);

  const jobPath = job ? `import/jobs/${encodeURIComponent(job.job_id)}` : "";
  return {
    job, error, requesting, disconnected, running: isImportJobActive(job),
    // Starting the same ZIP again returns the import that is already in progress.
    start: (importId: string, name: string) => send("import/jobs", { import_id: importId, name },
      "서버 연결이 끊어져 임포트가 시작되었는지 확인하지 못했습니다. 새 프리셋으로 임포트를 다시 누르면 이미 진행 중인 임포트를 이어서 표시합니다."),
    retry: async (name: string) => {
      try { await send(`${jobPath}/retry`, { name }, ""); }
      catch (cause) {
        if (!job || rejectedByServer(cause)) throw cause;
        // The retry may have started, so read the known job's real state.
        follow({ ...job, status: "running", phase: "loras", error: "", cancel_requested: false });
      }
    },
    cancel: () => send(`${jobPath}/cancel`, {}, "서버 연결이 끊어져 취소되었는지 확인하지 못했습니다. 진행 상태를 확인한 뒤 다시 시도하세요."),
    reconnect: () => { if (job) { setError(""); follow(job); } },
    clear: () => { stop(); setJob(null); setError(""); setDisconnected(false); },
  };
}

