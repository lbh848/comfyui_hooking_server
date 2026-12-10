import { useCallback, useEffect, useRef, useState } from "react";

export type AssetExportJobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type AssetExportJobPhase = "preparing" | "converting" | "finalizing" | "completed" | "failed" | "cancelled";
export type AssetExportAction = "" | "copy" | "convert" | "postprocess" | "video";

export type AssetExportJob = {
  job_id: string;
  workspace: string;
  status: AssetExportJobStatus;
  phase: AssetExportJobPhase;
  percent: number;
  total_files: number;
  completed_files: number;
  total_items: number;
  completed_items: number;
  current_item: string;
  current_file: string;
  current_action: AssetExportAction;
  apply_postprocess: boolean;
  filename: string;
  size: number;
  download_id: string;
  error: string;
  cancel_requested: boolean;
  elapsed_seconds: number;
};

type FetchResponseFn = (
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  method?: string,
  acceptedStatuses?: number[],
) => Promise<Response>;

const FIRST_POLL_DELAY_MS = 200;
const POLL_INTERVAL_MS = 450;
const RETRY_INTERVAL_MS = 1000;
const MAX_TRANSIENT_POLL_ERRORS = 5;

export function isAssetExportJobActive(job: AssetExportJob | null): boolean {
  return !!job && (job.status === "queued" || job.status === "running");
}

export function triggerAssetExportDownload(url: string, filename: string): void {
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

export function formatAssetExportElapsed(seconds: number): string {
  const total = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) return `${hours}시간 ${minutes}분 ${secs}초`;
  if (minutes > 0) return `${minutes}분 ${secs}초`;
  return `${secs}초`;
}

export function formatAssetExportStatusSummary(job: AssetExportJob | null): string {
  if (!job || !isAssetExportJobActive(job)) return "";
  if (job.cancel_requested) return "ZIP 내보내기 취소 중…";
  if (job.phase === "finalizing") return "ZIP 파일 마무리 중… 99%";
  if (job.total_files > 0) {
    return `ZIP 생성 중… ${job.percent}% (${job.completed_files}/${job.total_files})`;
  }
  return "ZIP 생성 중…";
}

export function useAssetExportJob<TPayload, TBatchPlan>({
  fetchResponse,
  jobsPath,
  downloadPathPrefix,
  conflictMessage,
  onValidationConflict,
  onCompleted,
  onCancelled,
  onFailed,
}: {
  fetchResponse: FetchResponseFn;
  jobsPath: string;
  downloadPathPrefix: string;
  conflictMessage: string;
  onValidationConflict: (plan: TBatchPlan) => void;
  onCompleted: (job: AssetExportJob) => void;
  onCancelled: (job: AssetExportJob) => void;
  onFailed: (message: string) => void;
}) {
  const [job, setJob] = useState<AssetExportJob | null>(null);
  const [cancelling, setCancelling] = useState(false);

  const pollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pollControllerRef = useRef<AbortController | null>(null);
  const downloadedJobIdRef = useRef("");
  const finishedJobIdRef = useRef("");
  const mountedRef = useRef(true);

  const callbacksRef = useRef({
    fetchResponse,
    jobsPath,
    downloadPathPrefix,
    conflictMessage,
    onValidationConflict,
    onCompleted,
    onCancelled,
    onFailed,
  });
  callbacksRef.current = {
    fetchResponse,
    jobsPath,
    downloadPathPrefix,
    conflictMessage,
    onValidationConflict,
    onCompleted,
    onCancelled,
    onFailed,
  };

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    if (pollControllerRef.current) {
      pollControllerRef.current.abort();
      pollControllerRef.current = null;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stopPolling();
    };
  }, [stopPolling]);

  const buildDownloadUrl = useCallback((downloadId: string) => {
    return `${callbacksRef.current.downloadPathPrefix}/${encodeURIComponent(downloadId)}`;
  }, []);

  const handleTerminalJob = useCallback((nextJob: AssetExportJob) => {
    stopPolling();
    setCancelling(false);
    if (finishedJobIdRef.current === nextJob.job_id) return;
    finishedJobIdRef.current = nextJob.job_id;
    if (nextJob.status === "completed") {
      if (nextJob.download_id && downloadedJobIdRef.current !== nextJob.job_id) {
        downloadedJobIdRef.current = nextJob.job_id;
        triggerAssetExportDownload(buildDownloadUrl(nextJob.download_id), nextJob.filename);
      }
      callbacksRef.current.onCompleted(nextJob);
    } else if (nextJob.status === "cancelled") {
      callbacksRef.current.onCancelled(nextJob);
    } else if (nextJob.status === "failed") {
      callbacksRef.current.onFailed(nextJob.error || "ZIP 파일 생성에 실패했습니다.");
    }
  }, [buildDownloadUrl, stopPolling]);

  const startPolling = useCallback((jobId: string) => {
    stopPolling();
    let consecutiveTransientErrors = 0;

    const pollOnce = async () => {
      if (!mountedRef.current) return;
      const controller = new AbortController();
      pollControllerRef.current = controller;
      try {
        const response = await callbacksRef.current.fetchResponse(
          `${callbacksRef.current.jobsPath}/${encodeURIComponent(jobId)}`,
          undefined,
          controller.signal,
          "GET",
          [400, 404, 500, 503],
        );
        if (!mountedRef.current || controller.signal.aborted) return;
        const data = await response.json().catch(() => null);
        if (!response.ok) {
          const message = data?.error || `내보내기 상태를 확인할 수 없습니다 (${response.status})`;
          if (response.status === 503 && consecutiveTransientErrors < MAX_TRANSIENT_POLL_ERRORS) {
            consecutiveTransientErrors += 1;
            pollTimerRef.current = setTimeout(() => { void pollOnce(); }, RETRY_INTERVAL_MS);
            return;
          }
          stopPolling();
          setCancelling(false);
          setJob(current => (current && current.job_id === jobId ? { ...current, status: "failed", phase: "failed", error: message } : current));
          callbacksRef.current.onFailed(message);
          return;
        }
        const nextJob: AssetExportJob | undefined = data?.job;
        if (!nextJob) {
          throw new Error("내보내기 진행 상태 응답이 올바르지 않습니다.");
        }
        consecutiveTransientErrors = 0;
        setJob(nextJob);
        if (isAssetExportJobActive(nextJob)) {
          pollTimerRef.current = setTimeout(() => { void pollOnce(); }, POLL_INTERVAL_MS);
        } else {
          handleTerminalJob(nextJob);
        }
      } catch (cause) {
        if (!mountedRef.current || controller.signal.aborted) return;
        if (consecutiveTransientErrors < MAX_TRANSIENT_POLL_ERRORS) {
          consecutiveTransientErrors += 1;
          pollTimerRef.current = setTimeout(() => { void pollOnce(); }, RETRY_INTERVAL_MS);
          return;
        }
        const message = cause instanceof Error ? cause.message : String(cause);
        stopPolling();
        setCancelling(false);
        setJob(current => (current && current.job_id === jobId ? { ...current, status: "failed", phase: "failed", error: message } : current));
        callbacksRef.current.onFailed(message);
      }
    };

    pollTimerRef.current = setTimeout(() => { void pollOnce(); }, FIRST_POLL_DELAY_MS);
  }, [handleTerminalJob, stopPolling]);

  const start = useCallback(async (payload: TPayload): Promise<AssetExportJob> => {
    stopPolling();
    setCancelling(false);
    finishedJobIdRef.current = "";
    const response = await callbacksRef.current.fetchResponse(
      callbacksRef.current.jobsPath,
      payload,
      undefined,
      "POST",
      [409],
    );
    if (response.status === 409) {
      const conflictPlan = await response.json();
      callbacksRef.current.onValidationConflict(conflictPlan);
      throw new Error(callbacksRef.current.conflictMessage);
    }
    const data = await response.json().catch(() => null);
    const startedJob: AssetExportJob | undefined = data?.job;
    if (!startedJob || !startedJob.job_id) {
      throw new Error(data?.error || "내보내기 작업을 시작하지 못했습니다.");
    }
    setJob(startedJob);
    if (isAssetExportJobActive(startedJob)) {
      startPolling(startedJob.job_id);
    } else {
      handleTerminalJob(startedJob);
    }
    return startedJob;
  }, [handleTerminalJob, startPolling, stopPolling]);

  const cancel = useCallback(async () => {
    if (!job || !isAssetExportJobActive(job) || cancelling) return;
    setCancelling(true);
    try {
      const response = await callbacksRef.current.fetchResponse(
        `${callbacksRef.current.jobsPath}/${encodeURIComponent(job.job_id)}/cancel`,
        {},
        undefined,
        "POST",
        [404],
      );
      if (response.status === 404) {
        stopPolling();
        setCancelling(false);
        setJob(null);
        return;
      }
      const data = await response.json().catch(() => null);
      const nextJob: AssetExportJob | undefined = data?.job;
      if (nextJob) {
        setJob(nextJob);
        if (!isAssetExportJobActive(nextJob)) {
          handleTerminalJob(nextJob);
        }
      }
    } catch (cause) {
      setCancelling(false);
      callbacksRef.current.onFailed(cause instanceof Error ? cause.message : String(cause));
    }
  }, [cancelling, handleTerminalJob, job, stopPolling]);

  const clear = useCallback(() => {
    setJob(current => (isAssetExportJobActive(current) ? current : null));
  }, []);

  const isRunning = isAssetExportJobActive(job);
  const downloadUrl = job && job.status === "completed" && job.download_id
    ? buildDownloadUrl(job.download_id)
    : "";

  return {
    job,
    isRunning,
    cancelling,
    downloadUrl,
    start,
    cancel,
    clear,
  };
}
