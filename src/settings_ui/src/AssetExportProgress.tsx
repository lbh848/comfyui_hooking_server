import { Check, Download, X } from "lucide-react";
import { bytes } from "./formatBytes";
import {
  formatAssetExportElapsed,
  isAssetExportJobActive,
  type AssetExportAction,
  type AssetExportJob,
} from "./useAssetExportJob";

const actionLabels: Record<AssetExportAction, string> = {
  "": "",
  copy: "원본 추가 중",
  convert: "이미지 변환 중",
  postprocess: "후처리 변환 중",
  video: "영상 추가 중",
};

export function AssetExportProgress({
  job,
  cancelling,
  itemLabel,
  itemUnit,
  downloadUrl,
  onCancel,
  actionLabel = "내보내기",
}: {
  job: AssetExportJob | null;
  cancelling: boolean;
  itemLabel: string;
  itemUnit: string;
  downloadUrl: string;
  onCancel: () => void;
  actionLabel?: string;
}) {
  if (!job) return null;

  if (isAssetExportJobActive(job)) {
    const percent = Math.max(0, Math.min(100, job.percent));
    const activeItemIndex = job.phase === "converting"
      ? Math.min(job.total_items, job.completed_items + 1)
      : job.completed_items;
    const currentText = [job.current_item, job.current_file].filter(Boolean).join(" · ");
    const actionText = actionLabels[job.current_action];
    const title = (cancelling || job.cancel_requested)
      ? `ZIP ${actionLabel} 취소 중…`
      : job.phase === "finalizing"
        ? "ZIP 파일 마무리 중…"
        : "ZIP 파일 생성 중";

    return (
      <section className="asset-export-progress-card" aria-label={`ZIP ${actionLabel} 진행 상태`} aria-live="polite">
        <div className="asset-export-progress-head">
          <div className="asset-export-progress-title">
            <strong>{title}</strong>
            <span className="badge rose asset-export-progress-percent">{percent}%</span>
            {job.apply_postprocess && <span className="badge">후처리 적용</span>}
          </div>
          <button
            type="button"
            className="button secondary"
            disabled={cancelling || job.cancel_requested}
            onClick={onCancel}
          >
            <X size={14} aria-hidden="true" />
            {cancelling || job.cancel_requested ? "취소 중…" : `${actionLabel} 취소`}
          </button>
        </div>

        <div
          className="asset-export-progress-track"
          role="progressbar"
          aria-label={`ZIP ${actionLabel} 진행률`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
          aria-valuetext={`${percent}% · 파일 ${job.completed_files} / ${job.total_files}개`}
        >
          <span style={{ width: `${percent}%` }} />
        </div>

        <div className="asset-export-progress-meta">
          <span className="asset-export-progress-counts">
            파일 <strong>{job.completed_files}</strong> / {job.total_files}개
            {job.total_items > 1 && (
              <> · {itemLabel} {activeItemIndex} / {job.total_items}{itemUnit}</>
            )}
          </span>
          <span className="asset-export-progress-elapsed">
            경과 {formatAssetExportElapsed(job.elapsed_seconds)}
          </span>
        </div>

        {currentText && (
          <p className="asset-export-progress-current" title={currentText}>
            <span className="asset-export-progress-current-label">현재 작업</span>
            <span className="asset-export-progress-current-value">{currentText}</span>
            {actionText && <span className="badge">{actionText}</span>}
          </p>
        )}
      </section>
    );
  }

  if (job.status === "completed" && downloadUrl) {
    return (
      <section className="asset-export-progress-card is-completed" aria-label={`ZIP ${actionLabel} 완료`} aria-live="polite">
        <div className="asset-export-progress-head">
          <div className="asset-export-progress-title">
            <Check size={16} aria-hidden="true" />
            <strong>ZIP 파일 준비 완료</strong>
            <span className="badge green">{bytes(job.size)}</span>
            {job.apply_postprocess && <span className="badge">후처리 적용</span>}
          </div>
          <a className="button secondary" href={downloadUrl} download={job.filename}>
            <Download size={14} aria-hidden="true" />
            다시 다운로드
          </a>
        </div>

        <div className="asset-export-progress-track is-completed" aria-hidden="true">
          <span style={{ width: "100%" }} />
        </div>

        <div className="asset-export-progress-meta">
          <span className="asset-export-progress-counts">
            <strong>{job.filename}</strong> · 파일 {job.completed_files}개
          </span>
          <span className="asset-export-progress-elapsed">
            소요 {formatAssetExportElapsed(job.elapsed_seconds)}
          </span>
        </div>
      </section>
    );
  }

  return null;
}
