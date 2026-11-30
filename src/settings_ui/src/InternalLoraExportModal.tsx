import { useEffect, useId, useMemo, useState } from "react";
import { Check, Copy, Download, FileArchive, FileBox, Folder } from "lucide-react";
import { Badge, Empty, Modal } from "./components";
import { bytes } from "./formatBytes";
import {
  apiRoot,
  categoryLabels,
  enc,
  loraCheckpointLabel,
  loraRequest,
  mediaUrl,
  type LoraProject,
} from "./internalLora";

type ExportCategory = "asset" | "style";
type ExportFormat = "zip" | "safetensors";

type ExportThumbnailOption = {
  id: string;
  filename: string;
  url: string;
  size: number;
  source: "trained" | "project";
  is_representative: boolean;
};

type ExportStepOption = {
  name: string;
  safetensors: string;
  size: number;
  step: number | null;
  is_final: boolean;
  avr_loss: number | null;
  loss: number | null;
  is_session_representative: boolean;
  is_entry_representative: boolean;
  representative_preview: string;
  representative_preview_url: string;
  preview_count: number;
  preview_bytes: number;
  representative_preview_bytes: number;
  thumbnails: ExportThumbnailOption[];
  default_thumbnail_id: string;
  config_format: "toml" | "json" | null;
  config_filename: string | null;
  config_bytes: number;
};

type ExportSessionOption = {
  name: string;
  priority_rank: number;
  has_representative: boolean;
  is_entry_representative_session: boolean;
  steps: ExportStepOption[];
};

type ExportProfileOption = {
  profile: string;
  label: string;
  sessions: ExportSessionOption[];
};

type ExportOptionsResponse = {
  category: ExportCategory;
  project_name: string;
  trigger: string;
  description: string;
  default_export_name: string;
  default_selection: {
    profile: string;
    session: string;
    step: string;
  } | null;
  profiles: ExportProfileOption[];
};

type PreparedLoraExport = {
  download_id: string;
  filename: string;
  size: number;
  format: ExportFormat;
  files: string[];
};

const MAX_EXPORT_NAME_LENGTH = 120;
const MAX_EXPORT_TRIGGER_LENGTH = 16384;
const ILLEGAL_FILENAME_RE = /[<>:"/\\|?*\x00-\x1f]/;
const WINDOWS_RESERVED_STEMS = new Set([
  "CON", "PRN", "AUX", "NUL",
  ...Array.from({ length: 9 }, (_, index) => `COM${index + 1}`),
  ...Array.from({ length: 9 }, (_, index) => `LPT${index + 1}`),
]);

function validateExportName(value: string): string {
  const stem = value.trim();
  if (!stem) return "저장 파일명을 입력하세요.";
  if (stem.length > MAX_EXPORT_NAME_LENGTH) return `저장 파일명은 ${MAX_EXPORT_NAME_LENGTH}자 이하로 입력하세요.`;
  if (stem === "." || stem === ".." || stem.endsWith(".") || ILLEGAL_FILENAME_RE.test(stem)) {
    return '파일명에 사용할 수 없는 문자(< > : " / \\ | ? *)나 끝 마침표가 포함되어 있습니다.';
  }
  if (WINDOWS_RESERVED_STEMS.has(stem.split(".", 1)[0].toUpperCase())) {
    return `Windows 예약 이름 '${stem}'은(는) 파일명으로 사용할 수 없습니다.`;
  }
  return "";
}

function suggestNameForProfile(projectName: string, profile: string, multiProfile: boolean): string {
  const cleaned = projectName.trim().replace(ILLEGAL_FILENAME_RE, "_").replace(/^[ .]+|[ .]+$/g, "");
  const base = !cleaned || cleaned === "." || cleaned === ".." || WINDOWS_RESERVED_STEMS.has(cleaned.split(".", 1)[0].toUpperCase())
    ? "lora_export"
    : cleaned;
  const full = multiProfile && profile ? `${base}_${profile}` : base;
  return full.slice(0, MAX_EXPORT_NAME_LENGTH).replace(/[ .]+$/g, "") || "lora_export";
}

function pickPreferredStep(session: ExportSessionOption): ExportStepOption | undefined {
  return (
    session.steps.find(step => step.is_entry_representative)
    || session.steps.find(step => step.is_session_representative)
    || [...session.steps].reverse().find(step => step.is_final)
    || session.steps[session.steps.length - 1]
  );
}

function pickPreferredSession(group: ExportProfileOption): ExportSessionOption | undefined {
  return (
    group.sessions.find(session => session.is_entry_representative_session)
    || group.sessions.find(session => session.has_representative)
    || group.sessions[0]
  );
}

function stepOptionLabel(step: ExportStepOption): string {
  const parts = [loraCheckpointLabel(step)];
  if (step.is_entry_representative) parts.push("엔트리 대표");
  else if (step.is_session_representative) parts.push("세션 대표");
  parts.push(bytes(step.size));
  const lossValue = step.avr_loss ?? step.loss;
  if (typeof lossValue === "number" && Number.isFinite(lossValue)) {
    parts.push(`Loss ${lossValue.toPrecision(4)}`);
  }
  return parts.join(" · ");
}

function sessionOptionLabel(category: ExportCategory, session: ExportSessionOption): string {
  const parts = [session.name, `LoRA ${session.steps.length}개`];
  if (category === "asset") {
    if (session.is_entry_representative_session) parts.push("엔트리 대표");
    else if (session.has_representative) parts.push("세션 대표");
  } else if (session.has_representative) {
    parts.push(session.priority_rank > 0 ? `세션 대표 · ${session.priority_rank}순위` : "세션 대표");
  }
  return parts.join(" · ");
}

function thumbnailLabel(thumb: ExportThumbnailOption, index: number): string {
  if (thumb.source === "project") return "프로젝트 카드";
  if (thumb.is_representative) return "대표";
  return `미리보기 ${index + 1}`;
}

export function InternalLoraExportModal({
  category,
  project,
  notify,
  onClose,
}: {
  category: ExportCategory;
  project: LoraProject;
  notify: (message: string) => void;
  onClose: () => void;
}) {
  const formatName = useId();
  const [options, setOptions] = useState<ExportOptionsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [profile, setProfile] = useState("");
  const [sessionName, setSessionName] = useState("");
  const [stepName, setStepName] = useState("");
  const [thumbnailId, setThumbnailId] = useState("");
  const [exportName, setExportName] = useState("");
  const [exportNameEdited, setExportNameEdited] = useState(false);
  const [trigger, setTrigger] = useState("");
  const [format, setFormat] = useState<ExportFormat>("zip");
  const [includePreview, setIncludePreview] = useState(true);
  const [includeAllPreviews, setIncludeAllPreviews] = useState(false);
  const [includeMetadata, setIncludeMetadata] = useState(true);
  const [includeConfig, setIncludeConfig] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [prepared, setPrepared] = useState<PreparedLoraExport | null>(null);

  const projectRequestBody = useMemo(
    () => (category === "asset"
      ? { category, character: project.character || "", entry: project.name }
      : { category, project: project.id || "" }),
    [category, project.character, project.id, project.name],
  );

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setLoadError("");
    setError("");
    setStatusMessage("");
    setPrepared(null);
    void loraRequest("internal-lora/export/options", projectRequestBody, controller.signal)
      .then(result => {
        if (controller.signal.aborted) return;
        const data = result as ExportOptionsResponse;
        setOptions(data);
        setExportName(data.default_export_name || project.name);
        setExportNameEdited(false);
        setTrigger(data.trigger || "");
        if (data.default_selection) {
          setProfile(data.default_selection.profile);
          setSessionName(data.default_selection.session);
          setStepName(data.default_selection.step);
          const defaultStep = data.profiles
            .find(item => item.profile === data.default_selection?.profile)?.sessions
            .find(item => item.name === data.default_selection?.session)?.steps
            .find(item => item.name === data.default_selection?.step);
          setThumbnailId(defaultStep?.default_thumbnail_id || "");
        } else {
          setProfile("");
          setSessionName("");
          setStepName("");
          setThumbnailId("");
        }
      })
      .catch(cause => {
        if (!controller.signal.aborted) {
          setLoadError(cause instanceof Error ? cause.message : String(cause));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [projectRequestBody, project.name]);

  const currentProfile = useMemo(
    () => options?.profiles.find(item => item.profile === profile) || options?.profiles[0] || null,
    [options, profile],
  );
  const currentSession = useMemo(
    () => currentProfile?.sessions.find(item => item.name === sessionName) || currentProfile?.sessions[0] || null,
    [currentProfile, sessionName],
  );
  const currentStep = useMemo(
    () => currentSession?.steps.find(item => item.name === stepName) || currentSession?.steps[0] || null,
    [currentSession, stepName],
  );

  const thumbnails = currentStep?.thumbnails || [];
  const selectedThumbnail = useMemo(
    () => thumbnails.find(item => item.id === thumbnailId) || thumbnails[0] || null,
    [thumbnails, thumbnailId],
  );

  const hasTrainedLoras = !!options && options.profiles.length > 0 && !!currentProfile && !!currentSession && !!currentStep;
  const hasThumbnail = !!selectedThumbnail;
  const extraTrainedPreviewCount = currentStep
    ? selectedThumbnail?.source === "trained"
      ? Math.max(0, currentStep.preview_count - 1)
      : currentStep.preview_count
    : 0;
  const hasExtraPreviews = extraTrainedPreviewCount > 0;
  const hasConfig = !!currentStep && !!currentStep.config_format;
  const nameError = hasTrainedLoras ? validateExportName(exportName) : "";
  const trimmedName = exportName.trim() || options?.default_export_name || project.name;
  const trimmedTrigger = trigger.trim();
  const outputFilename = `${trimmedName}.${format === "zip" ? "zip" : "safetensors"}`;

  const estimatedBytes = useMemo(() => {
    if (!currentStep) return 0;
    if (format === "safetensors") return currentStep.size;
    let total = currentStep.size;
    if (includePreview && selectedThumbnail) {
      total += selectedThumbnail.size;
      if (includeAllPreviews && hasExtraPreviews) {
        total += selectedThumbnail.source === "trained"
          ? Math.max(0, currentStep.preview_bytes - selectedThumbnail.size)
          : currentStep.preview_bytes;
      }
    }
    if (includeConfig && hasConfig) total += currentStep.config_bytes;
    if (includeMetadata) total += 1024;
    return total;
  }, [currentStep, format, includePreview, selectedThumbnail, includeAllPreviews, hasExtraPreviews, includeConfig, includeMetadata, hasConfig]);

  const clearPrepared = () => {
    setPrepared(null);
    setError("");
    setStatusMessage("");
  };

  function handleProfileChange(nextProfile: string) {
    clearPrepared();
    setProfile(nextProfile);
    const group = options?.profiles.find(item => item.profile === nextProfile);
    if (!group) return;
    const nextSession = pickPreferredSession(group);
    setSessionName(nextSession?.name || "");
    const nextStep = nextSession ? pickPreferredStep(nextSession) : undefined;
    setStepName(nextStep?.name || "");
    setThumbnailId(nextStep?.default_thumbnail_id || "");
    if (!exportNameEdited && options) {
      setExportName(suggestNameForProfile(options.project_name, nextProfile, options.profiles.length > 1));
    }
  }

  function handleSessionChange(nextSessionName: string) {
    clearPrepared();
    setSessionName(nextSessionName);
    const nextSession = currentProfile?.sessions.find(item => item.name === nextSessionName);
    const nextStep = nextSession ? pickPreferredStep(nextSession) : undefined;
    setStepName(nextStep?.name || "");
    setThumbnailId(nextStep?.default_thumbnail_id || "");
  }

  function handleStepChange(nextStepName: string) {
    clearPrepared();
    setStepName(nextStepName);
    const nextStep = currentSession?.steps.find(item => item.name === nextStepName);
    setThumbnailId(nextStep?.default_thumbnail_id || "");
  }

  function triggerDownload(downloadId: string, filename: string) {
    const link = document.createElement("a");
    link.href = `${apiRoot}/internal-lora/export/download/${enc(downloadId)}`;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  async function runExport() {
    if (busy || !hasTrainedLoras || !currentProfile || !currentSession || !currentStep || nameError) return;
    setBusy(true);
    setError("");
    setStatusMessage("");
    try {
      const result = (await loraRequest("internal-lora/export/prepare", {
        ...projectRequestBody,
        profile: currentProfile.profile,
        session: currentSession.name,
        step: currentStep.name,
        format,
        export_name: exportName.trim(),
        trigger: trimmedTrigger,
        include_preview: format === "zip" && includePreview && hasThumbnail,
        thumbnail_id: format === "zip" && includePreview && selectedThumbnail ? selectedThumbnail.id : "",
        include_all_previews: format === "zip" && includePreview && includeAllPreviews && hasExtraPreviews,
        include_metadata: format === "zip" && includeMetadata,
        include_config: format === "zip" && includeConfig && hasConfig,
      })) as PreparedLoraExport;
      setPrepared(result);
      triggerDownload(result.download_id, result.filename);
      const message = `‘${result.filename}’ (${bytes(result.size)}) 다운로드를 시작했습니다.`;
      setStatusMessage(message);
      notify(message);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }

  const downloadHref = prepared
    ? `${apiRoot}/internal-lora/export/download/${enc(prepared.download_id)}`
    : "";

  return (
    <Modal
      title={`${project.name} · LoRA 익스포트`}
      onClose={() => { if (!busy) onClose(); }}
      closeDisabled={busy}
      working={busy}
      backgroundable={false}
      className="internal-lora-export-modal"
    >
      <div className="internal-lora-export-layout">
        <div className="internal-lora-export-scroll">
          {loading ? (
            <p role="status">학습된 LoRA를 확인하는 중입니다…</p>
          ) : loadError ? (
            <p className="field-error" role="alert">{loadError}</p>
          ) : !hasTrainedLoras ? (
            <Empty title="내보낼 학습된 LoRA가 없습니다">
              프로젝트에서 LoRA 학습을 완료한 뒤 다시 익스포트하세요.
            </Empty>
          ) : (
            <>
              <div className="internal-lora-export-summary">
                <span className="internal-lora-export-thumb">
                  {selectedThumbnail?.url ? (
                    <img
                      src={mediaUrl(selectedThumbnail.url)}
                      alt={`${options.project_name} LoRA 썸네일`}
                    />
                  ) : (
                    <Folder size={26} aria-hidden="true" />
                  )}
                </span>
                <div className="internal-lora-export-meta">
                  <div className="internal-lora-actions">
                    <Badge>{categoryLabels[category]}</Badge>
                    <Badge tone="lavender">{currentProfile.label}</Badge>
                    {currentStep.is_entry_representative && <Badge tone="rose">엔트리 대표</Badge>}
                    {!currentStep.is_entry_representative && currentStep.is_session_representative && (
                      <Badge tone="rose">세션 대표</Badge>
                    )}
                  </div>
                  <h3>{options.project_name}</h3>
                  <p>{trimmedTrigger ? `트리거: ${trimmedTrigger}` : "설정된 트리거 키워드 없음"}</p>
                  <small>
                    원본 파일: {currentStep.safetensors} · {bytes(currentStep.size)}
                  </small>
                </div>
              </div>

              <div className="internal-lora-export-grid">
                {options.profiles.length > 1 && (
                  <label className="field">
                    <span>결과 모델</span>
                    <select
                      value={currentProfile.profile}
                      disabled={busy}
                      onChange={event => handleProfileChange(event.target.value)}
                    >
                      {options.profiles.map(group => (
                        <option key={group.profile} value={group.profile}>
                          {group.label} ({group.sessions.length}개 세션)
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                <label className="field">
                  <span>학습 세션</span>
                  <select
                    value={currentSession.name}
                    disabled={busy}
                    onChange={event => handleSessionChange(event.target.value)}
                  >
                    {currentProfile.sessions.map(session => (
                      <option key={session.name} value={session.name}>
                        {sessionOptionLabel(category, session)}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  <span>체크포인트 (STEP)</span>
                  <select
                    value={currentStep.name}
                    disabled={busy}
                    onChange={event => handleStepChange(event.target.value)}
                  >
                    {currentSession.steps.map(step => (
                      <option key={step.name} value={step.name}>
                        {stepOptionLabel(step)}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <label className="field">
                <span>저장 파일명</span>
                <input
                  type="text"
                  value={exportName}
                  disabled={busy}
                  maxLength={MAX_EXPORT_NAME_LENGTH}
                  placeholder={options.default_export_name}
                  onChange={event => {
                    clearPrepared();
                    setExportNameEdited(true);
                    setExportName(event.target.value);
                  }}
                />
                {nameError ? (
                  <span className="field-error" role="alert">{nameError}</span>
                ) : (
                  <span className="field-help">
                    다운로드 파일명: <strong>{outputFilename}</strong> · 예상 용량 {bytes(estimatedBytes)}
                  </span>
                )}
              </label>

              <div className="field">
                <div className="internal-lora-export-field-heading">
                  <label htmlFor={`${formatName}-trigger`}>트리거 키워드</label>
                  {trimmedTrigger && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={busy}
                      onClick={() => {
                        void navigator.clipboard.writeText(trimmedTrigger)
                          .then(() => notify("트리거를 복사했습니다."))
                          .catch(() => notify("트리거를 복사하지 못했습니다."));
                      }}
                    >
                      <Copy size={12} aria-hidden="true" />
                      복사
                    </button>
                  )}
                </div>
                <input
                  id={`${formatName}-trigger`}
                  type="text"
                  value={trigger}
                  disabled={busy}
                  maxLength={MAX_EXPORT_TRIGGER_LENGTH}
                  placeholder="예: @trigger (쉼표로 여러 개 구분)"
                  onChange={event => {
                    clearPrepared();
                    setTrigger(event.target.value);
                  }}
                />
                <span className="field-help">
                  {format === "zip"
                    ? "설정한 트리거는 .safetensors 내부 메타데이터와 .metadata.json에 함께 저장됩니다."
                    : "설정한 트리거는 다운로드되는 .safetensors 파일 내부 메타데이터에 함께 기록됩니다."}
                </span>
              </div>

              <fieldset className="internal-lora-export-options" disabled={busy}>
                <legend>다운로드 형식</legend>
                <label className="internal-lora-export-option" data-checked={format === "zip"}>
                  <input
                    type="radio"
                    name={formatName}
                    value="zip"
                    checked={format === "zip"}
                    onChange={() => { clearPrepared(); setFormat("zip"); }}
                  />
                  <span>
                    <strong>
                      <FileArchive size={14} aria-hidden="true" />
                      공방팩 ZIP (.zip)
                    </strong>
                    <small>
                      LoRA 파일(.safetensors), 썸네일(.preview), 트리거·메타데이터를 묶어 다운로드합니다. 외부 LoRA 관리의 공방팩 탭에 바로 업로드할 수 있습니다.
                    </small>
                  </span>
                </label>

                <label className="internal-lora-export-option" data-checked={format === "safetensors"}>
                  <input
                    type="radio"
                    name={formatName}
                    value="safetensors"
                    checked={format === "safetensors"}
                    onChange={() => { clearPrepared(); setFormat("safetensors"); }}
                  />
                  <span>
                    <strong>
                      <FileBox size={14} aria-hidden="true" />
                      LoRA 파일만 (.safetensors)
                    </strong>
                    <small>
                      선택한 .safetensors 파일만 압축 없이 바로 다운로드합니다.
                    </small>
                  </span>
                </label>
              </fieldset>

              {format === "zip" && (
                <fieldset className="internal-lora-export-options" disabled={busy}>
                  <legend>ZIP 포함 항목</legend>
                  <label className="internal-lora-export-option" data-checked={includeMetadata}>
                    <input
                      type="checkbox"
                      checked={includeMetadata}
                      onChange={event => { clearPrepared(); setIncludeMetadata(event.target.checked); }}
                    />
                    <span>
                      <strong>메타데이터 포함 (.metadata.json)</strong>
                      <small>
                        {trimmedTrigger ? `트리거(${trimmedTrigger}), ` : "트리거, "}
                        베이스 모델({currentProfile.label}), 설명 및 SHA-256 정보를 포함합니다.
                      </small>
                    </span>
                  </label>

                  <label
                    className={`internal-lora-export-option${!hasThumbnail ? " disabled" : ""}`}
                    data-checked={includePreview && hasThumbnail}
                  >
                    <input
                      type="checkbox"
                      checked={includePreview && hasThumbnail}
                      disabled={!hasThumbnail}
                      onChange={event => {
                        clearPrepared();
                        setIncludePreview(event.target.checked);
                        if (!event.target.checked) setIncludeAllPreviews(false);
                      }}
                    />
                    <span>
                      <strong>썸네일 이미지 포함 (.preview)</strong>
                      <small>
                        {selectedThumbnail
                          ? `선택한 썸네일 1장을 ${trimmedName}.preview 파일로 함께 저장합니다 (${bytes(selectedThumbnail.size)}).`
                          : "저장된 썸네일 또는 미리보기 이미지가 없습니다."}
                      </small>
                    </span>
                  </label>

                  {includePreview && thumbnails.length > 1 && (
                    <div className="internal-lora-export-thumb-picker" role="group" aria-label="내보낼 썸네일 선택">
                      <span className="internal-lora-export-thumb-picker-label">
                        썸네일 선택 ({thumbnails.length}장 중 1장)
                      </span>
                      <div className="internal-lora-export-thumb-grid">
                        {thumbnails.map((thumb, index) => {
                          const active = selectedThumbnail?.id === thumb.id;
                          const label = thumbnailLabel(thumb, index);
                          return (
                            <button
                              key={thumb.id}
                              type="button"
                              className={`internal-lora-export-thumb-choice${active ? " selected" : ""}`}
                              disabled={busy}
                              aria-pressed={active}
                              aria-label={`${label} 썸네일 선택 (${thumb.filename})`}
                              onClick={() => { clearPrepared(); setThumbnailId(thumb.id); }}
                            >
                              <img src={mediaUrl(thumb.url)} alt={`${label} 썸네일`} loading="lazy" />
                              <span className="internal-lora-export-thumb-caption">
                                {active && <Check size={11} aria-hidden="true" />}
                                <span>{label}</span>
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {hasExtraPreviews && includePreview && (
                    <label className="internal-lora-export-option" data-checked={includeAllPreviews}>
                      <input
                        type="checkbox"
                        checked={includeAllPreviews}
                        onChange={event => { clearPrepared(); setIncludeAllPreviews(event.target.checked); }}
                      />
                      <span>
                        <strong>추가 미리보기 이미지 모두 포함 ({extraTrainedPreviewCount}장)</strong>
                        <small>
                          나머지 학습 미리보기 이미지를 하위 폴더({trimmedName}_previews/)에 함께 저장합니다.
                        </small>
                      </span>
                    </label>
                  )}

                  <label
                    className={`internal-lora-export-option${!hasConfig ? " disabled" : ""}`}
                    data-checked={includeConfig && hasConfig}
                  >
                    <input
                      type="checkbox"
                      checked={includeConfig && hasConfig}
                      disabled={!hasConfig}
                      onChange={event => { clearPrepared(); setIncludeConfig(event.target.checked); }}
                    />
                    <span>
                      <strong>
                        학습 설정 파일 포함
                        {currentStep.config_format ? ` (${currentStep.config_format.toUpperCase()})` : ""}
                      </strong>
                      <small>
                        {hasConfig
                          ? `저장된 학습 설정 파일을 함께 포함합니다 (${bytes(currentStep.config_bytes)}).`
                          : "이 STEP에는 저장된 학습 설정 파일이 없습니다."}
                      </small>
                    </span>
                  </label>
                </fieldset>
              )}

              {error && <p className="field-error" role="alert">{error}</p>}
              {statusMessage && <p className="internal-lora-export-status" role="status">{statusMessage}</p>}
              {prepared && (
                <div className="internal-lora-actions">
                  <a className="button secondary small" href={downloadHref} download={prepared.filename}>
                    <Download size={13} aria-hidden="true" />
                    다시 다운로드 ({bytes(prepared.size)})
                  </a>
                </div>
              )}
            </>
          )}
        </div>

        <div className="modal-actions internal-lora-export-footer">
          <button type="button" className="button" disabled={busy} onClick={onClose}>
            닫기
          </button>
          {hasTrainedLoras && (
            <button
              type="button"
              className="button primary"
              disabled={busy || !!nameError}
              onClick={() => void runExport()}
            >
              <Download size={15} aria-hidden="true" />
              {busy
                ? "익스포트 준비 중…"
                : format === "zip"
                  ? "ZIP 다운로드"
                  : ".safetensors 다운로드"}
            </button>
          )}
        </div>
      </div>
    </Modal>
  );
}
