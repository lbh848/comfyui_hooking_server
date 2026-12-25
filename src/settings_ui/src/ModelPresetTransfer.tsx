import { useEffect, useRef, useState, type ReactNode } from "react";
import { Check, Download, FileArchive, KeyRound, RefreshCw, Upload, X } from "lucide-react";
import { AssetExportProgress } from "./AssetExportProgress";
import { Badge, Modal, Note } from "./components";
import { bytes } from "./formatBytes";
import { IllustrationFeedback, IllustrationLoading } from "./IllustBackups";
import { LoraPageLink } from "./IllustLoras";
import { useModelSettingsScope } from "./ModelSettingsScope";
import {
  discardImport, errorStatus, importJobMissing, isImportJobActive, loadExportPlan, modelPresetTransferApi, rejectedByServer, reloadImportPlan, transferResponse, uploadCancelled, uploadPresetZip, useModelPresetImportJob,
  type ExportPlan, type ExportSelection, type ImportJobItem, type ImportLora, type InspectedPreset, type TransferSource,
} from "./modelPresetTransferApi";
import { ResourceThumbnail } from "./ResourceThumbnail";
import { useUnsavedChanges } from "./unsavedChanges";
import { formatAssetExportElapsed, useAssetExportJob } from "./useAssetExportJob";
import { useOptionalWorkshopNavigation } from "./WorkshopNavigation";
import "./assetExport.css";

export type TransferPreset = { id: string; name: string };
export const presetExportTitle = (name: string) => `${name} · 그림 모델 프리셋 익스포트`;
export const presetImportTitle = "그림 모델 프리셋 임포트";

const sourceLabels: Record<TransferSource, string> = { civitai: "Civitai", huggingface: "Hugging Face", civarchive: "CivArchive", "": "" };
const itemStates: Record<ImportJobItem["status"], string> = { queued: "대기", running: "진행 중", completed: "완료", failed: "실패", skipped: "건너뜀" };
// The server reports 0 when it does not know the size.
const fileSize = (size: number) => size > 0 ? bytes(size) : "용량 미확인";
const messageOf = (error: unknown) => error instanceof Error ? error.message : String(error);
const expiredZip = "업로드한 ZIP 파일의 보관 시간이 지났습니다. ZIP 파일을 다시 선택하세요.";
const fileName = (path: string) => path.replaceAll("\\", "/").split("/").pop() || path;

/** Links can come from someone else's ZIP, so only plain HTTPS pages are opened. */
function httpsUrl(value: string): string {
  try { return new URL(value).protocol === "https:" ? value : ""; } catch { return ""; }
}

function TransferSummary({ workflow, loraCount, styleRefCount, children }: { workflow: string; loraCount: number; styleRefCount: number; children?: ReactNode }) {
  return <dl className="illust-bot-transfer-metrics">
    <div><dt>워크플로우</dt><dd><strong>{workflow || "없음"}</strong></dd></div>
    <div><dt>LoRA</dt><dd><strong>{loraCount}개</strong></dd></div>
    <div><dt>STYLE_REF 이미지</dt><dd><strong>{styleRefCount}장</strong></dd></div>
    {children}
  </dl>;
}

function TransferIssues({ blockers, warnings }: { blockers: string[]; warnings: string[] }) {
  return <>
    {blockers.map((text, index) => <p className="field-error" role="alert" key={`blocker-${index}`}>{text}</p>)}
    {warnings.map((text, index) => <Note key={`warning-${index}`}>{text}</Note>)}
  </>;
}

function LoraCard({ name, thumbnail, url, detail, badges, children }: { name: string; thumbnail: string; url: string; detail: string; badges: ReactNode; children?: ReactNode }) {
  return <li className="illust-lora-entry">
    <div className="illust-lora-identity">
      <div className="illust-lora-thumbnail"><ResourceThumbnail name={name} thumbnail={thumbnail} /></div>
      <div className="illust-lora-summary">
        <strong>{name} <LoraPageLink name={name} url={httpsUrl(url)} /></strong>
        <small>{detail}</small>
        <div className="illust-actions">{badges}</div>
      </div>
    </div>
    {children}
  </li>;
}

export function ModelPresetExportDialog({ preset, pending, onClose, onRunningChange }: {
  preset: TransferPreset;
  pending: boolean;
  onClose: () => void;
  onRunningChange: (running: boolean) => void;
}) {
  const { transferWorkshop } = useModelSettingsScope();
  const [plan, setPlan] = useState<ExportPlan | null>(null);
  const [planError, setPlanError] = useState("");
  const [planRevision, setPlanRevision] = useState(0);
  const [selections, setSelections] = useState<Record<string, ExportSelection>>({});
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [changed, setChanged] = useState(false);
  const [offerReload, setOfferReload] = useState(false);
  const title = presetExportTitle(preset.name);
  const exportJob = useAssetExportJob<unknown, unknown>({
    fetchResponse: transferResponse,
    jobsPath: "export/jobs",
    downloadPathPrefix: `${modelPresetTransferApi}/export/download`,
    conflictMessage: "프리셋이 변경되었습니다. 익스포트 구성을 다시 불러오세요.",
    onValidationConflict: () => setChanged(true),
    onCompleted: job => setMessage(`‘${job.filename}’ (${bytes(job.size)}) 다운로드를 시작했습니다.`),
    onCancelled: () => setMessage("ZIP 익스포트를 취소했습니다."),
    onFailed: setError,
  });
  const busy = starting || exportJob.isRunning;

  useEffect(() => {
    const controller = new AbortController();
    setPlan(null); setPlanError(""); setError(""); setMessage(""); setChanged(false); setOfferReload(false);
    void loadExportPlan(transferWorkshop, preset.id, controller.signal).then(next => {
      if (controller.signal.aborted) return;
      // Reloading after a conflict keeps the choices for LoRAs that are still present.
      setSelections(current => Object.fromEntries(next.loras.map(lora => [lora.key, {
        key: lora.key,
        include_file: lora.can_include_file && (current[lora.key]?.include_file ?? lora.include_file),
        include_thumbnail: lora.has_thumbnail && (current[lora.key]?.include_thumbnail ?? lora.include_thumbnail),
      }])));
      setPlan(next);
    }).catch(cause => { if (!controller.signal.aborted) setPlanError(messageOf(cause)); });
    return () => controller.abort();
  }, [transferWorkshop, preset.id, planRevision]);
  useEffect(() => {
    onRunningChange(busy);
    return () => onRunningChange(false);
  }, [busy, onRunningChange]);
  useUnsavedChanges({ label: title, busy, busyLabel: "익스포트 중", modalTitle: title });

  const included = plan?.loras.filter(lora => selections[lora.key]?.include_file) || [];
  const reloadPlan = () => { exportJob.clear(); setPlanRevision(value => value + 1); };

  function select(key: string, change: Partial<ExportSelection>) {
    setSelections(current => ({ ...current, [key]: { ...current[key], ...change } }));
    exportJob.clear(); setError(""); setMessage("");
  }
  async function start() {
    if (!plan || busy || pending) return;
    setStarting(true); setError(""); setMessage(""); setOfferReload(false);
    try {
      await exportJob.start({
        workshop: transferWorkshop, preset_id: preset.id, revision: plan.revision,
        selections: plan.loras.map(lora => selections[lora.key]),
      });
    } catch (cause) {
      setError(messageOf(cause));
      // A LoRA file or thumbnail may have disappeared since the plan was loaded.
      setOfferReload(errorStatus(cause) === 400);
    } finally { setStarting(false); }
  }

  return <Modal title={title} onClose={onClose} closeDisabled={busy} className="illust-bot-transfer-modal model-preset-transfer-modal">
    <div className="illust-bot-transfer-body"><div className="illust-bot-transfer-panel">
      {!plan ? planError ? <IllustrationLoading error={planError} retry={reloadPlan} />
        : <p role="status">프리셋과 LoRA 파일을 확인하는 중입니다…</p> : <>
        <div className="illust-bot-transfer-target"><span>익스포트 대상 프리셋</span><strong>{plan.preset.name}</strong></div>
        <TransferSummary workflow={plan.workflow.name} loraCount={plan.loras.length} styleRefCount={plan.style_ref_image_count} />
        <TransferIssues blockers={plan.blockers} warnings={plan.warnings} />
        {!!plan.loras.length && <fieldset className="illust-form" disabled={busy}>
          <h3 className="illust-lora-heading">LoRA · {plan.loras.length}개</h3>
          <ul className="illust-lora-selected" aria-label="익스포트할 LoRA">{plan.loras.map(lora => {
            const selection = selections[lora.key];
            return <LoraCard key={lora.key} name={lora.name} thumbnail={lora.thumbnail_url} url={lora.source_url} detail={lora.file_exists ? fileSize(lora.size) : lora.lora_path} badges={<>
              <Badge tone={lora.has_link ? "green" : "neutral"}>{lora.has_link ? ["링크 있음", sourceLabels[lora.source]].filter(Boolean).join(" · ") : "링크 없음"}</Badge>
              {lora.internal && <Badge tone="lavender">내부 LoRA</Badge>}
              {!lora.file_exists && <Badge tone="rose">파일 없음</Badge>}
            </>}>
              {lora.link_note && <p className="field-help">{lora.link_note}</p>}
              <div className="illust-actions" role="group" aria-label={`${lora.name} 포함 항목`}>
                <label className="illust-check"><input type="checkbox" checked={selection.include_file} disabled={!lora.can_include_file} onChange={event => select(lora.key, { include_file: event.target.checked })} />LoRA 파일 포함</label>
                <label className="illust-check"><input type="checkbox" checked={selection.include_thumbnail} disabled={!lora.has_thumbnail} onChange={event => select(lora.key, { include_thumbnail: event.target.checked })} />썸네일 포함</label>
              </div>
              {!lora.has_link && !selection.include_file && <p className="field-error" role="status">링크와 LoRA 파일이 모두 없어 받는 사람이 이 LoRA를 설정할 수 없습니다.</p>}
            </LoraCard>;
          })}</ul>
        </fieldset>}
      </>}
    </div></div>
    {/* Outside the scrolling body, so it stays visible wherever the LoRA list is scrolled. */}
    <div className="model-preset-transfer-status">
      <IllustrationFeedback error={error} />
      {(changed || offerReload) && <div className="illust-actions"><button type="button" className="button" disabled={busy} onClick={reloadPlan}><RefreshCw size={14} />익스포트 구성 다시 불러오기</button></div>}
      <AssetExportProgress actionLabel="익스포트" job={exportJob.job} cancelling={exportJob.cancelling} itemLabel="LoRA" itemUnit="개" downloadUrl={exportJob.downloadUrl} onCancel={() => void exportJob.cancel()} />
      <IllustrationFeedback message={message} />
    </div>
    <div className="illust-actions illust-dialog-actions illust-bot-transfer-footer">
      <span className="field-help" role="status">{pending ? "변경 사항을 자동 저장한 뒤 익스포트할 수 있습니다."
        : plan ? `포함할 LoRA 파일 ${included.length}개 · ${bytes(included.reduce((sum, lora) => sum + (lora.size || 0), 0))}` : ""}</span>
      <button type="button" className="button" disabled={busy} onClick={onClose}>닫기</button>
      <button type="button" className="button primary" disabled={!plan || busy || pending || changed || !!plan.blockers.length} onClick={() => void start()}><Download size={14} />{busy ? "ZIP 생성 중…" : "ZIP 익스포트"}</button>
    </div>
  </Modal>;
}

function importActionText(lora: ImportLora): string {
  if (lora.action === "reuse") return "이미 설치된 LoRA를 사용합니다.";
  if (lora.action === "install") return "ZIP에 포함된 파일로 설치합니다.";
  if (lora.action === "download") return `${sourceLabels[lora.source] || "링크"}에서 다운로드합니다.`;
  return "ZIP에 파일이 없고 다운로드할 수도 없어 설정할 수 없습니다.";
}

function importItemState(item: ImportJobItem, cancelled: boolean): string {
  return cancelled && item.status === "skipped" && item.action !== "unavailable" ? "취소됨" : itemStates[item.status];
}

/** Totals leave out LoRAs of unknown size, so say when the real one is larger. */
function totalSize(size: number, loras: ImportLora[]): string {
  if (!loras.some(lora => !(lora.size > 0))) return bytes(size);
  return size > 0 ? `${bytes(size)} 이상` : fileSize(0);
}

function ProgressTrack({ label, percent }: { label: string; percent: number }) {
  const value = Math.max(0, Math.min(100, Math.round(percent || 0)));
  return <div className="asset-export-progress-track" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={value}>
    <span style={{ width: `${value}%` }} />
  </div>;
}

export function ModelPresetImportDialog({ existingNames, pending, onImported, onClose, onRunningChange }: {
  existingNames: string[];
  pending: boolean;
  onImported: () => Promise<void>;
  onClose: () => void;
  onRunningChange: (running: boolean) => void;
}) {
  const { transferWorkshop } = useModelSettingsScope();
  const navigation = useOptionalWorkshopNavigation();
  const [file, setFile] = useState<File | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [uploadPercent, setUploadPercent] = useState<number | null>(null);
  const [inspected, setInspected] = useState<InspectedPreset | null>(null);
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [applying, setApplying] = useState(false);
  // The start request got no answer, so an import may be in progress.
  const [unresolved, setUnresolved] = useState(false);
  const [retryNeedsKey, setRetryNeedsKey] = useState(false);
  const upload = useRef<(() => void) | null>(null);
  const stagedImport = useRef("");
  // Stays set while the server may still be using the staged ZIP.
  const jobMayRun = useRef(false);

  const importJob = useModelPresetImportJob(() => {
    stagedImport.current = "";
    setApplying(true);
    void onImported()
      .catch(cause => setError(`프리셋은 추가했지만 프리셋 목록을 불러오지 못했습니다. 창을 닫고 프리셋 새로고침을 누르세요. ${messageOf(cause)}`))
      .finally(() => setApplying(false));
  });
  const { job } = importJob;
  const working = importJob.requesting || importJob.running || applying;
  const completed = job?.status === "completed";
  const stopped = job?.status === "failed" || job?.status === "cancelled";
  const plan = inspected?.plan;
  const items = new Map((job?.items || []).map(item => [item.key, item]));
  const countedItems = (job?.items || []).filter(item => item.action !== "unavailable");
  const installs = (plan?.loras || []).filter(lora => lora.action === "install" || lora.action === "download");

  useEffect(() => { if (job && !isImportJobActive(job)) jobMayRun.current = false; }, [job]);
  useEffect(() => {
    onRunningChange(working || unresolved);
    return () => onRunningChange(false);
  }, [working, unresolved, onRunningChange]);
  useEffect(() => () => {
    upload.current?.();
    if (stagedImport.current && !jobMayRun.current) discardImport(stagedImport.current);
    stagedImport.current = "";
  }, []);
  useUnsavedChanges({ label: presetImportTitle, busy: inspecting || working || unresolved, busyLabel: unresolved && !working ? "임포트 확인 필요" : "임포트 중", modalTitle: presetImportTitle });

  async function inspect(next: File) {
    if (stagedImport.current && !jobMayRun.current) discardImport(stagedImport.current);
    stagedImport.current = "";
    jobMayRun.current = false;
    importJob.clear();
    setInspected(null); setError(""); setMessage(""); setUnresolved(false); setRetryNeedsKey(false); setFile(next);
    if (!next.name.toLocaleLowerCase().endsWith(".zip")) {
      setError("확장자가 .zip인 그림 모델 프리셋 익스포트 파일을 선택하세요.");
      return;
    }
    setInspecting(true); setUploadPercent(0);
    const request = uploadPresetZip(transferWorkshop, next, setUploadPercent);
    upload.current = request.abort;
    try {
      const result = await request.promise;
      stagedImport.current = result.import_id;
      setInspected(result);
      setName(result.plan.suggested_name);
    } catch (cause) {
      if (uploadCancelled(cause)) { setFile(null); setMessage(messageOf(cause)); }
      else setError(messageOf(cause));
    } finally { upload.current = null; setInspecting(false); setUploadPercent(null); }
  }

  function requestFileAgain(reason: string) {
    stagedImport.current = "";
    importJob.clear();
    setInspected(null); setFile(null); setUnresolved(false);
    setError(reason);
  }
  async function inspectAgain(importId: string) {
    importJob.clear();
    setError(""); setInspecting(true); setUploadPercent(100);
    try {
      const result = await reloadImportPlan(importId);
      setInspected(result);
      setName(current => nameProblem(current) ? result.plan.suggested_name : current);
    } catch (cause) {
      if (errorStatus(cause) === 404) requestFileAgain(expiredZip);
      else setError(messageOf(cause));
    } finally { setInspecting(false); setUploadPercent(null); }
  }

  const trimmed = name.trim();
  function nameProblem(value: string): string {
    const candidate = value.trim().toLocaleLowerCase();
    if (!candidate) return "프리셋 이름을 입력하세요.";
    return existingNames.some(item => item.toLocaleLowerCase() === candidate) ? "같은 이름의 프리셋이 있습니다." : "";
  }
  // The name can also be corrected before the remaining items are retried.
  const nameEditable = !working && !unresolved && (!job || stopped);
  // A preset saved late already uses this name, and its retry reports the job as
  // completed, so the server checks duplicates for retries.
  const nameError = plan && nameEditable && !(stopped && trimmed) ? nameProblem(name) : "";

  async function run(action: () => Promise<void>) {
    setError(""); setMessage(""); setRetryNeedsKey(false);
    jobMayRun.current = true;
    try {
      await action();
      setUnresolved(false);
    } catch (cause) {
      const rejected = rejectedByServer(cause);
      if (rejected) jobMayRun.current = false;
      setUnresolved(!rejected);
      if (errorStatus(cause) === 404) {
        requestFileAgain(unresolved ? importJobMissing : expiredZip);
        // An unanswered start may have finished, which also uses up its ZIP.
        if (unresolved) void onImported().catch(() => {});
      } else if (errorStatus(cause) === 400 && inspected) {
        // The refusal can be about a missing API key, which the plan reports.
        const result = await reloadImportPlan(inspected.import_id).catch(() => null);
        // Another ZIP may have been selected while this was loading.
        if (!result || stagedImport.current !== inspected.import_id) return;
        if (job) setRetryNeedsKey(result.plan.requires_civitai_key);
        else setInspected(result);
      }
    }
  }
  const openApiKeys = navigation && <button type="button" className="button" onClick={() => navigation.navigate("setting", "other-api")}><KeyRound size={14} />기타 API 관리로 이동</button>;
  const uploading = inspecting && (uploadPercent === null || uploadPercent < 100);
  // Another ZIP would lose track of an import that may be in progress.
  const fileLocked = inspecting || working || unresolved;

  return <Modal title={presetImportTitle} onClose={onClose} closeDisabled={inspecting || working && !importJob.disconnected} working={inspecting || working} className="illust-bot-transfer-modal model-preset-transfer-modal">
    <div className="illust-bot-transfer-body"><div className="illust-bot-transfer-panel">
      <label className={`illust-bot-transfer-upload ${fileLocked ? "disabled" : ""}`}>
        <input type="file" accept=".zip,application/zip" disabled={fileLocked} onChange={event => {
          const next = event.target.files?.[0];
          event.target.value = "";
          if (next) void inspect(next);
        }} />
        <FileArchive size={20} aria-hidden="true" />
        <span className="illust-bot-transfer-upload-text">
          <strong>{file ? file.name : "그림 모델 프리셋 ZIP 파일 선택"}</strong>
          <small role="status">{uploading ? `ZIP 파일 업로드 중…${uploadPercent === null ? "" : ` ${uploadPercent}%`}`
            : inspecting ? "ZIP 파일 구성을 확인하는 중…"
            : file ? `${bytes(file.size)}${fileLocked ? "" : " · 다른 ZIP 파일을 선택하려면 클릭하세요."}` : "그림 모델 설정에서 익스포트한 .zip 파일을 선택하세요."}</small>
        </span>
      </label>
      {uploading && <ProgressTrack label="ZIP 파일 업로드 진행률" percent={uploadPercent ?? 0} />}
      {uploading && <div className="illust-actions"><button type="button" className="button" onClick={() => upload.current?.()}><X size={14} />업로드 취소</button></div>}

      {plan && <>
        {!completed && <div>
          <label className="field">프리셋 이름<input required maxLength={80} value={name} disabled={inspecting || !nameEditable} aria-invalid={!!nameError} onChange={event => setName(event.target.value)} /></label>
          {nameError && <p className="field-error" role="alert">{nameError}</p>}
        </div>}
        <TransferSummary workflow={plan.workflow.name} loraCount={plan.loras.length} styleRefCount={plan.style_ref_image_count}>
          <div><dt>설치 용량</dt><dd><strong>{totalSize(plan.install_size, installs)}</strong><small>다운로드 {totalSize(plan.download_size, installs.filter(lora => lora.action === "download"))}</small></dd></div>
        </TransferSummary>
        {!completed && <TransferIssues blockers={plan.blockers} warnings={plan.warnings} />}
        {!job && (plan.requires_civitai_key || !!plan.blockers.length) && <div>
          {plan.requires_civitai_key && <p className="field-error" role="alert">LoRA를 다운로드하려면 Civitai API 키가 필요합니다. 설정의 기타 API 관리에서 Civitai API 키를 입력한 뒤 ZIP 파일을 다시 확인하세요.</p>}
          <div className="illust-actions">
            {plan.requires_civitai_key && openApiKeys}
            <button type="button" className="button" disabled={inspecting || working} onClick={() => void inspectAgain(inspected.import_id)}><RefreshCw size={14} />ZIP 파일 다시 확인</button>
          </div>
        </div>}
        {!!plan.loras.length && <>
          <h3 className="illust-lora-heading">LoRA · {plan.loras.length}개</h3>
          <ul className="illust-lora-selected" aria-label="임포트할 LoRA">{plan.loras.map(lora => {
            const item = items.get(lora.key);
            return <LoraCard key={lora.key} name={lora.name} thumbnail={lora.thumbnail_url} url={lora.source_url} detail={fileSize(lora.size)}
              badges={item && <Badge tone={item.status === "completed" ? "green" : item.status === "failed" ? "rose" : item.status === "running" ? "lavender" : "neutral"}>{importItemState(item, job?.status === "cancelled")}</Badge>}>
              {lora.action === "unavailable" ? <Note>{importActionText(lora)}</Note>
                : <p className="field-help">{importActionText(lora)}{lora.renamed && ` 저장할 파일 이름: ${fileName(lora.target_path)}`}</p>}
              {item?.status === "running" && <>
                <ProgressTrack label={`${lora.name} 진행률`} percent={item.percent} />
                {item.action === "download" && <p className="field-help">{bytes(item.downloaded)} / {fileSize(item.size)}</p>}
              </>}
              {item?.error && <p className="field-error" role="alert">{item.error}</p>}
            </LoraCard>;
          })}</ul>
        </>}
      </>}
    </div></div>
    <div className="model-preset-transfer-status">
      <IllustrationFeedback error={error || importJob.error} />
      {importJob.disconnected && <div className="illust-actions"><button type="button" className="button" onClick={importJob.reconnect}><RefreshCw size={14} />진행 상태 다시 확인</button></div>}
      {stopped && retryNeedsKey && openApiKeys && <div className="illust-actions">{openApiKeys}</div>}
      {job && <section className={`asset-export-progress-card ${completed ? "is-completed" : ""}`} aria-label="프리셋 임포트 진행 상태">
        <div className="asset-export-progress-head">
          <div className="asset-export-progress-title" role="status">
            {completed && <Check size={16} aria-hidden="true" />}
            <strong>{completed ? "임포트 완료" : job.status === "failed" ? "임포트 실패" : job.status === "cancelled" ? "임포트 취소됨"
              : job.cancel_requested ? "임포트 취소 중…" : job.status === "queued" ? "임포트 대기 중…" : job.phase === "preset" ? "프리셋 추가 중…" : "LoRA 설정 중…"}</strong>
          </div>
          {importJob.running && <button type="button" className="button secondary" disabled={importJob.requesting || job.cancel_requested} onClick={() => void importJob.cancel().catch(() => {})}><X size={14} aria-hidden="true" />{job.cancel_requested ? "취소 중…" : "임포트 취소"}</button>}
        </div>
        <ProgressTrack label="프리셋 임포트 진행률" percent={job.percent} />
        <div className="asset-export-progress-meta">
          <span>{Math.round(job.percent)}% {countedItems.length > 0 && ` · LoRA ${countedItems.filter(item => item.status === "completed").length} / ${countedItems.length}개`}</span>
          <span className="asset-export-progress-elapsed">{importJob.running ? "경과" : "소요"} {formatAssetExportElapsed(job.elapsed_seconds)}</span>
        </div>
        {completed && job.preset && <p className="illust-success" role="status">{applying ? `‘${job.preset.name}’ 프리셋을 추가하고 목록을 불러오는 중…` : `‘${job.preset.name}’ 프리셋을 추가했습니다.`}</p>}
        {stopped && <p className="field-error" role="alert">{job.error && `${job.error} `}프리셋은 추가되지 않았습니다. 이미 설치된 LoRA는 그대로 유지됩니다.</p>}
      </section>}
      {message && <p className="field-help" role="status">{message}</p>}
    </div>
    <div className="illust-actions illust-dialog-actions illust-bot-transfer-footer">
      {pending && !completed && <span className="field-help" role="status">변경 사항을 자동 저장한 뒤 임포트할 수 있습니다.</span>}
      <button type="button" className="button" disabled={inspecting || working && !importJob.disconnected} onClick={onClose}>닫기</button>
      {stopped ? <button type="button" className="button primary" disabled={working || inspecting || pending || !!nameError} onClick={() => void run(() => importJob.retry(trimmed))}><RefreshCw size={14} />남은 항목 다시 시도</button>
        : !completed && <button type="button" className="button primary"
          disabled={!inspected || !plan || inspecting || working || pending || !!nameError || !!plan.blockers.length || plan.requires_civitai_key}
          onClick={() => { if (inspected) void run(() => importJob.start(inspected.import_id, trimmed)); }}><Upload size={14} />{working ? "임포트 중…" : "새 프리셋으로 임포트"}</button>}
    </div>
  </Modal>;
}
