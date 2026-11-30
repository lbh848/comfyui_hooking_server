import { useEffect, useId, useRef, useState } from "react";
import { ArrowRight, Download, FileArchive, Upload } from "lucide-react";
import { Badge, Modal, Note, Panel, SettingsTabs } from "./components";
import { IllustrationFeedback } from "./IllustBackups";
import { useBotApi } from "./BotApiScope";
import { enc, illustrationApi } from "./illustration";
import { bytes } from "./formatBytes";

type TransferMode = "export" | "import";

type ExportOptions = {
  includeLoras: boolean;
  includeExtras: boolean;
  includeAllImages: boolean;
};

type MissingLora = {
  lora_path: string;
  name: string;
  character: string;
  card: string;
};

type ExportSummary = {
  bot_name: string;
  options: {
    include_loras: boolean;
    include_extras: boolean;
    include_all_images: boolean;
  };
  character_count: number;
  main_character_count: number;
  extra_character_count: number;
  excluded_extra_count: number;
  image_count: number;
  image_bytes: number;
  character_file_count: number;
  character_file_bytes: number;
  lora_count: number;
  lora_bytes: number;
  estimated_total_bytes: number;
  missing_lora_count: number;
  missing_loras: MissingLora[];
  has_word_replacements: boolean;
  system_prompt_preset_name: string;
};

type PreparedExport = {
  download_id: string;
  filename: string;
  size: number;
  summary: ExportSummary;
};

type InspectedImport = {
  import_id: string;
  source_bot_name: string;
  suggested_name: string;
  source_name_available: boolean;
  exported_at: string;
  archive_size: number;
  options: {
    include_loras: boolean;
    include_extras: boolean;
    include_all_images: boolean;
  };
  summary: {
    character_count: number;
    main_character_count: number;
    extra_character_count: number;
    image_count: number;
    image_bytes: number;
    character_file_count: number;
    character_file_bytes: number;
    lora_count: number;
    lora_bytes: number;
    has_word_replacements: boolean;
    system_prompt_preset_name: string;
  };
  warnings: string[];
};

type ImportedBotResult = {
  bot_name: string;
  summary: {
    character_count: number;
    main_character_count: number;
    extra_character_count: number;
    image_count: number;
    restored_lora_count: number;
    reused_lora_count: number;
    dropped_lora_count: number;
  };
  warnings: string[];
};

const modeLabels: Record<TransferMode, string> = {
  export: "익스포트",
  import: "임포트",
};

const STORAGE_NAME_RE = /^[A-Za-z0-9_.-]+$/;
const WINDOWS_RESERVED_STEMS = new Set([
  "CON", "PRN", "AUX", "NUL",
  ...Array.from({ length: 9 }, (_, index) => `COM${index + 1}`),
  ...Array.from({ length: 9 }, (_, index) => `LPT${index + 1}`),
]);

function validateBotNameInput(value: string, existingBotNames: readonly string[]): string {
  const name = value.trim();
  if (!name) return "새 봇 이름을 입력하세요.";
  if (!STORAGE_NAME_RE.test(name)) {
    return "봇 이름에는 영문 대소문자, 숫자, 밑줄(_), 하이픈(-), 마침표(.)만 사용할 수 있습니다.";
  }
  if (name === "." || name === ".." || name.endsWith(".")) {
    return "봇 이름은 마침표로만 구성하거나 마침표로 끝낼 수 없습니다.";
  }
  if (WINDOWS_RESERVED_STEMS.has(name.split(".", 1)[0].toUpperCase())) {
    return `봇 이름에 Windows 예약 이름 '${name}'을 사용할 수 없습니다.`;
  }
  if (existingBotNames.some(item => item.toLocaleLowerCase() === name.toLocaleLowerCase())) {
    return "이미 존재하는 봇 이름입니다. 다른 이름을 입력하세요.";
  }
  return "";
}

function formatExportedAt(value: string): string {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("ko-KR");
}

function uploadInspectZip(
  file: File,
  onProgress: (percent: number | null) => void,
): { promise: Promise<InspectedImport>; abort: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<InspectedImport>((resolve, reject) => {
    const formData = new FormData();
    formData.append("file", file);
    xhr.open("POST", `${illustrationApi}/bot_mode/import/inspect`);
    xhr.setRequestHeader("X-Comfy-Settings", "1");
    xhr.setRequestHeader("X-Comfy-Settings-Schema", "2");
    xhr.upload.onprogress = event => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
      } else {
        onProgress(null);
      }
    };
    xhr.onload = () => {
      let parsed: Record<string, unknown> | null = null;
      try {
        parsed = JSON.parse(xhr.responseText) as Record<string, unknown>;
      } catch {
        parsed = null;
      }
      if (xhr.status === 404 && !parsed) {
        reject(new Error("삽화 기능을 사용하려면 설정 서버를 다시 시작하세요."));
        return;
      }
      if (xhr.status < 200 || xhr.status >= 300 || !parsed || parsed.success === false || parsed.error) {
        reject(new Error(String(parsed?.error || `ZIP 파일을 검사하지 못했습니다 (${xhr.status}).`)));
        return;
      }
      resolve(parsed as unknown as InspectedImport);
    };
    xhr.onerror = () => reject(new Error("ZIP 파일 업로드 중 연결이 끊어졌습니다."));
    xhr.onabort = () => reject(new Error("ZIP 파일 검사를 취소했습니다."));
    xhr.send(formData);
  });
  return { promise, abort: () => xhr.abort() };
}

export function botTransferTitle(botName: string) {
  return `${botName} · 익스포트/임포트`;
}

export function IllustBotTransfer({
  botName,
  existingBotNames,
  onClose,
  onCatalogChange,
  onOpenBot,
}: {
  botName: string;
  existingBotNames: string[];
  onClose: () => void;
  onCatalogChange: () => void;
  onOpenBot: (name: string) => void;
}) {
  const api = useBotApi();
  const tabsId = useId();
  const [mode, setMode] = useState<TransferMode>("export");

  // Export state
  const [options, setOptions] = useState<ExportOptions>({
    includeLoras: false,
    includeExtras: false,
    includeAllImages: false,
  });
  const [preview, setPreview] = useState<ExportSummary | null>(null);
  const [previewLoading, setPreviewLoading] = useState(true);
  const [previewError, setPreviewError] = useState("");
  const [exportBusy, setExportBusy] = useState(false);
  const [exportError, setExportError] = useState("");
  const [exportMessage, setExportMessage] = useState("");
  const [preparedExport, setPreparedExport] = useState<PreparedExport | null>(null);

  // Import state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [inspectBusy, setInspectBusy] = useState(false);
  const [uploadPercent, setUploadPercent] = useState<number | null>(null);
  const [inspected, setInspected] = useState<InspectedImport | null>(null);
  const [targetName, setTargetName] = useState("");
  const [importBusy, setImportBusy] = useState(false);
  const [importError, setImportError] = useState("");
  const [importMessage, setImportMessage] = useState("");
  const [importedResult, setImportedResult] = useState<ImportedBotResult | null>(null);

  const stagedImportIdRef = useRef("");
  const fileInputRef = useRef<HTMLInputElement>(null);

  const busy = exportBusy || inspectBusy || importBusy;

  function discardStagedImport(importId: string) {
    if (!importId) return;
    if (stagedImportIdRef.current === importId) stagedImportIdRef.current = "";
    void api.request("bot_mode/import/discard", { import_id: importId }).catch(() => {});
  }

  useEffect(() => () => {
    if (stagedImportIdRef.current) {
      void api.request("bot_mode/import/discard", { import_id: stagedImportIdRef.current }).catch(() => {});
      stagedImportIdRef.current = "";
    }
  }, [api]);

  // Refresh export preview whenever target bot or checkboxes change.
  useEffect(() => {
    const controller = new AbortController();
    setPreviewLoading(true);
    setPreviewError("");
    setPreparedExport(null);
    setExportMessage("");
    void api
      .request(
        "bot_mode/export/preview",
        {
          bot_name: botName,
          include_loras: options.includeLoras,
          include_extras: options.includeExtras,
          include_all_images: options.includeAllImages,
        },
        controller.signal,
      )
      .then(result => {
        if (!controller.signal.aborted) {
          setPreview(result.summary as ExportSummary);
        }
      })
      .catch(error => {
        if (!controller.signal.aborted) {
          setPreview(null);
          setPreviewError(error instanceof Error ? error.message : String(error));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setPreviewLoading(false);
      });
    return () => controller.abort();
  }, [api, botName, options.includeLoras, options.includeExtras, options.includeAllImages]);

  function triggerDownload(downloadId: string, filename: string) {
    const link = document.createElement("a");
    link.href = api.media(`/api/bot_mode/export/download/${enc(downloadId)}`);
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  async function runExport() {
    if (busy) return;
    setExportBusy(true);
    setExportError("");
    setExportMessage("");
    try {
      const result = (await api.request("bot_mode/export/prepare", {
        bot_name: botName,
        include_loras: options.includeLoras,
        include_extras: options.includeExtras,
        include_all_images: options.includeAllImages,
      })) as PreparedExport;
      setPreparedExport(result);
      setPreview(result.summary);
      triggerDownload(result.download_id, result.filename);
      setExportMessage(`‘${result.filename}’ (${bytes(result.size)}) 다운로드를 시작했습니다.`);
    } catch (error) {
      setExportError(error instanceof Error ? error.message : String(error));
    } finally {
      setExportBusy(false);
    }
  }

  async function handleSelectZip(file: File | null) {
    setImportError("");
    setImportMessage("");
    setImportedResult(null);
    if (stagedImportIdRef.current) {
      discardStagedImport(stagedImportIdRef.current);
    }
    setInspected(null);
    setSelectedFile(file);
    if (!file) {
      setTargetName("");
      return;
    }
    if (!file.name.toLocaleLowerCase().endsWith(".zip")) {
      setImportError("확장자가 .zip인 봇 익스포트 파일을 선택하세요.");
      return;
    }
    setInspectBusy(true);
    setUploadPercent(0);
    try {
      const { promise } = uploadInspectZip(file, percent => setUploadPercent(percent));
      const result = await promise;
      stagedImportIdRef.current = result.import_id;
      setInspected(result);
      setTargetName(result.suggested_name);
    } catch (error) {
      setImportError(error instanceof Error ? error.message : String(error));
    } finally {
      setInspectBusy(false);
      setUploadPercent(null);
    }
  }

  const nameValidationError = inspected ? validateBotNameInput(targetName, existingBotNames) : "";

  async function runImport() {
    if (busy || !inspected || nameValidationError) return;
    setImportBusy(true);
    setImportError("");
    setImportMessage("");
    try {
      const result = (await api.request("bot_mode/import/commit", {
        import_id: inspected.import_id,
        bot_name: targetName.trim(),
      })) as ImportedBotResult;
      stagedImportIdRef.current = "";
      setImportedResult(result);
      setInspected(null);
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setImportMessage(`새 봇 ‘${result.bot_name}’을(를) 가져왔습니다.`);
      onCatalogChange();
    } catch (error) {
      setImportError(error instanceof Error ? error.message : String(error));
    } finally {
      setImportBusy(false);
    }
  }

  function handleClose() {
    if (busy) return;
    if (stagedImportIdRef.current) {
      discardStagedImport(stagedImportIdRef.current);
    }
    onClose();
  }

  const downloadHref = preparedExport
    ? api.media(`/api/bot_mode/export/download/${enc(preparedExport.download_id)}`)
    : "";

  return (
    <Modal
      title={botTransferTitle(botName)}
      onClose={handleClose}
      closeDisabled={busy}
      working={busy}
      backgroundable={false}
      className="illust-bot-transfer-modal"
    >
      <div className="illust-bot-transfer-body">
        <SettingsTabs
          id={tabsId}
          label="봇 익스포트 및 임포트 모드"
          values={modeLabels}
          value={mode}
          disabled={busy ? [mode === "export" ? "import" : "export"] : []}
          onChange={next => setMode(next as TransferMode)}
        />

        {mode === "export" ? (
          <div
            id={`${tabsId}-panel-export`}
            role="tabpanel"
            aria-labelledby={`${tabsId}-tab-export`}
            className="illust-form illust-bot-transfer-panel"
          >
            <div className="illust-bot-transfer-target">
              <span>익스포트 대상 봇</span>
              <strong>{botName}</strong>
            </div>

            <fieldset className="illust-bot-transfer-options" disabled={exportBusy}>
              <legend>익스포트 옵션</legend>
              <label className="illust-bot-transfer-option" data-checked={options.includeLoras}>
                <input
                  type="checkbox"
                  checked={options.includeLoras}
                  onChange={event =>
                    setOptions(current => ({ ...current, includeLoras: event.target.checked }))
                  }
                />
                <span>
                  <strong>로라 포함</strong>
                  <small>
                    캐릭터 카드에 적용된 LoRA 파일(.safetensors)과 미리보기를 포함합니다. 해제하면 카드의 LoRA 지정을 제외합니다.
                  </small>
                </span>
              </label>

              <label className="illust-bot-transfer-option" data-checked={options.includeExtras}>
                <input
                  type="checkbox"
                  checked={options.includeExtras}
                  onChange={event =>
                    setOptions(current => ({ ...current, includeExtras: event.target.checked }))
                  }
                />
                <span>
                  <strong>엑스트라 포함</strong>
                  <small>자동 생성된 캐릭터(생성된 캐릭터)를 함께 포함합니다.</small>
                </span>
              </label>

              <label className="illust-bot-transfer-option" data-checked={options.includeAllImages}>
                <input
                  type="checkbox"
                  checked={options.includeAllImages}
                  onChange={event =>
                    setOptions(current => ({ ...current, includeAllImages: event.target.checked }))
                  }
                />
                <span>
                  <strong>대표 및 얼굴 이미지 외 전체 이미지 포함</strong>
                  <small>
                    대표 이미지와 얼굴 이미지 외에 캐릭터 폴더에 저장된 전체 이미지를 함께 포함합니다.
                  </small>
                </span>
              </label>
            </fieldset>

            <Panel
              title="익스포트 요약"
              aside={
                previewLoading ? (
                  <Badge>계산 중…</Badge>
                ) : preview ? (
                  <Badge tone="lavender">예상 {bytes(preview.estimated_total_bytes)}</Badge>
                ) : null
              }
            >
              <div className="illust-body illust-form">
                {previewError && <IllustrationFeedback error={previewError} />}
                {preview && (
                  <>
                    <dl className="illust-bot-transfer-metrics">
                      <div>
                        <dt>캐릭터</dt>
                        <dd>
                          <strong>{preview.character_count}명</strong>
                          <small>
                            기본 {preview.main_character_count}명
                            {preview.extra_character_count > 0
                              ? ` · 엑스트라 ${preview.extra_character_count}명`
                              : preview.excluded_extra_count > 0
                                ? ` · 엑스트라 ${preview.excluded_extra_count}명 제외`
                                : ""}
                          </small>
                        </dd>
                      </div>
                      <div>
                        <dt>이미지</dt>
                        <dd>
                          <strong>{preview.image_count.toLocaleString()}장</strong>
                          <small>{bytes(preview.image_bytes)}</small>
                        </dd>
                      </div>
                      <div>
                        <dt>LoRA</dt>
                        <dd>
                          <strong>
                            {options.includeLoras ? `${preview.lora_count}개` : "제외"}
                          </strong>
                          <small>
                            {options.includeLoras
                              ? bytes(preview.lora_bytes)
                              : "카드의 LoRA 지정 제외"}
                          </small>
                        </dd>
                      </div>
                      <div>
                        <dt>봇 설정</dt>
                        <dd>
                          <strong>포함</strong>
                          <small>
                            지침·그리기 설정·연결된 로어북
                            {preview.has_word_replacements ? " · 매칭 규칙" : ""}
                          </small>
                        </dd>
                      </div>
                    </dl>
                    <p className="field-help">
                      캐릭터에 연결된 로어북 텍스트는 항상 포함되며, 대용량 원본 파일(.charx/.risum)은 제외됩니다.
                    </p>
                    {options.includeLoras && preview.missing_lora_count > 0 && (
                      <Note>
                        파일을 찾을 수 없는 LoRA {preview.missing_lora_count}개는 익스포트에서 제외됩니다 (
                        {preview.missing_loras
                          .slice(0, 3)
                          .map(item => item.name || item.lora_path)
                          .join(", ")}
                        {preview.missing_lora_count > 3 ? ` 외 ${preview.missing_lora_count - 3}개` : ""}).
                      </Note>
                    )}
                  </>
                )}
              </div>
            </Panel>

            <IllustrationFeedback error={exportError} message={exportMessage} />
            {preparedExport && (
              <div className="illust-actions">
                <a
                  className="button secondary small"
                  href={downloadHref}
                  download={preparedExport.filename}
                >
                  <Download size={13} />
                  다시 다운로드 ({bytes(preparedExport.size)})
                </a>
              </div>
            )}
          </div>
        ) : (
          <div
            id={`${tabsId}-panel-import`}
            role="tabpanel"
            aria-labelledby={`${tabsId}-tab-import`}
            className="illust-form illust-bot-transfer-panel"
          >
            <label className={`illust-bot-transfer-upload ${busy ? "disabled" : ""}`}>
              <input
                ref={fileInputRef}
                type="file"
                accept=".zip,application/zip"
                disabled={busy}
                onChange={event => {
                  const file = event.target.files?.[0] ?? null;
                  void handleSelectZip(file);
                }}
              />
              <FileArchive size={20} aria-hidden="true" />
              <span className="illust-bot-transfer-upload-text">
                <strong>
                  {selectedFile ? selectedFile.name : "봇 익스포트 ZIP 파일 선택"}
                </strong>
                <small>
                  {inspectBusy
                    ? uploadPercent !== null && uploadPercent < 100
                      ? `ZIP 파일 업로드 중… ${uploadPercent}%`
                      : "ZIP 파일 구성을 확인하는 중…"
                    : selectedFile
                      ? `${bytes(selectedFile.size)} · 다른 ZIP 파일을 선택하려면 클릭하세요.`
                      : "삽화용 봇 설정에서 익스포트한 .zip 파일을 선택하세요."}
                </small>
              </span>
            </label>

            {inspected && (
              <>
                <Panel
                  title="파일 정보"
                  aside={<Badge tone="lavender">{bytes(inspected.archive_size)}</Badge>}
                >
                  <div className="illust-body illust-form">
                    <div className="illust-actions">
                      <strong>원본 봇: {inspected.source_bot_name || "(이름 없음)"}</strong>
                      {inspected.exported_at && (
                        <span className="field-help">
                          내보낸 시각: {formatExportedAt(inspected.exported_at)}
                        </span>
                      )}
                    </div>
                    <div className="illust-actions">
                      <Badge tone={inspected.options.include_loras ? "green" : "neutral"}>
                        {inspected.options.include_loras ? "로라 포함" : "로라 미포함"}
                      </Badge>
                      <Badge tone={inspected.options.include_extras ? "green" : "neutral"}>
                        {inspected.options.include_extras ? "엑스트라 포함" : "엑스트라 미포함"}
                      </Badge>
                      <Badge tone={inspected.options.include_all_images ? "green" : "neutral"}>
                        {inspected.options.include_all_images ? "전체 이미지 포함" : "대표·얼굴 이미지"}
                      </Badge>
                    </div>
                    <dl className="illust-bot-transfer-metrics">
                      <div>
                        <dt>캐릭터</dt>
                        <dd>
                          <strong>{inspected.summary.character_count}명</strong>
                          <small>
                            기본 {inspected.summary.main_character_count}명
                            {inspected.summary.extra_character_count > 0
                              ? ` · 엑스트라 ${inspected.summary.extra_character_count}명`
                              : ""}
                          </small>
                        </dd>
                      </div>
                      <div>
                        <dt>이미지</dt>
                        <dd>
                          <strong>{inspected.summary.image_count.toLocaleString()}장</strong>
                          <small>{bytes(inspected.summary.image_bytes)}</small>
                        </dd>
                      </div>
                      <div>
                        <dt>포함된 LoRA</dt>
                        <dd>
                          <strong>{inspected.summary.lora_count}개</strong>
                          <small>
                            {inspected.summary.lora_count > 0
                              ? bytes(inspected.summary.lora_bytes)
                              : "없음"}
                          </small>
                        </dd>
                      </div>
                      <div>
                        <dt>봇 설정</dt>
                        <dd>
                          <strong>포함</strong>
                          <small>
                            {inspected.summary.system_prompt_preset_name
                              ? `지침: ${inspected.summary.system_prompt_preset_name}`
                              : "시스템 지침 포함"}
                            {inspected.summary.has_word_replacements ? " · 매칭 규칙" : ""}
                          </small>
                        </dd>
                      </div>
                    </dl>
                    {!!inspected.warnings.length && (
                      <Note>{inspected.warnings.join(" / ")}</Note>
                    )}
                  </div>
                </Panel>

                <div className="illust-form">
                  <label className="field">
                    새 봇 이름
                    <input
                      type="text"
                      value={targetName}
                      disabled={importBusy}
                      placeholder="영문, 숫자, _, -, ."
                      onChange={event => setTargetName(event.target.value)}
                    />
                  </label>
                  <p className="field-help">
                    항상 새 사용자 봇으로 가져오며 기존 봇은 덮어쓰지 않습니다.
                    {!inspected.source_name_available && inspected.source_bot_name
                      ? ` 원본 이름 ‘${inspected.source_bot_name}’이(가) 이미 존재해 새 이름을 제안했습니다.`
                      : ""}
                  </p>
                  {nameValidationError && (
                    <p className="field-error" role="alert">
                      {nameValidationError}
                    </p>
                  )}
                </div>
              </>
            )}

            {importedResult && (
              <Panel title="임포트 완료" aside={<Badge tone="green">{importedResult.bot_name}</Badge>}>
                <div className="illust-body illust-form">
                  <dl className="illust-bot-transfer-metrics">
                    <div>
                      <dt>캐릭터</dt>
                      <dd>
                        <strong>{importedResult.summary.character_count}명</strong>
                        <small>
                          기본 {importedResult.summary.main_character_count}명
                          {importedResult.summary.extra_character_count > 0
                            ? ` · 엑스트라 ${importedResult.summary.extra_character_count}명`
                            : ""}
                        </small>
                      </dd>
                    </div>
                    <div>
                      <dt>이미지</dt>
                      <dd>
                        <strong>{importedResult.summary.image_count.toLocaleString()}장</strong>
                        <small>복원 완료</small>
                      </dd>
                    </div>
                    <div>
                      <dt>LoRA</dt>
                      <dd>
                        <strong>
                          {importedResult.summary.restored_lora_count +
                            importedResult.summary.reused_lora_count}
                          개
                        </strong>
                        <small>
                          복원 {importedResult.summary.restored_lora_count}개
                          {importedResult.summary.reused_lora_count > 0
                            ? ` · 기존 재사용 ${importedResult.summary.reused_lora_count}개`
                            : ""}
                        </small>
                      </dd>
                    </div>
                  </dl>
                  {!!importedResult.warnings.length && (
                    <Note>{importedResult.warnings.join(" / ")}</Note>
                  )}
                </div>
              </Panel>
            )}

            <IllustrationFeedback error={importError} message={importMessage} />
          </div>
        )}
      </div>

      <div className="illust-actions illust-dialog-actions illust-bot-transfer-footer">
        <button type="button" className="button" disabled={busy} onClick={handleClose}>
          닫기
        </button>
        {mode === "export" ? (
          <button
            type="button"
            className="button primary"
            disabled={busy || previewLoading || !preview}
            onClick={() => void runExport()}
          >
            <Download size={14} />
            {exportBusy ? "ZIP 생성 중…" : "ZIP 익스포트"}
          </button>
        ) : importedResult ? (
          <button
            type="button"
            className="button primary"
            onClick={() => {
              onOpenBot(importedResult.bot_name);
              onClose();
            }}
          >
            <ArrowRight size={14} />
            가져온 봇으로 이동
          </button>
        ) : (
          <button
            type="button"
            className="button primary"
            disabled={busy || !inspected || Boolean(nameValidationError)}
            onClick={() => void runImport()}
          >
            <Upload size={14} />
            {importBusy ? "임포트 중…" : "새 봇으로 임포트"}
          </button>
        )}
      </div>
    </Modal>
  );
}
