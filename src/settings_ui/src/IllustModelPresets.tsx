import { useEffect, useState } from "react";
import { Copy, Download, LockKeyhole, LockKeyholeOpen, Pencil, Plus, RefreshCw, Trash2, Upload } from "lucide-react";
import { Badge, Empty, Modal, Panel } from "./components";
import { IllustrationFeedback, IllustrationLoading } from "./IllustBackups";
import { type IllustrationData } from "./illustration";
import { IllustWorkflow } from "./IllustWorkflow";
import { useIllustrationModelSelection } from "./IllustrationModelSelection";
import { useModalWorkspace } from "./ModalWorkspace";
import { ModelPresetExportDialog, ModelPresetImportDialog, presetExportTitle, presetImportTitle, type TransferPreset } from "./ModelPresetTransfer";
import { useModelSettingsRequest, useModelSettingsScope } from "./ModelSettingsScope";
import { useWorkshopScreen } from "./WorkshopNavigation";

export function IllustModelPresets() {
  const scope = useModelSettingsScope();
  const request = useModelSettingsRequest();
  const {
    resource, action, data, commit, selectPreset, refreshOnConflict,
    presets, pending, setPending, setSyncPaused, generation, workflowSyncVersion,
    reportWorkflowSaved, disabled: selectionDisabled,
  } = useIllustrationModelSelection();
  const { workshop } = useWorkshopScreen();
  const { entries: modals } = useModalWorkspace();
  const [exportTarget, setExportTarget] = useState<(TransferPreset & { opened: number }) | null>(null);
  const [exporting, setExporting] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  // An import ends by switching the active preset, so edits wait until it is done.
  const [importing, setImporting] = useState(false);
  const disabled = selectionDisabled || importing;
  const [dialog, setDialog] = useState<"create" | "duplicate" | "rename" | "delete" | "unlock" | null>(null);
  const [builtinUnlockToken, setBuiltinUnlockToken] = useState("");
  const [name, setName] = useState("");
  useEffect(() => {
    setSyncPaused(dialog !== null);
    return () => setSyncPaused(false);
  }, [dialog, setSyncPaused]);
  useEffect(() => () => { if (builtinUnlockToken) void request(`${scope.prefix}/presets`, { action: "lock", builtin_unlock_token: builtinUnlockToken }).catch(() => {}); }, [builtinUnlockToken, request, scope]);
  if (!data) return <Panel title="그림 모델 프리셋"><IllustrationLoading error={resource.error} retry={resource.reload} /></Panel>;
  const active = data.presets.find((item: IllustrationData) => item.id === data.active_id);
  const builtin = active?.scope === "builtin";
  const locked = builtin && !builtinUnlockToken;
  const change = (operation: string, values: IllustrationData = {}) => action.run(async () => {
    if (operation === "select") {
      await selectPreset(values.target_id, builtinUnlockToken);
      setDialog(null);
      return;
    }
    const send = (source: IllustrationData) => request(`${scope.prefix}/presets`, {
      action: operation, preset_id: source.active_id, revision: source.revision,
      builtin_unlock_token: builtinUnlockToken, ...values,
    });
    let result: IllustrationData;
    try {
      result = await send(data);
    } catch (error) {
      if ((error as { status?: number })?.status !== 409) throw error;
      const refreshed = await refreshOnConflict();
      if (operation === "unlock") {
        result = await send(refreshed);
      } else {
        setDialog(null);
        throw new Error("다른 곳에서 프리셋이 변경되어 최신 목록을 자동으로 불러왔습니다. 변경된 내용을 확인한 뒤 다시 시도하세요.");
      }
    }
    if (operation === "unlock") setBuiltinUnlockToken(result.builtin_unlock_token);
    if (operation === "lock") setBuiltinUnlockToken("");
    commit(result); setDialog(null);
  }, operation === "select" ? "프리셋을 적용했습니다." : operation === "unlock" ? "배포 잠금을 해제했습니다." : operation === "lock" ? "배포 잠금을 설정했습니다." : "프리셋을 저장했습니다.");
  function open(operation: "create" | "duplicate" | "rename" | "delete" | "unlock") {
    let next = operation === "create" ? "" : active?.name || "";
    if (operation === "duplicate") {
      next = `${active.name} (복사)`; let index = 2;
      while (data!.presets.some((item: IllustrationData) => item.name === next)) next = `${active.name} (복사 ${index++})`;
    }
    action.clearError();
    setName(next); setDialog(operation);
  }
  function closeDialog() {
    action.clearError();
    setDialog(null);
  }
  const restoreDialog = (title: string) => modals.find(entry => entry.workshop === workshop && entry.title === title)?.restore();
  function openExport() {
    if (exportTarget && (exporting || exportTarget.id === active.id)) restoreDialog(presetExportTitle(exportTarget.name));
    else setExportTarget({ id: active.id, name: active.name, opened: (exportTarget?.opened || 0) + 1 });
  }
  function openImport() {
    if (importOpen) restoreDialog(presetImportTitle);
    else setImportOpen(true);
  }
  // The server already activated the imported preset. Showing it remounts the
  // editor below, which also reloads the LoRA inventory.
  async function refreshImported() {
    commit(await refreshOnConflict());
  }
  return <div className="illust-stack">
    <Panel title="그림 모델 프리셋" aside={<button className="button secondary" disabled={disabled} onClick={resource.reload}><RefreshCw size={14} />프리셋 새로고침</button>}><div className="illust-body illust-form">
      <div className="illust-preset-picker">
        <label className="field">현재 그림 모델 프리셋<select value={data.active_id} disabled={disabled || !active} onChange={event => void change("select", { target_id: event.target.value })}>
          {!active && <option value="">프리셋을 만들어 주세요</option>}
          {["builtin", "local"].map(group => presets.some((item: IllustrationData) => item.scope === group) && <optgroup key={group} label={group === "builtin" ? "배포 프리셋" : "사용자 프리셋"}>
            {presets.filter((item: IllustrationData) => item.scope === group).map((item: IllustrationData) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </optgroup>)}
        </select></label>
        <div className="illust-actions">
          <button className="button secondary" disabled={disabled} onClick={() => open("create")}><Plus size={14} />프리셋 추가</button>
          <button className="button secondary" disabled={disabled || !active} onClick={() => open("duplicate")}><Copy size={14} />프리셋 복제</button>
          <button className="button secondary" disabled={disabled || locked || !active} onClick={() => open("rename")}><Pencil size={14} />이름 변경</button>
          <button className="button danger" disabled={disabled || locked || !active || (scope.workshop !== "emotion" && presets.length < 2)} onClick={() => open("delete")}><Trash2 size={14} />삭제</button>
          <button className="button secondary" disabled={disabled} onClick={() => builtinUnlockToken ? void change("lock") : open("unlock")}>{builtinUnlockToken ? <LockKeyhole size={14} /> : <LockKeyholeOpen size={14} />}{builtinUnlockToken ? "배포 잠그기" : "배포 풀기"}</button>
          <button className="button secondary" disabled={selectionDisabled || !active} onClick={openExport}><Download size={14} />프리셋 익스포트</button>
          <button className="button secondary" disabled={selectionDisabled} onClick={openImport}><Upload size={14} />프리셋 임포트</button>
        </div>
      </div>
      {active && <div className="illust-actions illust-preset-status">
        <Badge>{builtin ? locked ? "배포 · 읽기 전용" : "배포 · 편집 가능" : "사용자 · 편집 가능"}</Badge>
        {pending && <span className="field-help" role="status">변경 사항을 자동 저장한 뒤 프리셋을 전환할 수 있습니다.</span>}
      </div>}
      {importing && <p className="field-help" role="status">프리셋 임포트가 끝나면 그림 모델 설정을 변경할 수 있습니다.</p>}
      {builtinUnlockToken && active && <label className="field">프리셋 구분<select aria-label="프리셋 구분" value={active.scope} disabled={disabled} onChange={event => void change("scope", { scope: event.target.value })}><option value="local">사용자 프리셋</option><option value="builtin">배포 프리셋</option></select><span className="field-help">{builtin ? "업데이트 시 배포 파일 전체가 백업 없이 교체됩니다." : "사용자 프리셋은 업데이트 후에도 유지됩니다."}</span></label>}
      {locked && <p className="field-help">배포 프리셋은 읽기 전용입니다. 복제하면 사용자 프리셋으로 편집할 수 있습니다.</p>}
      <p className="field-help">그림 모델·워크플로우·샘플링·공통 LoRA·공통 아티스트 태그를 프리셋별로 저장합니다. {scope.description}</p>
      <IllustrationFeedback error={resource.error || action.error} message={action.message} />
    </div></Panel>
    {active
      // A disabled fieldset still receives dropped files. Inert blocks them, and
      // the wrapper keeps the browser from opening the file instead.
      ? <div onDragOver={event => { if (importing) { event.preventDefault(); event.dataTransfer.dropEffect = "none"; } }}><fieldset className="illust-form" disabled={action.busy || importing || !resource.data} inert={importing}>
      <IllustWorkflow key={`${data.active_id}:${active.scope}:${generation}`} preset={data} readOnly={locked} builtinUnlockToken={builtinUnlockToken} onPresetChange={commit} onPendingChange={setPending} reloadPresets={resource.reload} workflowSyncVersion={workflowSyncVersion} onWorkflowSaved={reportWorkflowSaved} />
    </fieldset></div> : <Empty title="그림 모델 프리셋을 만들어 주세요">프리셋 추가를 누른 뒤 사용할 그림 모델과 세부 설정을 지정하세요.</Empty>}
    {exportTarget && <ModelPresetExportDialog key={exportTarget.opened} preset={exportTarget} pending={pending} onRunningChange={setExporting} onClose={() => setExportTarget(null)} />}
    {importOpen && <ModelPresetImportDialog existingNames={data.presets.map((item: IllustrationData) => item.name)} pending={pending} onImported={refreshImported} onRunningChange={setImporting} onClose={() => setImportOpen(false)} />}
    {dialog && <Modal title={dialog === "unlock" ? "배포 풀기" : dialog === "duplicate" ? "그림 모델 프리셋 복제" : dialog === "create" ? "그림 모델 프리셋 추가" : dialog === "rename" ? "프리셋 이름 변경" : "그림 모델 프리셋 삭제"} onClose={closeDialog} closeDisabled={action.busy} backgroundable={false}>
      <form className="illust-form" onSubmit={event => { event.preventDefault(); void change(dialog, dialog === "unlock" ? { confirmed: true } : dialog === "delete" ? {} : { name: name.trim() }); }}>
        {dialog === "unlock" ? <>
          <p>배포 프리셋을 직접 편집할 수 있도록 잠금을 해제합니다.</p>
          <p><strong>업데이트 시 배포 파일 전체가 백업 없이 교체되어 수정한 내용이 덮어씌워집니다.</strong></p>
          <p className="field-help">설정을 계속 보관하려면 프리셋 복제로 사용자 프리셋을 만들어 사용하세요.</p>
        </> : dialog === "delete" ? <><p>‘{active.name}’ 프리셋을 삭제합니다.{presets.length > 1 ? " 남은 첫 번째 프리셋이 적용됩니다." : scope.workshop === "emotion" ? " 감정 삽화 프리셋 목록이 비워집니다." : ""}</p>{builtin && <p className="field-help">업데이트에 포함된 배포 프리셋은 다시 추가될 수 있습니다.</p>}</> : <>
          {dialog === "duplicate" && <p className="field-help">‘{active.name}’의 모델·워크플로우·샘플링·공통 LoRA·공통 아티스트 태그를 사용자 프리셋으로 복사합니다.</p>}
          <label className="field">프리셋 이름<input required maxLength={80} value={name} disabled={action.busy} onChange={event => setName(event.target.value)} /></label>
        </>}
        <IllustrationFeedback error={action.error} />
        <div className="illust-actions"><button type="button" className="button" disabled={action.busy} onClick={closeDialog}>취소</button><button className={`button ${dialog === "delete" ? "danger" : "primary"}`} disabled={action.busy || (!["delete", "unlock"].includes(dialog) && !name.trim())}>{dialog === "unlock" ? "배포 풀기" : dialog === "delete" ? "프리셋 삭제" : dialog === "duplicate" ? "복제 만들기" : dialog === "create" ? "프리셋 만들기" : "이름 저장"}</button></div>
      </form>
    </Modal>}
  </div>;
}
