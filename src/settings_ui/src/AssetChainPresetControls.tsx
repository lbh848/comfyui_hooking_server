import { Copy, FilePlus2, Save, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Modal } from "./components";
import { AssetChainLoadDialog } from "./AssetChainLoadDialog";
import { SearchableSelect } from "./SearchableSelect";
import { AssetGroupedOptions, AssetScopeControls, type AssetScope, type AssetScopeAction } from "./AssetScopeControls";
import { assetRequest, type AssetRecord, type useAssetResource } from "./asset";
import { isAssetChainSlotEnabled, serializeAssetChainSlots } from "./assetBatch";

type ChainPreset = { name: string; scope: AssetScope; slot_count: number; repeat: number; batch_character_count?: number };
export type ChainSubsetSaveRequest = { slots: AssetRecord[]; suggestedName?: string };
const presetKey = (preset: ChainPreset) => `${preset.scope}:${preset.name}`;

function uniqueLocalName(baseName: string, presets: ChainPreset[], suffix = "복사") {
  let next = `${baseName} (${suffix})`;
  let index = 2;
  while (presets.some(preset => preset.scope === "local" && preset.name === next)) {
    next = `${baseName} (${suffix} ${index++})`;
  }
  return next;
}

export function AssetChainPresetControls({
  resource,
  name,
  scope,
  chains,
  batchCharacters = [],
  batchCharacterKeepOutfit = false,
  batchCharacterKeepExpression = true,
  repeat,
  disabled,
  subsetSaveRequest = null,
  onSubsetSaveClose,
  onCreate,
  onSelect,
  onLoad,
  notify,
}: {
  resource: ReturnType<typeof useAssetResource>;
  name: string;
  scope?: AssetScope;
  chains: AssetRecord[];
  batchCharacters?: string[];
  batchCharacterKeepOutfit?: boolean;
  batchCharacterKeepExpression?: boolean;
  repeat: number;
  disabled: boolean;
  subsetSaveRequest?: ChainSubsetSaveRequest | null;
  onSubsetSaveClose?: () => void;
  onCreate: () => void;
  onSelect: (name: string, scope: AssetScope) => void;
  onLoad: (append: boolean, name: string, scope: AssetScope) => Promise<void>;
  notify: (message: string) => void;
}) {
  const presets: ChainPreset[] = resource.data?.presets || [];
  const selected = presets.find(preset => preset.name === name && (!scope || preset.scope === scope));
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dialog, setDialog] = useState<"create" | "save" | "duplicate" | null>(null);
  const [loadPreset, setLoadPreset] = useState<ChainPreset | null>(null);
  const [targetName, setTargetName] = useState("");
  const [targetScope, setTargetScope] = useState<AssetScope>("local");
  const [saveMode, setSaveMode] = useState<"all" | "active">("all");
  const locked = selected?.scope === "builtin" && !token;
  const blocked = disabled || busy;
  const isSubsetSave = !!subsetSaveRequest;
  const activeDialog = isSubsetSave ? "subset" : dialog;

  const sourceSlots = isSubsetSave ? subsetSaveRequest.slots : chains;
  const activeSlotCount = sourceSlots.filter(isAssetChainSlotEnabled).length;
  const inactiveSlotCount = sourceSlots.length - activeSlotCount;

  useEffect(() => () => {
    if (token) void assetRequest("chain_presets/manage", { action: "lock", builtin_unlock_token: token }).catch(() => {});
  }, [token]);

  useEffect(() => {
    if (!subsetSaveRequest) return;
    const base = subsetSaveRequest.suggestedName?.trim()
      || (selected ? `${selected.name}-선택` : "");
    setTargetName(base);
    setTargetScope("local");
    setSaveMode("all");
    setError("");
  }, [subsetSaveRequest, selected]);

  async function run(action: () => Promise<void>) {
    setBusy(true); setError("");
    try { await action(); return true; }
    catch (cause) { setError(cause instanceof Error ? cause.message : "체인 프리셋을 변경할 수 없습니다."); return false; }
    finally { setBusy(false); }
  }
  async function change(action: AssetScopeAction, target?: AssetScope) {
    return run(async () => {
      const result = await assetRequest("chain_presets/manage", { action, name: selected?.name,
        source_scope: selected?.scope, scope: target, confirmed: action === "unlock",
        revision: resource.data?.revision, builtin_unlock_token: token });
      resource.setData(result);
      if (action === "unlock") setToken(result.builtin_unlock_token);
      else if (action === "lock") setToken("");
      else if (selected && target) { onSelect(selected.name, target); notify("체인 프리셋 그룹을 변경했습니다."); }
    });
  }
  function openSave(copy: boolean) {
    const next = copy && selected
      ? uniqueLocalName(selected.name, presets)
      : locked && selected
        ? uniqueLocalName(selected.name, presets)
        : selected?.name || "";
    setTargetName(next);
    setTargetScope(copy || locked ? "local" : selected?.scope || "local");
    setSaveMode("all");
    setError("");
    setDialog(copy ? "duplicate" : "save");
  }
  function closeSaveDialog() {
    setError("");
    if (isSubsetSave) onSubsetSaveClose?.();
    else setDialog(null);
  }
  async function save() {
    const copy = activeDialog === "duplicate";
    const subset = activeDialog === "subset";
    const saveScope: AssetScope = copy ? "local" : (token ? targetScope : "local");
    const trimmedName = targetName.trim();
    const existing = presets.find(preset => preset.scope === saveScope && preset.name === trimmedName);
    if (!copy && existing && !window.confirm("같은 그룹에 있는 체인 프리셋을 덮어쓸까요?")) return;
    const activeOnly = !copy && !subset && saveMode === "active";
    const slotsToSave = copy ? [] : serializeAssetChainSlots(sourceSlots, { activeOnly, forceActive: subset });
    if (!copy && !slotsToSave.length) {
      setError("저장할 슬롯이 없습니다.");
      return;
    }
    await run(async () => {
      const result = await assetRequest(copy ? "chain_presets/manage" : "chain_presets/save", {
        action: copy ? "duplicate" : "save", name: trimmedName, scope: saveScope,
        ...(copy ? { source: selected?.name, source_scope: selected?.scope }
          : {
            chains: slotsToSave,
            repeat,
            overwrite: !!existing,
            ...(batchCharacters.length >= 2 ? {
              batch_characters: batchCharacters,
              batch_character_keep_outfit: batchCharacterKeepOutfit,
              batch_character_keep_expression: batchCharacterKeepExpression,
            } : {}),
          }),
        revision: resource.data?.revision, builtin_unlock_token: token,
      });
      resource.setData(result);
      if (subset) {
        onSubsetSaveClose?.();
        notify(`선택한 ${slotsToSave.length}개 슬롯을 “${result.name}” 체인 프리셋으로 저장했습니다.`);
      } else {
        onSelect(result.name, saveScope);
        setDialog(null);
        notify(
          copy
            ? "사용자 그룹에 체인 프리셋을 복제했습니다."
            : activeOnly
              ? `활성 슬롯 ${slotsToSave.length}개만 “${result.name}” 체인 프리셋으로 저장했습니다.`
              : "체인 프리셋을 저장했습니다.",
        );
      }
    });
  }
  async function confirmLoad(append: boolean) {
    if (!loadPreset || blocked) return;
    await run(async () => {
      await onLoad(append, loadPreset.name, loadPreset.scope);
      onSelect(loadPreset.name, loadPreset.scope);
      setLoadPreset(null);
    });
  }
  return <>
    <label className="field">체인 프리셋<SearchableSelect aria-label="체인 프리셋" value={selected ? presetKey(selected) : ""} disabled={blocked} onChange={event => {
      const preset = presets.find(item => presetKey(item) === event.target.value);
      setError("");
      if (preset) setLoadPreset(preset);
      else onSelect("", "local");
    }}><option value="">프리셋 선택</option><AssetGroupedOptions items={presets.map(preset => ({
      id: presetKey(preset),
      name: preset.batch_character_count && preset.batch_character_count >= 2
        ? `${preset.name} (${preset.slot_count}슬롯 · ${preset.batch_character_count}명)`
        : `${preset.name} (${preset.slot_count}슬롯)`,
      scope: preset.scope,
    }))} /></SearchableSelect></label>
    <AssetScopeControls scope={selected?.scope} unlocked={!!token} disabled={blocked || !resource.data} onAction={change} />
    <div className="asset-actions">
      <button type="button" className="button" disabled={blocked} onClick={() => {
        setError("");
        if (chains.length) setDialog("create");
        else onCreate();
      }}><FilePlus2 size={14} />새 체인</button>
      <button className="button" disabled={blocked || !chains.length || !resource.data} onClick={() => openSave(false)}><Save size={14} />저장</button>
      <button className="button" disabled={blocked || !selected} onClick={() => openSave(true)}><Copy size={14} />복제</button>
      <button className="button danger" disabled={blocked || !selected || locked} onClick={() => {
        if (selected && window.confirm(`체인 프리셋 “${selected.name}”을 삭제할까요?`)) void run(async () => {
          const result = await assetRequest("chain_presets/delete", { name: selected.name, scope: selected.scope,
            revision: resource.data?.revision, builtin_unlock_token: token });
          resource.setData(result); onSelect("", "local"); notify("체인 프리셋을 삭제했습니다.");
        });
      }}><Trash2 size={14} />삭제</button>
    </div>
    {error && !activeDialog && !loadPreset && <p className="settings-feedback error" role="alert">{error}</p>}
    {loadPreset && <AssetChainLoadDialog preset={loadPreset} currentCount={chains.length} busy={blocked} error={error}
      onClose={() => { setLoadPreset(null); setError(""); }} onLoad={append => void confirmLoad(append)} />}
    {dialog === "create" && <Modal title="새 체인 만들기" backgroundable={false} closeDisabled={blocked} onClose={() => setDialog(null)}>
      <p>현재 슬롯 {chains.length}개를 비우고 반복을 1회로 설정합니다. 저장하지 않은 슬롯 설정은 사라집니다.</p>
      <div className="asset-actions">
        <button type="button" className="button" autoFocus disabled={blocked} onClick={() => setDialog(null)}>취소</button>
        <button type="button" className="button primary" disabled={blocked} onClick={() => { onCreate(); setDialog(null); }}>만들기</button>
      </div>
    </Modal>}
    {(activeDialog === "save" || activeDialog === "duplicate" || activeDialog === "subset") && <Modal
      title={activeDialog === "duplicate" ? "체인 프리셋 복제" : activeDialog === "subset" ? "선택 슬롯 프리셋 저장" : "체인 프리셋 저장"}
      backgroundable={false}
      closeDisabled={blocked}
      onClose={closeSaveDialog}
    >
      <form className="asset-form" onSubmit={event => { event.preventDefault(); void save(); }}>
        <label className="field">프리셋 이름<input required autoFocus disabled={blocked} value={targetName} onChange={event => setTargetName(event.target.value)} /></label>
        {(activeDialog === "save" || activeDialog === "subset") && token && <label className="field">그룹<select disabled={blocked} value={targetScope} onChange={event => setTargetScope(event.target.value as AssetScope)}><option value="builtin">배포 그룹</option><option value="local">사용자 그룹</option></select></label>}
        {activeDialog === "save" && locked && <p className="field-help">배포 프리셋은 읽기 전용이므로 사용자 그룹에 저장됩니다.</p>}
        {activeDialog === "duplicate" && <p className="field-help">선택한 프리셋을 사용자 그룹에 복제합니다.</p>}
        {activeDialog === "subset" && <p className="field-help">선택한 {sourceSlots.length}개 슬롯을 모두 활성 상태로 새 체인 프리셋에 저장합니다. 현재 편집 중인 체인은 유지됩니다.</p>}
        {activeDialog === "save" && inactiveSlotCount > 0 && (
          <fieldset className="asset-chain-save-scope" disabled={blocked}>
            <legend>저장 범위</legend>
            <label className="asset-check">
              <input type="radio" name="chain-save-mode" value="all" checked={saveMode === "all"} onChange={() => setSaveMode("all")} />
              <span>전체 슬롯 저장 ({chains.length}개 · 활성 {activeSlotCount} / 비활성 {inactiveSlotCount} 상태 포함)</span>
            </label>
            <label className="asset-check">
              <input type="radio" name="chain-save-mode" value="active" checked={saveMode === "active"} disabled={activeSlotCount === 0} onChange={() => setSaveMode("active")} />
              <span>활성 슬롯만 따로 저장 ({activeSlotCount}개)</span>
            </label>
          </fieldset>
        )}
        {error && <p className="settings-feedback error" role="alert">{error}</p>}
        <div className="asset-actions"><button type="button" className="button" disabled={blocked} onClick={closeSaveDialog}>취소</button>
          <button className="button primary" disabled={blocked || !targetName.trim() || (activeDialog === "save" && saveMode === "active" && activeSlotCount === 0)}>{busy ? "저장 중…" : activeDialog === "duplicate" ? "복제" : "저장"}</button></div>
      </form>
    </Modal>}
  </>;
}
