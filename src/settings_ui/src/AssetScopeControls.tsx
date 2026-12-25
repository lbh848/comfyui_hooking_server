import { Copy, LockKeyhole, LockKeyholeOpen } from "lucide-react";
import { useState } from "react";
import { Badge, Modal } from "./components";

export type AssetScope = "builtin" | "local";
export type AssetScopeAction = "unlock" | "lock" | "scope";

export type AssetBuiltinDuplicateConfig = {
  title: string;
  fieldLabel: string;
  initialName: string;
  helpText?: string;
  maxLength?: number;
  validate?: (name: string) => string;
  onSubmit: (name: string) => Promise<boolean>;
  error?: string;
};

export function suggestCopyName(base: string, existing: Iterable<string>, suffix: string): string {
  const trimmed = base.trim();
  if (!trimmed) return "";
  const taken = new Set(Array.from(existing, name => name.toLocaleLowerCase()));
  const first = `${trimmed}${suffix}`;
  if (!taken.has(first.toLocaleLowerCase())) return first;
  let index = 2;
  const separator = suffix === "_copy" ? "" : " ";
  while (taken.has(`${trimmed}${suffix}${separator}${index}`.toLocaleLowerCase())) index += 1;
  return `${trimmed}${suffix}${separator}${index}`;
}

function AssetBuiltinUnlockModal({ disabled, onClose, onConfirm }: {
  disabled: boolean;
  onClose: () => void;
  onConfirm: () => Promise<boolean>;
}) {
  return <Modal title="배포 풀기" closeDisabled={disabled} backgroundable={false} onClose={onClose}>
    <p>배포 항목을 편집합니다. 업데이트 시 변경 내용이 덮어씌워집니다.</p>
    <div className="asset-actions">
      <button type="button" className="button" disabled={disabled} onClick={onClose}>취소</button>
      <button type="button" className="button primary" disabled={disabled} onClick={() => void onConfirm().then(saved => { if (saved) onClose(); })}>배포 풀기</button>
    </div>
  </Modal>;
}

export function AssetScopeControls({ scope, unlocked, disabled, onAction }: {
  scope?: AssetScope; unlocked: boolean; disabled: boolean;
  onAction: (action: AssetScopeAction, scope?: AssetScope) => Promise<boolean>;
}) {
  const [confirming, setConfirming] = useState(false);
  return <div className="asset-scope-controls">
    {scope && <Badge>{scope === "builtin" ? unlocked ? "배포 · 편집 가능" : "배포 · 읽기 전용" : "사용자"}</Badge>}
    {unlocked && scope && <label className="field">그룹<select aria-label="프리셋 그룹" value={scope} disabled={disabled} onChange={event => void onAction("scope", event.target.value as AssetScope)}>
      <option value="builtin">배포 그룹</option><option value="local">사용자 그룹</option>
    </select></label>}
    <button type="button" className="button" disabled={disabled} onClick={() => unlocked ? void onAction("lock") : setConfirming(true)}>
      {unlocked ? <LockKeyhole size={14} /> : <LockKeyholeOpen size={14} />}{unlocked ? "배포 잠그기" : "배포 풀기"}
    </button>
    {confirming && <AssetBuiltinUnlockModal disabled={disabled} onClose={() => setConfirming(false)} onConfirm={() => onAction("unlock")} />}
  </div>;
}

export function AssetBuiltinStatusBanner({
  kindLabel,
  targetName,
  fieldLabel,
  scope,
  unlocked,
  showUnlockedNotice = false,
  disabled = false,
  error = "",
  onScopeAction,
  duplicate,
  settingsAction,
  className = "",
}: {
  kindLabel: string;
  targetName: string;
  fieldLabel?: string;
  scope?: AssetScope;
  unlocked: boolean;
  showUnlockedNotice?: boolean;
  disabled?: boolean;
  error?: string;
  onScopeAction: (action: AssetScopeAction) => Promise<boolean>;
  duplicate?: AssetBuiltinDuplicateConfig;
  settingsAction?: { label: string; onClick: () => void };
  className?: string;
}) {
  const [confirmingUnlock, setConfirmingUnlock] = useState(false);
  const [duplicateOpen, setDuplicateOpen] = useState(false);
  const [duplicateName, setDuplicateName] = useState("");
  const [duplicateError, setDuplicateError] = useState("");
  const [duplicateSubmitting, setDuplicateSubmitting] = useState(false);
  const [duplicateSubmitted, setDuplicateSubmitted] = useState(false);

  if (scope !== "builtin" || !targetName || (unlocked && !showUnlockedNotice)) return null;

  const trimmedDuplicateName = duplicateName.trim();
  const validationError = duplicateOpen && duplicate && duplicateName ? (duplicate.validate?.(duplicateName) || "") : "";
  const modalBusy = disabled || duplicateSubmitting;
  const shownModalError = validationError || duplicateError || (duplicateSubmitted ? duplicate?.error || "" : "");

  function openDuplicate() {
    if (!duplicate) return;
    setDuplicateName(duplicate.initialName);
    setDuplicateError("");
    setDuplicateSubmitted(false);
    setDuplicateOpen(true);
  }

  async function submitDuplicate() {
    if (!duplicate || modalBusy || !trimmedDuplicateName) return;
    const invalid = duplicate.validate?.(duplicateName) || "";
    if (invalid) { setDuplicateError(invalid); return; }
    setDuplicateSubmitting(true);
    setDuplicateSubmitted(true);
    setDuplicateError("");
    try {
      const ok = await duplicate.onSubmit(trimmedDuplicateName);
      if (ok) {
        setDuplicateOpen(false);
        setDuplicateError("");
        setDuplicateSubmitted(false);
      }
    } catch (cause) {
      setDuplicateError(cause instanceof Error ? cause.message : "복제하지 못했습니다.");
    } finally {
      setDuplicateSubmitting(false);
    }
  }

  const bannerClass = `asset-builtin-banner ${unlocked ? "is-unlocked" : "is-locked"}${className ? ` ${className}` : ""}`;
  return <>
    <div className={bannerClass} role="status">
      <div className="asset-builtin-banner-copy">
        {unlocked
          ? <LockKeyholeOpen size={14} className="asset-builtin-banner-icon" aria-hidden="true" />
          : <LockKeyhole size={14} className="asset-builtin-banner-icon" aria-hidden="true" />}
        <p>
          {unlocked ? <>
            <strong>배포 {kindLabel} ‘{targetName}’ 편집 가능</strong>
            {" · "}업데이트 시 변경 내용이 덮어씌워집니다.
          </> : <>
            <strong>배포 {kindLabel} ‘{targetName}’은(는) 읽기 전용입니다.</strong>
            {" "}
            {fieldLabel
              ? `${fieldLabel} 태그는 ‘${targetName}’ ${kindLabel}에 저장됩니다. 사용자로 복제하거나 배포 풀기 후 편집할 수 있습니다.`
              : "사용자로 복제하거나 배포 풀기 후 편집할 수 있습니다."}
          </>}
        </p>
      </div>
      <div className="asset-builtin-banner-actions">
        {duplicate && <button type="button" className={`button ${unlocked ? "secondary" : "primary"} small`} disabled={disabled} onClick={openDuplicate}>
          <Copy size={13} aria-hidden="true" />사용자로 복제
        </button>}
        {unlocked
          ? <button type="button" className="button secondary small" disabled={disabled} onClick={() => void onScopeAction("lock")}>
              <LockKeyhole size={13} aria-hidden="true" />배포 잠그기
            </button>
          : <button type="button" className="button small" disabled={disabled} onClick={() => setConfirmingUnlock(true)}>
              <LockKeyholeOpen size={13} aria-hidden="true" />배포 풀기
            </button>}
        {settingsAction && <button type="button" className="button secondary small" onClick={settingsAction.onClick}>{settingsAction.label}</button>}
      </div>
      {error && !duplicateOpen && <p className="settings-feedback error asset-builtin-banner-error" role="alert">{error}</p>}
    </div>
    {confirmingUnlock && <AssetBuiltinUnlockModal disabled={disabled} onClose={() => setConfirmingUnlock(false)} onConfirm={() => onScopeAction("unlock")} />}
    {duplicateOpen && duplicate && <Modal title={duplicate.title} closeDisabled={modalBusy} backgroundable={false} onClose={() => { if (!modalBusy) setDuplicateOpen(false); }}>
      <form className="asset-form" onSubmit={event => { event.preventDefault(); void submitDuplicate(); }}>
        <label className="field">{duplicate.fieldLabel}
          <input autoFocus required maxLength={duplicate.maxLength} value={duplicateName} disabled={modalBusy} aria-invalid={!!validationError}
            onChange={event => { setDuplicateError(""); setDuplicateName(event.target.value); }} />
        </label>
        {duplicate.helpText && <p className="field-help">{duplicate.helpText}</p>}
        {shownModalError && <p className="settings-feedback error" role="alert">{shownModalError}</p>}
        <div className="asset-actions">
          <button type="button" className="button" disabled={modalBusy} onClick={() => setDuplicateOpen(false)}>취소</button>
          <button type="submit" className="button primary" disabled={modalBusy || !trimmedDuplicateName || !!validationError}>{duplicateSubmitting ? "복제 중…" : "복제"}</button>
        </div>
      </form>
    </Modal>}
  </>;
}

export function AssetGroupedOptions({ items }: { items: { id: string; name: string; scope?: string; group?: string }[] }) {
  const builtinItems = items.filter(item => (item.scope || "local") === "builtin").sort((a, b) => a.name.localeCompare(b.name, "ko"));
  const defaultLocalItems = items.filter(item => (item.scope || "local") !== "builtin" && !item.group).sort((a, b) => a.name.localeCompare(b.name, "ko"));
  const customMap = new Map<string, typeof items>();
  for (const item of items) {
    if ((item.scope || "local") !== "builtin" && item.group) {
      const list = customMap.get(item.group) || [];
      list.push(item);
      customMap.set(item.group, list);
    }
  }
  const customGroups = [...customMap.entries()]
    .sort(([a], [b]) => a.localeCompare(b, "ko", { numeric: true }))
    .map(([label, entries]) => ({ label, entries: entries.sort((a, b) => a.name.localeCompare(b.name, "ko")) }));
  return <>
    <optgroup label="배포 그룹">
      {builtinItems.length ? builtinItems.map(item => <option key={item.id} value={item.id}>{item.name}</option>) : <option disabled value="">없음</option>}
    </optgroup>
    <optgroup label="사용자 그룹">
      {defaultLocalItems.length ? defaultLocalItems.map(item => <option key={item.id} value={item.id}>{item.name}</option>) : <option disabled value="">없음</option>}
    </optgroup>
    {customGroups.map(({ label, entries }) => <optgroup key={`custom:${label}`} label={label}>
      {entries.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
    </optgroup>)}
  </>;
}
