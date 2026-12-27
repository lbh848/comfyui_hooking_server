import { useCallback, useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";
import type { AssetScope, AssetScopeAction } from "./AssetScopeControls";
import { applyAssetStyleSettings, assetRequest, copyAssetStyleSettings, hasAssetStyleSettingsChanges, useAssetResource, validateAssetStyleSettings, type AssetRecord } from "./asset";
import { compareAssetStyleSettings, compareAssetStyleSwitchEdits } from "./assetStyleComparison";
import { useWorkflowAutosave } from "./useWorkflowAutosave";

export function useAssetStylePresets(draft: AssetRecord, setDraft: Dispatch<SetStateAction<AssetRecord>>, tags: AssetRecord = {}) {
  const resource = useAssetResource("asset/style-presets");
  const catalogRef = useRef<AssetRecord | null>(resource.data);
  catalogRef.current = resource.data;
  const applyCatalog = useCallback((nextCatalog: AssetRecord) => {
    catalogRef.current = nextCatalog;
    resource.setData(nextCatalog);
  }, [resource.setData]);

  const [actionBusy, setActionBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [unlockToken, setUnlockToken] = useState("");
  const [pendingSelection, setPendingSelection] = useState<AssetRecord | null>(null);
  useEffect(() => () => { if (unlockToken) void assetRequest("asset/style-presets", { action: "lock", builtin_unlock_token: unlockToken }).catch(() => {}); }, [unlockToken]);
  const submitting = useRef(false);
  const inFlightSaveRef = useRef<Promise<boolean> | null>(null);
  const presets: AssetRecord[] = resource.data?.presets || [];
  const selected = presets.find(preset => preset.id === draft.slot.asset_style_preset_id);
  const locked = selected?.scope === "builtin" && !unlockToken;
  const settings = useMemo(() => copyAssetStyleSettings(draft.defaults, draft.slot), [draft.defaults, draft.slot]);
  const saved = selected && applyAssetStyleSettings(draft, selected);
  const changes = saved ? compareAssetStyleSettings(saved, draft, tags) : [];
  const dirty = changes.length > 0;
  const autosaveDirty = !!selected && !locked && dirty && draft.styleSettingsDirty !== false;
  const autosaveValue = useMemo(() => JSON.stringify([selected?.id || "", settings]), [selected?.id, settings]);
  const latestAutosaveDirtyRef = useRef(autosaveDirty);
  latestAutosaveDirtyRef.current = autosaveDirty;
  const switchEdits = selected ? compareAssetStyleSwitchEdits(draft, selected, tags) : [];
  const next = pendingSelection && applyAssetStyleSettings(draft, pendingSelection);
  const replacements = next ? compareAssetStyleSettings(draft, next, tags) : [];
  const selectionChanges = [
    ...switchEdits.map(change => {
      const replacement = replacements.find(row => row.section === change.section && row.key === change.key);
      return { ...change, unsaved: true, next: replacement ? replacement.after : change.after, replaced: !!replacement };
    }),
    ...replacements.filter(row => !switchEdits.some(change => change.section === row.section && change.key === row.key))
      .map(row => ({ ...row, after: row.before, next: row.after, unsaved: false, replaced: true })),
  ];

  const autosave = useWorkflowAutosave({
    label: `${selected?.name || "그림체"} · 그림체 설정`,
    page: "style",
    value: autosaveValue,
    dirty: autosaveDirty,
    delay: 600,
    paused: !resource.data || !selected || locked || actionBusy || !!pendingSelection,
    validation: autosaveDirty ? validateAssetStyleSettings(settings) : "",
    save: async () => {
      if (!selected) return;
      const targetId = selected.id;
      const draftSnapshot = { defaults: draft.defaults, slot: draft.slot };
      const payloadSettings = copyAssetStyleSettings(draft.defaults, draft.slot);
      const revision = catalogRef.current?.revision;
      let succeeded = false;
      let failure: unknown;
      const promise = (async () => {
        try {
          const result = await assetRequest("asset/style-presets", {
            action: "save",
            id: targetId,
            revision,
            builtin_unlock_token: unlockToken,
            settings: payloadSettings,
          });
          applyCatalog(result);
          setError("");
          setDraft(previous => previous.slot.asset_style_preset_id === targetId
            && !hasAssetStyleSettingsChanges(draftSnapshot, previous)
            ? { ...previous, styleSettingsDirty: false } : previous);
          succeeded = true;
          return true;
        } catch (cause) {
          failure = cause;
          return false;
        }
      })();
      inFlightSaveRef.current = promise;
      try {
        await promise;
      } finally {
        if (inFlightSaveRef.current === promise) inFlightSaveRef.current = null;
      }
      if (!succeeded) throw failure;
    },
  });

  useEffect(() => {
    if (!resource.data || !selected || autosave.busy || actionBusy) return;
    if (draft.styleSettingsDirty === false && dirty) {
      setDraft(previous => previous.slot.asset_style_preset_id === selected.id && previous.styleSettingsDirty === false
        ? { ...applyAssetStyleSettings(previous, selected), styleSettingsDirty: false } : previous);
    } else if (draft.styleSettingsDirty === undefined && !dirty) {
      setDraft(previous => previous.slot.asset_style_preset_id === selected.id && previous.styleSettingsDirty === undefined
        ? { ...previous, styleSettingsDirty: false } : previous);
    } else if (draft.styleSettingsDirty === undefined && dirty && !locked) {
      setDraft(previous => previous.slot.asset_style_preset_id === selected.id && previous.styleSettingsDirty === undefined
        ? { ...previous, styleSettingsDirty: true } : previous);
    } else if (draft.styleSettingsDirty === true && !dirty) {
      setDraft(previous => previous.slot === draft.slot && previous.defaults === draft.defaults
        ? { ...previous, styleSettingsDirty: false } : previous);
    }
  }, [resource.data, selected, autosave.busy, actionBusy, draft.styleSettingsDirty, draft.slot, draft.defaults, dirty, locked, setDraft]);

  const waitInFlightSave = useCallback(async (): Promise<boolean> => {
    const active = inFlightSaveRef.current;
    if (!active) return true;
    const ok = await active;
    await new Promise<void>(resolve => { window.setTimeout(resolve, 0); });
    return ok;
  }, []);

  const flush = useCallback(async (): Promise<boolean> => {
    for (let attempt = 0; attempt < 3; attempt += 1) {
      if (inFlightSaveRef.current) {
        const ok = await waitInFlightSave();
        if (!ok) return false;
      }
      if (!latestAutosaveDirtyRef.current) return true;
      const ok = await autosave.retry();
      if (!ok) return false;
    }
    return !latestAutosaveDirtyRef.current;
  }, [autosave.retry, waitInFlightSave]);

  function applySelection(preset: AssetRecord) {
    setDraft(previous => ({ ...applyAssetStyleSettings(previous, preset), styleSettingsDirty: false }));
    setPendingSelection(null);
    setError(""); setMessage(`“${preset.name}” 그림체를 불러왔습니다.`);
  }

  async function select(id: string): Promise<boolean> {
    if (submitting.current || pendingSelection || !id) return false;
    const currentPresets: AssetRecord[] = catalogRef.current?.presets || presets;
    const preset = currentPresets.find(item => item.id === id);
    if (!preset) return false;
    if (id !== selected?.id && latestAutosaveDirtyRef.current) {
      submitting.current = true;
      try {
        const ok = await flush();
        const freshPresets: AssetRecord[] = catalogRef.current?.presets || currentPresets;
        const latestTarget = freshPresets.find(item => item.id === id) || preset;
        if (!ok) {
          setPendingSelection(latestTarget);
          return false;
        }
        applySelection(latestTarget);
        return true;
      } finally {
        submitting.current = false;
      }
    }
    if (switchEdits.length) {
      setPendingSelection(preset);
      return false;
    }
    applySelection(preset);
    return true;
  }

  async function mutate(action: "create" | "save" | "rename" | "delete" | AssetScopeAction, name?: string, scope?: AssetScope) {
    if (submitting.current || pendingSelection || !catalogRef.current) return false;
    submitting.current = true; setError(""); setMessage("");
    try {
      if (action === "rename" || action === "scope" || action === "lock") {
        if (!await flush()) return false;
      } else if (inFlightSaveRef.current) {
        await waitInFlightSave();
      }
      setActionBusy(true);
      const currentRevision = catalogRef.current?.revision;
      const result = await assetRequest("asset/style-presets", {
        action, id: selected?.id, revision: currentRevision,
        builtin_unlock_token: unlockToken, ...(scope ? { scope } : {}),
        ...(name !== undefined ? { name } : {}),
        ...(action === "create" || action === "save" ? { settings } : {}),
        ...(action === "delete" || action === "unlock" ? { confirmed: true } : {}),
      });
      applyCatalog(result);
      if (action === "unlock") setUnlockToken(result.builtin_unlock_token);
      if (action === "lock") setUnlockToken("");
      if (result.saved_id !== undefined) {
        const markClean = action === "create" || action === "save" || action === "delete";
        setDraft(previous => ({
          ...previous,
          stylePresetId: result.saved_id,
          slot: { ...previous.slot, asset_style_preset_id: result.saved_id },
          ...(markClean ? { styleSettingsDirty: false } : {}),
        }));
      }
      setMessage(action === "delete" ? "삭제됨" : action === "unlock" || action === "lock" ? "" : action === "scope" ? "그룹 변경됨" : "저장됨");
      return true;
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "그림체 프리셋을 저장하지 못했습니다.");
      return false;
    } finally { submitting.current = false; setActionBusy(false); }
  }

  return {
    resource, presets, selected, selectedId: draft.slot.asset_style_preset_id || "", dirty,
    busy: autosave.busy || actionBusy,
    actionBusy,
    autosaveBusy: autosave.busy,
    status: autosave.status,
    inputError: autosave.inputError,
    flush,
    unlocked: !!unlockToken, locked,
    scopeAction: (action: AssetScopeAction, scope?: AssetScope) => mutate(action, undefined, scope),
    error: error || autosave.error || resource.error, message, select, mutate,
    pendingSelection, selectionChanges,
    cancelSelection: () => setPendingSelection(null),
    confirmSelection: () => { if (!submitting.current && pendingSelection) applySelection(pendingSelection); },
    reload: () => { if (!submitting.current) { setError(""); setMessage(""); resource.reload(); } },
  };
}
