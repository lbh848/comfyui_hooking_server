import { useEffect, useRef, useState } from "react";
import { useIllustrationSaveReport } from "./IllustrationSaveStatus";
import { useUnsavedChanges } from "./unsavedChanges";

export type ExportNameMappingDraft<TMapping> = {
  mapping: TMapping;
  saved: string;
};

export function isExportMappingDirty<TMapping>(draft?: ExportNameMappingDraft<TMapping>): boolean {
  return !!draft && JSON.stringify(draft.mapping) !== draft.saved;
}

export function useExportNameMappingAutosave<TMapping>({
  drafts,
  activeName,
  labelSuffix,
  getSaveError,
  saveMapping,
  onSaved,
  onReview,
  delay = 600,
}: {
  drafts: Record<string, ExportNameMappingDraft<TMapping>>;
  activeName: string;
  labelSuffix: string;
  getSaveError: (mapping: TMapping) => string;
  saveMapping: (name: string, mapping: TMapping) => Promise<void>;
  onSaved: (name: string, snapshot: string) => void;
  onReview: (name: string) => void;
  delay?: number;
}) {
  const [autosaving, setAutosaving] = useState(false);
  const [autosaveErrors, setAutosaveErrors] = useState<Record<string, string>>({});
  const autosavingRef = useRef(false);
  const mountedRef = useRef(false);
  const draftsRef = useRef(drafts);
  draftsRef.current = drafts;
  const autosaveErrorsRef = useRef(autosaveErrors);
  autosaveErrorsRef.current = autosaveErrors;
  const callbacksRef = useRef({ getSaveError, saveMapping, onSaved, onReview });
  callbacksRef.current = { getSaveError, saveMapping, onSaved, onReview };

  const activeDraft = drafts[activeName];
  const dirty = isExportMappingDirty(activeDraft);
  const allDraftEntries = Object.entries(drafts);
  const dirtyDraftEntries = allDraftEntries.filter(([, draft]) => isExportMappingDirty(draft));
  const saveValidationErrors = Object.fromEntries(
    dirtyDraftEntries.flatMap(([name, draft]) => {
      const message = getSaveError(draft.mapping);
      return message ? [[name, message]] : [];
    }),
  );
  const itemSaveErrors: Record<string, string> = {};
  for (const [name] of dirtyDraftEntries) {
    const message = autosaveErrors[name] || saveValidationErrors[name];
    if (message) itemSaveErrors[name] = message;
  }
  const autosaveQueueKey = dirtyDraftEntries
    .filter(([name]) => !saveValidationErrors[name] && !autosaveErrors[name])
    .map(([name, draft]) => `${name}:${JSON.stringify(draft.mapping)}`)
    .join("\n");
  const autosaveErrorMessage = Object.entries(autosaveErrors)
    .filter(([name]) => isExportMappingDirty(drafts[name]))
    .map(([name, message]) => `${name}: ${message}`)
    .join("\n");
  const activeSaveValidationError = dirty ? saveValidationErrors[activeName] || "" : "";
  const firstSaveValidationError = Object.values(saveValidationErrors)[0] || "";

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  useEffect(() => {
    if (!autosaveQueueKey || autosaving) return;
    const timer = window.setTimeout(() => { void flushAutosave(); }, delay);
    return () => window.clearTimeout(timer);
  }, [autosaveQueueKey, autosaving, delay]);

  useUnsavedChanges(allDraftEntries.map(([name, draft]) => ({
    label: `${name} · ${labelSuffix}`,
    dirty: isExportMappingDirty(draft),
    busy: isExportMappingDirty(draft) && autosaving,
    busyLabel: "자동 저장 중…",
    error: autosaveErrors[name] || "",
    validation: isExportMappingDirty(draft) ? saveValidationErrors[name] || "" : "",
    detail: saveValidationErrors[name]
      ? "입력값을 수정하면 자동으로 저장됩니다."
      : "변경 사항이 자동 저장되기를 기다리고 있습니다.",
    onReview: () => callbacksRef.current.onReview(name),
  })));

  const firstErrorTarget = Object.entries(autosaveErrors)
    .find(([name]) => isExportMappingDirty(drafts[name]))?.[0] || "";
  const firstValidationTarget = Object.keys(saveValidationErrors)[0] || "";
  const issueTarget = firstErrorTarget || firstValidationTarget;

  useIllustrationSaveReport({
    label: issueTarget ? `${issueTarget} · ${labelSuffix}` : labelSuffix,
    kind: "save",
    busy: autosaving,
    dirty: dirtyDraftEntries.length > 0,
    error: autosaveErrorMessage,
    invalid: firstSaveValidationError,
    onReview: issueTarget ? () => callbacksRef.current.onReview(issueTarget) : undefined,
  });

  async function flushAutosave(forceRetry = false) {
    if (autosavingRef.current) return;
    if (forceRetry) {
      autosaveErrorsRef.current = {};
      setAutosaveErrors({});
    }
    const candidates = Object.entries(draftsRef.current).filter(([name, draft]) =>
      isExportMappingDirty(draft)
      && !callbacksRef.current.getSaveError(draft.mapping)
      && (forceRetry || !autosaveErrorsRef.current[name]),
    );
    if (!candidates.length) return;
    autosavingRef.current = true;
    setAutosaving(true);
    try {
      for (const [name] of candidates) {
        const current = draftsRef.current[name];
        if (!current || !isExportMappingDirty(current)) continue;
        if (callbacksRef.current.getSaveError(current.mapping)) continue;
        const mappingToSave = current.mapping;
        const snapshot = JSON.stringify(mappingToSave);
        try {
          await callbacksRef.current.saveMapping(name, mappingToSave);
          if (!mountedRef.current) return;
          callbacksRef.current.onSaved(name, snapshot);
          setAutosaveErrors(previous => {
            if (!previous[name]) return previous;
            const next = { ...previous };
            delete next[name];
            return next;
          });
        } catch (cause) {
          if (!mountedRef.current) return;
          const message = cause instanceof Error ? cause.message : String(cause);
          setAutosaveErrors(previous => ({ ...previous, [name]: message }));
        }
      }
    } finally {
      autosavingRef.current = false;
      if (mountedRef.current) setAutosaving(false);
    }
  }

  function clearAutosaveErrors(targets: string[]) {
    setAutosaveErrors(previous => {
      if (!targets.some(target => target in previous)) return previous;
      const next = { ...previous };
      for (const target of targets) delete next[target];
      return next;
    });
  }

  const status = autosaveErrorMessage ? "자동 저장 실패"
    : (activeSaveValidationError || firstSaveValidationError) ? "입력 확인 필요"
      : autosaving ? "자동 저장 중…"
        : dirtyDraftEntries.length > 0 ? "저장 대기 중…"
          : "자동 저장됨";

  return {
    autosaving,
    autosaveErrorMessage,
    activeSaveValidationError,
    itemSaveErrors,
    status,
    flushAutosave,
    clearAutosaveErrors,
  };
}
