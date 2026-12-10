import { useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowDown, ArrowRight, ArrowUp, Check, ChevronLeft, ChevronRight, Download, Eye, RefreshCw, Sparkles, SquaresIntersect } from "lucide-react";
import { Empty, Modal, Panel } from "./components";
import { BgAssetExportThemes } from "./BgAssetExportThemes";
import { AssetExportProgress } from "./AssetExportProgress";
import { ExportPostprocessChoice } from "./AssetPostprocessPage";
import type { PostprocessPreviewBannerState } from "./assetPostprocess";
import { bgAssetMedia, bgAssetRequest, bgAssetResponse, useBgAssetResource, type AssetRecord } from "./bgAsset";
import {
  assetExportFormats,
  availableAtmospheresForPlaces,
  bgAssetNameMapping,
  bgAssetNamingLabels,
  bgAssetPlaceAtmospheres,
  commonAtmospheresForSelection,
  countAtmospherePlaces,
  getBgNameMappingSaveError,
  reconcileSelectedAtmospheres,
  validateBgAssetExport,
  validateBgAssetExportBatch,
  type AssetExportIssue,
  type BgAssetExportBatchPlan,
  type BgAssetExportPlan,
  type BgAssetExportTheme,
  type BgAssetNameMapping,
} from "./bgAssetNameMapping";
import "./assetExport.css";
import { bytes } from "./formatBytes";
import { formatAssetExportStatusSummary, useAssetExportJob } from "./useAssetExportJob";
import { isExportMappingDirty, useExportNameMappingAutosave } from "./useExportNameMappingAutosave";

type ExportDraft = {
  info: AssetRecord; mapping: BgAssetNameMapping; saved: string; places: string[]; atmospheres: string[];
};
type AtmospherePreviewItem = { place: string; filename: string; image_count: number };
type AtmospherePreview = {
  theme: string; atmosphere: string; loading: boolean; error: string; items: AtmospherePreviewItem[];
};
const steps = ["테마 선택", "장소 선택", "시간대 선택", "이름 설정", "내보내기 확인"];
const stepDescriptions = [
  "함께 내보낼 테마를 선택한 뒤 다음 단계로 이동하세요.",
  "테마별로 ZIP에 포함할 장소를 선택하세요.",
  "선택한 장소에서 ZIP에 포함할 시간대를 선택하세요.",
  "파일명에 사용할 이름과 순서, 이미지 출력 방식을 설정하세요.",
  "선택한 테마의 설정을 확인하고 ZIP으로 내보내세요.",
];

function ExportIssues({ issues, warning = false }: { issues: AssetExportIssue[]; warning?: boolean }) {
  if (!issues.length) return null;
  return <div className={`settings-feedback ${warning ? "" : "error"}`} role={warning ? "status" : "alert"}>
    {issues.map((issue, index) => <div key={`${issue.code}-${index}`}><strong>{issue.message}</strong>
      {!!issue.details?.length && <ul>{issue.details.map((detail, i) => <li key={i}>{detail}</li>)}</ul>}
      {issue.resolution && <p>{issue.resolution}</p>}
    </div>)}
  </div>;
}

function ExportSelection({ label, items, selected, disabled, onChange, actions, itemDetail, emptyTitle, emptyMessage }: {
  label: string;
  items: string[];
  selected: string[];
  disabled: boolean;
  onChange: (value: string[]) => void;
  actions?: ReactNode;
  itemDetail?: (item: string) => string;
  emptyTitle?: string;
  emptyMessage?: string;
}) {
  const [search, setSearch] = useState("");
  const visible = items.filter(item => item.toLocaleLowerCase().includes(search.toLocaleLowerCase()));
  return <Panel title={<span className="asset-actions">내보낼 {label}{actions}</span>} aside={<span className="badge">{selected.length} / {items.length} 선택</span>}>
    <div className="asset-export-body">
      <div className="asset-export-toolbar"><label className="field">{label} 검색<input type="search" value={search} onChange={event => setSearch(event.target.value)} /></label>
        <div className="asset-actions"><button type="button" className="button" disabled={disabled || !items.length} onClick={() => onChange([...items])}>전체 선택</button><button type="button" className="button" disabled={disabled || !selected.length} onClick={() => onChange([])}>전체 해제</button></div>
      </div>
      {!items.length ? <Empty title={emptyTitle || `내보낼 ${label} 항목이 없습니다`}>{emptyMessage || "배경 생성에서 이미지를 먼저 준비하세요."}</Empty>
        : !visible.length ? <Empty title="검색 결과가 없습니다">다른 검색어를 입력하세요.</Empty>
          : <div className="asset-export-selection">{visible.map(item => <label className="asset-export-option" key={item}>
            <input
              type="checkbox"
              checked={selected.includes(item)}
              disabled={disabled}
              onChange={event => onChange(items.filter(value => event.target.checked
                ? (value === item || selected.includes(value))
                : (value !== item && selected.includes(value))))}
            />
            {itemDetail
              ? <span className="asset-export-character-label"><strong>{item}</strong><small>{itemDetail(item)}</small></span>
              : <span>{item}</span>}
          </label>)}</div>}
    </div>
  </Panel>;
}

export function BgAssetExport({ active, initialTheme, notify, postprocess, onOpenPostprocess }: {
  active: boolean;
  initialTheme: string;
  notify: (message: string) => void;
  postprocess?: PostprocessPreviewBannerState;
  onOpenPostprocess?: () => void;
}) {
  const themes = useBgAssetResource(active ? "themes" : null);
  const [theme, setTheme] = useState("");
  const [selectedThemes, setSelectedThemes] = useState<string[]>([]);
  const initialized = useRef(false);
  const [drafts, setDrafts] = useState<Record<string, ExportDraft>>({});
  const [step, setStep] = useState(0);
  const stepContent = useRef<HTMLDivElement>(null);
  const stepHeading = useRef<HTMLHeadingElement>(null);
  const [actionBusy, setActionBusy] = useState("");
  const writing = useRef(false);
  const [error, setError] = useState("");
  const [loadError, setLoadError] = useState("");
  const [validationError, setValidationError] = useState("");
  const [loadRevision, setLoadRevision] = useState(0);
  const [validation, setValidation] = useState<{ key: string; plan: BgAssetExportPlan } | null>(null);
  const [batchValidation, setBatchValidation] = useState<{ key: string; plan: BgAssetExportBatchPlan } | null>(null);
  const [validating, setValidating] = useState(false);
  const [atmospherePreview, setAtmospherePreview] = useState<AtmospherePreview | null>(null);
  const [importSource, setImportSource] = useState("");
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState("");
  const [qualityDraft, setQualityDraft] = useState("");
  const [preferPostprocess, setPreferPostprocess] = useState(true);
  const applyPostprocessOnExport = !!postprocess?.active && preferPostprocess;

  const entry = drafts[theme];
  const autosave = useExportNameMappingAutosave({
    drafts,
    activeName: theme,
    labelSuffix: "배경 이름 설정",
    getSaveError: getBgNameMappingSaveError,
    saveMapping: async (name, mapping) => {
      await bgAssetRequest("name_mapping", { theme: name, ...mapping });
    },
    onSaved: (name, snapshot) => {
      setDrafts(previous => previous[name]
        ? ({ ...previous, [name]: { ...previous[name], saved: snapshot } })
        : previous);
    },
    onReview: name => {
      setSelectedThemes(previous => previous.includes(name) ? previous : [...previous, name]);
      setTheme(name);
      setStep(3);
    },
  });
  const validationKey = entry ? JSON.stringify([theme, entry.mapping, entry.places, entry.atmospheres]) : "";
  const plan = validation?.key === validationKey ? validation.plan : null;
  const names: string[] = themes.data?.themes || [];
  const selectedKey = JSON.stringify(selectedThemes);
  const batchThemes = selectedThemes.flatMap(name => {
    const draft = drafts[name];
    return draft ? [{ theme: name, mapping: draft.mapping, places: draft.places, atmospheres: draft.atmospheres }] : [];
  });
  const batchKey = JSON.stringify(batchThemes);
  const batchKeyRef = useRef(batchKey);
  batchKeyRef.current = batchKey;
  const exportJob = useAssetExportJob<
    { themes: BgAssetExportTheme[]; apply_postprocess: boolean },
    BgAssetExportBatchPlan
  >({
    fetchResponse: bgAssetResponse,
    jobsPath: "export/jobs",
    downloadPathPrefix: "/api/bg-asset/export/download",
    conflictMessage: "내보낼 배경 에셋이 변경되었습니다. 테마별 오류를 확인하세요.",
    onValidationConflict: conflictPlan => {
      setBatchValidation({ key: batchKeyRef.current, plan: conflictPlan });
    },
    onCompleted: completedJob => {
      notify(completedJob.apply_postprocess
        ? `${completedJob.total_items}개 테마의 배경 ZIP(후처리 적용 · ${bytes(completedJob.size)}) 다운로드를 시작했습니다.`
        : `${completedJob.total_items}개 테마의 배경 ZIP(${bytes(completedJob.size)}) 다운로드를 시작했습니다.`);
    },
    onCancelled: () => {
      notify("배경 ZIP 내보내기를 취소했습니다.");
    },
    onFailed: message => {
      setError(message);
    },
  });
  const busy = actionBusy || formatAssetExportStatusSummary(exportJob.job);
  const batchReady = !!selectedThemes.length && batchThemes.length === selectedThemes.length;
  const batchPlan = batchReady && batchValidation?.key === batchKey ? batchValidation.plan : null;

  useEffect(() => {
    if (!active || !themes.data || initialized.current) return;
    initialized.current = true;
    if (initialTheme && names.includes(initialTheme)) { setTheme(initialTheme); setSelectedThemes([initialTheme]); }
  }, [active, themes.data, initialTheme, names]);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    setLoadError("");
    void (async () => {
      for (const name of selectedThemes) {
        if (controller.signal.aborted) return;
        if (drafts[name]) continue;
        try {
          const info = await bgAssetRequest(`name_mapping/${encodeURIComponent(name)}`, undefined, controller.signal);
          if (controller.signal.aborted) return;
          const mapping = bgAssetNameMapping(info);
          const places: string[] = [...(info.places || [])];
          const atmospheres = availableAtmospheresForPlaces(info, places);
          setDrafts(previous => ({ ...previous, [name]: { info, mapping, saved: JSON.stringify(mapping), places, atmospheres } }));
        } catch (cause) {
          if (!controller.signal.aborted) setLoadError(previous => [previous, `${name}: ${(cause as Error).message}`].filter(Boolean).join("\n"));
        }
      }
    })();
    return () => controller.abort();
  }, [active, selectedKey, loadRevision]);

  useEffect(() => {
    if (!active || !entry || step !== 3 || busy) return;
    const controller = new AbortController();
    setValidating(true); setValidationError("");
    const timer = setTimeout(() => {
      void validateBgAssetExport(theme, entry.mapping, entry.places, entry.atmospheres, controller.signal)
        .then(result => { if (!controller.signal.aborted) setValidation({ key: validationKey, plan: result }); })
        .catch(cause => { if (!controller.signal.aborted) setValidationError((cause as Error).message); })
        .finally(() => { if (!controller.signal.aborted) setValidating(false); });
    }, 400);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [active, theme, validationKey, step, busy, loadRevision]);

  useEffect(() => { if (active && stepContent.current) stepContent.current.scrollTop = 0; }, [active, step, theme]);
  useEffect(() => { if (active) stepHeading.current?.focus({ preventScroll: true }); }, [active, step]);
  useEffect(() => { setAtmospherePreview(null); setImportSource(""); setImportError(""); }, [theme]);
  useEffect(() => { if (entry) setQualityDraft(String(entry.mapping.export_quality)); }, [entry?.mapping.export_quality, theme]);
  useEffect(() => { exportJob.clear(); }, [batchKey, applyPostprocessOnExport, exportJob.clear]);

  function updateDraft(target: string, patch: Partial<ExportDraft>) {
    setDrafts(previous => previous[target] ? ({ ...previous, [target]: { ...previous[target], ...patch } }) : previous);
    if (patch.mapping) autosave.clearAutosaveErrors([target]);
    setValidation(null); setBatchValidation(null); setError(""); setValidationError("");
  }
  function update(patch: Partial<ExportDraft>) {
    updateDraft(theme, patch);
  }
  function updatePlaces(places: string[]) {
    setDrafts(previous => {
      const draft = previous[theme];
      if (!draft) return previous;
      const previousAvailable = availableAtmospheresForPlaces(draft.info, draft.places);
      const nextAvailable = availableAtmospheresForPlaces(draft.info, places);
      const atmospheres = reconcileSelectedAtmospheres(previousAvailable, nextAvailable, draft.atmospheres);
      return { ...previous, [theme]: { ...draft, places, atmospheres } };
    });
    setValidation(null); setBatchValidation(null); setError(""); setValidationError("");
  }
  function changeMapping(patch: Partial<BgAssetNameMapping>) { update({ mapping: { ...entry.mapping, ...patch } }); }
  function commitQuality(raw: string) {
    if (!entry) return;
    const parsed = Number(raw.trim());
    const next = raw.trim() && Number.isFinite(parsed) ? Math.max(1, Math.min(90, Math.round(parsed))) : entry.mapping.export_quality;
    setQualityDraft(String(next));
    if (next !== entry.mapping.export_quality) changeMapping({ export_quality: next });
  }
  function selectThemes(next: string[]) {
    setSelectedThemes(next); setBatchValidation(null); setError(""); setValidationError("");
    if (!next.includes(theme)) { setTheme(next[0] || ""); setStep(0); }
  }
  function editTheme(name: string) { setTheme(name); setStep(3); setError(""); setValidationError(""); }

  async function openAtmospherePreview(atmosphere: string) {
    const previewTheme = theme;
    setAtmospherePreview({ theme: previewTheme, atmosphere, loading: true, error: "", items: [] });
    try {
      const gallery = await bgAssetRequest(`themes/${encodeURIComponent(previewTheme)}/gallery`);
      const combinations: AssetRecord[] = (gallery.gallery || []).filter((item: AssetRecord) => item.atmosphere === atmosphere);
      const items = await Promise.all(combinations.map(async combination => {
        let filename = typeof combination.representative === "string" ? combination.representative : "";
        if (!filename) {
          const listing = await bgAssetRequest(`themes/${encodeURIComponent(previewTheme)}/places/${encodeURIComponent(combination.place)}/atmospheres/${encodeURIComponent(atmosphere)}/images`);
          filename = listing.representative || listing.images?.find((image: AssetRecord) => image.filename)?.filename || "";
        }
        return filename ? { place: combination.place, filename, image_count: Number(combination.image_count) || 0 } : null;
      }));
      setAtmospherePreview(current => current && current.theme === previewTheme && current.atmosphere === atmosphere
        ? { ...current, loading: false, items: items.filter((item): item is AtmospherePreviewItem => item !== null) } : current);
    } catch (cause) {
      setAtmospherePreview(current => current && current.theme === previewTheme && current.atmosphere === atmosphere
        ? { ...current, loading: false, error: cause instanceof Error ? cause.message : String(cause) } : current);
    }
  }

  function changeStep(next: number) { setStep(next); setError(""); setValidationError(""); }

  async function importNameMapping(source: string) {
    if (!entry) return;
    const targetTheme = theme;
    setImporting(true); setImportError("");
    try {
      const info = await bgAssetRequest(`name_mapping/${encodeURIComponent(source)}`);
      updateDraft(targetTheme, { mapping: bgAssetNameMapping(info) });
      notify(`${source}의 이름 치환 규칙을 가져왔습니다.`);
      setImportSource("");
    } catch (cause) { setImportError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setImporting(false); }
  }

  async function run(label: string, action: () => Promise<void>) {
    if (writing.current || exportJob.isRunning) return;
    writing.current = true; setActionBusy(label); setError("");
    try { await action(); } catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { writing.current = false; setActionBusy(""); }
  }

  async function validate() {
    const result = await validateBgAssetExport(theme, entry.mapping, entry.places, entry.atmospheres);
    setValidation({ key: validationKey, plan: result });
    return result;
  }

  async function validateBatch() {
    if (!batchReady) throw new Error("선택한 테마의 이름 치환 규칙을 모두 불러온 뒤 다시 시도하세요.");
    const result = await validateBgAssetExportBatch(batchThemes);
    setBatchValidation({ key: batchKey, plan: result });
    return result;
  }

  async function exportZip() {
    const result = await validateBatch();
    if (!result.success) {
      const failed = result.themes.find(item => !item.success);
      if (failed) editTheme(failed.theme);
      throw new Error("선택한 테마의 내보내기 오류를 확인하세요.");
    }
    await exportJob.start({ themes: batchThemes, apply_postprocess: applyPostprocessOnExport });
  }

  async function llm(mode: "auto_fix" | "full") {
    const result = await bgAssetRequest("name_mapping/llm", {
      mode, theme, mapping: entry.mapping, places: entry.places, atmospheres: entry.atmospheres,
    });
    if (result.no_changes) { notify(result.message || "수정할 항목이 없습니다."); return; }
    if (!result.mapping) throw new Error("LLM 응답에 이름 치환 규칙이 없습니다.");
    update({ mapping: bgAssetNameMapping(result.mapping, entry.mapping) });
    notify("LLM 결과를 반영했습니다.");
  }

  function refresh() {
    exportJob.clear(); themes.reload(); setError(""); setLoadError(""); setValidation(null); setBatchValidation(null); setLoadRevision(value => value + 1);
    setDrafts(previous => Object.fromEntries(Object.entries(previous).filter(([, draft]) => isExportMappingDirty(draft))));
  }

  async function refreshThemeCatalog() {
    const info = await bgAssetRequest(`name_mapping/${encodeURIComponent(theme)}`);
    setDrafts(previous => {
      const draft = previous[theme];
      if (!draft) return previous;
      const nextPlaces: string[] = (info.places || []).filter((item: string) => draft.places.includes(item) || !(draft.info.places || []).includes(item));
      const previousAvailable = availableAtmospheresForPlaces(draft.info, draft.places);
      const nextAvailable = availableAtmospheresForPlaces(info, nextPlaces);
      const nextAtmospheres = reconcileSelectedAtmospheres(previousAvailable, nextAvailable, draft.atmospheres);
      return {
        ...previous,
        [theme]: {
          ...draft,
          info: { ...draft.info, places: info.places, atmospheres: info.atmospheres, place_atmospheres: info.place_atmospheres },
          places: nextPlaces,
          atmospheres: nextAtmospheres,
        },
      };
    });
    setValidation(null); setBatchValidation(null);
  }

  function selectCommonAtmospheres() {
    if (!batchReady || writing.current) return;
    const result = commonAtmospheresForSelection(selectedThemes.map(name => ({ info: drafts[name].info, places: drafts[name].places })));
    if (result.missingThemeCount > 0) {
      notify("공통 시간대를 선택하려면 선택한 모든 테마에서 장소를 하나 이상 선택하세요.");
      return;
    }
    setDrafts(previous => {
      const next = { ...previous };
      for (const name of selectedThemes) next[name] = { ...previous[name], atmospheres: result.atmospheres };
      return next;
    });
    setValidation(null); setBatchValidation(null); setError(""); setValidationError("");
    if (selectedThemes.length > 1) {
      notify(result.atmospheres.length
        ? `선택한 테마의 장소 ${result.placeCount}개에 공통인 시간대 ${result.atmospheres.length}개를 선택했습니다.`
        : "선택한 테마의 모든 장소에 공통인 시간대가 없습니다.");
      return;
    }
    notify(result.atmospheres.length
      ? `선택한 장소 ${result.placeCount}개의 공통 시간대 ${result.atmospheres.length}개를 선택했습니다.`
      : `선택한 장소 ${result.placeCount}개 모두에 있는 시간대가 없습니다.`);
  }

  const entryPlaceAtmospheres = entry ? bgAssetPlaceAtmospheres(entry.info) : {};
  const availableAtmospheres = entry ? availableAtmospheresForPlaces(entry.info, entry.places) : [];
  const atmospherePlaceCounts = entry ? countAtmospherePlaces(entry.info, entry.places) : {};
  const emptyPlaceCount = batchReady ? selectedThemes.filter(name => !drafts[name]?.places.length).length : 0;
  const emptyAtmosphereCount = batchReady ? selectedThemes.filter(name => !drafts[name]?.atmospheres.length).length : 0;
  const missingSelection = !entry?.places.length || !entry?.atmospheres.length;
  const nextDisabled = !!busy || (
    step === 0 ? !batchReady
      : step === 1 ? !batchReady || emptyPlaceCount > 0
        : step === 2 ? !batchReady || emptyAtmosphereCount > 0
          : !entry
  );
  const footerStatus = busy
    || (step === 3 ? autosave.status
      : step === 1 && emptyPlaceCount > 0 ? `장소 미선택 ${emptyPlaceCount}개`
        : step === 2 && emptyAtmosphereCount > 0 ? `시간대 미선택 ${emptyAtmosphereCount}개`
          : `${selectedThemes.length}개 선택됨`);

  return <>
    <div className="asset-export-page">
      <nav aria-label="배경 익스포트 단계"><ol className="asset-export-steps">{steps.map((label, index) => <li key={label}>
        <button type="button" aria-current={step === index ? "step" : undefined} disabled={!!busy || (index > 0 && !batchReady)} onClick={() => changeStep(index)}><span>{index + 1}</span>{label}</button>
      </li>)}</ol></nav>
      <div className="asset-export-content" ref={stepContent}>
        <header className="asset-export-step-heading">
          <span className="field-help">{step + 1} / {steps.length} 단계</span>
          <h2 ref={stepHeading} tabIndex={-1}>{steps[step]}</h2>
          <p className="field-help">{stepDescriptions[step]}</p>
        </header>
        {(themes.error || loadError || error || validationError) && <div className="settings-feedback error" role="alert">{themes.error || loadError || error || validationError}<button type="button" className="button" disabled={!!busy} onClick={refresh}>다시 확인</button></div>}
        {autosave.autosaveErrorMessage && <div className="settings-feedback error" role="alert">{autosave.autosaveErrorMessage}<button type="button" className="button" disabled={autosave.autosaving} onClick={() => void autosave.flushAutosave(true)}>다시 저장</button></div>}
        {step === 3 && autosave.activeSaveValidationError && <div className="settings-feedback error" role="alert">입력값을 수정하면 자동으로 저장됩니다. ({autosave.activeSaveValidationError})</div>}
        {step === 0 && <>
          <BgAssetExportThemes active={active} names={names} selectedThemes={selectedThemes} busy={!!busy} onChange={selectThemes} onRefresh={refresh} />
          {!themes.data && !themes.error && active && <p role="status">테마 목록을 불러오는 중…</p>}
          {themes.data && !names.length && <Empty title="내보낼 배경 에셋이 없습니다">배경 생성에서 이미지를 먼저 준비하세요.</Empty>}
          {!!selectedThemes.length && !batchReady && !loadError && <p role="status">테마 설정을 불러오는 중… ({batchThemes.length}/{selectedThemes.length})</p>}
        </>}
        {step > 0 && step < 4 && !!selectedThemes.length && <div className="asset-export-character-toolbar">
          <label className="field">설정할 테마<select value={theme} disabled={!!busy} onChange={event => { setTheme(event.target.value); setError(""); setValidationError(""); }}>
            {selectedThemes.map(name => {
              const draft = drafts[name];
              const note = step === 1 && draft && !draft.places.length ? " · 장소 미선택"
                : step === 2 && draft && !draft.atmospheres.length ? " · 시간대 미선택"
                  : autosave.itemSaveErrors[name] ? " · 확인 필요"
                    : isExportMappingDirty(draft) ? " · 저장 중" : "";
              return <option key={name} value={name}>{name}{note}</option>;
            })}
          </select></label>
          <span className="badge">{selectedThemes.indexOf(theme) + 1} / {selectedThemes.length}개</span>
          {entry && <span className="field-help">장소 {entry.places.length}개 · 시간대 {entry.atmospheres.length}개 선택</span>}
        </div>}
        {step === 3 && !!selectedThemes.length && <section className="asset-export-import-group" aria-label="설정 가져오기">
          <span className="asset-export-import-label">설정 가져오기</span>
          <div className="asset-export-import-buttons">{selectedThemes.map(name => <button key={name} type="button" className="button secondary" disabled={!!busy || !entry || name === theme} title={name === theme ? "현재 설정 중인 테마" : `${name}의 이름 치환 규칙 가져오기`} onClick={() => { setImportError(""); setImportSource(name); }}>{name}</button>)}</div>
        </section>}
        {step > 0 && step < 4 && theme && !entry && !loadError && <p role="status">이름 치환 규칙을 불러오는 중…</p>}
        {entry && <>
          {step === 1 && <ExportSelection
            key={`${theme}-place`}
            label="장소"
            items={entry.info.places}
            selected={entry.places}
            disabled={!!busy}
            onChange={updatePlaces}
            itemDetail={place => `시간대 ${(entryPlaceAtmospheres[place] || []).length}개`}
            actions={<button type="button" className="icon-button" disabled={!!busy} aria-label="장소 목록 새로고침" title="장소 목록 새로고침" onClick={() => void run("장소 목록을 불러오는 중…", refreshThemeCatalog)}><RefreshCw size={15} aria-hidden="true" /></button>}
          />}
          {step === 2 && <ExportSelection
            key={`${theme}-atmosphere`}
            label="시간대"
            items={availableAtmospheres}
            selected={entry.atmospheres}
            disabled={!!busy}
            onChange={atmospheres => update({ atmospheres })}
            itemDetail={atmosphere => `${atmospherePlaceCounts[atmosphere] || 0} / ${entry.places.length} 장소`}
            emptyTitle={entry.info.places.length && !entry.places.length ? "선택된 장소가 없습니다" : undefined}
            emptyMessage={entry.info.places.length && !entry.places.length ? "장소 선택 단계에서 내보낼 장소를 먼저 선택하세요." : undefined}
            actions={<>
              <button type="button" className="icon-button" disabled={!!busy} aria-label="시간대 목록 새로고침" title="시간대 목록 새로고침" onClick={() => void run("시간대 목록을 불러오는 중…", refreshThemeCatalog)}><RefreshCw size={15} aria-hidden="true" /></button>
              <button
                type="button"
                className="icon-button"
                disabled={!!busy || !batchReady || emptyPlaceCount > 0}
                aria-label="공통 시간대 선택"
                title={emptyPlaceCount > 0
                  ? "선택한 모든 테마에서 장소를 하나 이상 선택하면 공통 시간대를 선택할 수 있습니다."
                  : selectedThemes.length > 1
                    ? "선택한 테마들의 모든 선택 장소에 공통으로 있는 시간대만 선택합니다."
                    : "선택한 모든 장소에 공통으로 있는 시간대만 선택합니다."}
                onClick={selectCommonAtmospheres}
              ><SquaresIntersect size={15} aria-hidden="true" /></button>
            </>}
          />}
          {step === 3 && <>
            <div className="asset-export-summary"><Panel title="파일명 구성 미리보기"><div className="asset-export-body asset-export-pattern">
              {entry.mapping.naming_order.filter(block => entry.mapping.naming_enabled[block]).map((block, index) => <span key={block}>{index > 0 && " _ "}<strong>{bgAssetNamingLabels[block]}</strong></span>)}
              {Object.values(entry.mapping.naming_enabled).some(Boolean) ? <span>.{entry.mapping.export_format === "jpeg" ? "jpg" : entry.mapping.export_format}</span> : <span className="field-error">파일명 블록을 하나 이상 켜세요.</span>}
            </div></Panel><Panel title="이미지 출력 설정"><div className="asset-export-body asset-export-output">
              <label className="field">형식<select value={entry.mapping.export_format} disabled={!!busy} onChange={event => changeMapping({ export_format: event.target.value })}>{Object.entries(assetExportFormats).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
              <div className="field"><span>품질</span><div className="asset-export-quality">
                <input type="range" min={1} max={90} value={entry.mapping.export_quality} disabled={!!busy} aria-label="이미지 품질 슬라이더" onChange={event => { const export_quality = Number(event.target.value); setQualityDraft(String(export_quality)); changeMapping({ export_quality }); }} />
                <input type="number" min={1} max={90} step={1} value={qualityDraft} disabled={!!busy} aria-label="이미지 품질 직접 입력" onChange={event => setQualityDraft(event.target.value)} onBlur={event => commitQuality(event.target.value)} onKeyDown={event => { if (event.key === "Enter") { event.preventDefault(); commitQuality(event.currentTarget.value); } }} />
              </div></div>
            </div></Panel></div>
            <p className="field-help">테마 이름을 비우면 원래 이름을 사용합니다. 켜진 장소·시간대 블록의 치환 이름이 비어 있는 조합은 ZIP에서 제외됩니다.</p>
            {entry.mapping.naming_order.map((block, index) => {
              const label = bgAssetNamingLabels[block];
              const enabled = entry.mapping.naming_enabled[block];
              const items = block === "theme" ? [theme] : block === "place" ? entry.places : entry.atmospheres;
              return <Panel key={block} className={`asset-export-block ${enabled ? "" : "is-disabled"}`} title={<label className="asset-check"><input type="checkbox" checked={enabled} disabled={!!busy} aria-label={`${label}을 파일명에 포함`} onChange={event => changeMapping({ naming_enabled: { ...entry.mapping.naming_enabled, [block]: event.target.checked } })} />{label}</label>}
                aside={<div className="asset-actions"><span className="field-help">파일명 {index + 1}번째</span>{([-1, 1] as const).map(direction => <button key={direction} type="button" className="icon-button" disabled={!!busy || index + direction < 0 || index + direction >= 3} aria-label={`${label} ${direction < 0 ? "위로" : "아래로"} 이동`} onClick={() => {
                  const naming_order = [...entry.mapping.naming_order]; [naming_order[index], naming_order[index + direction]] = [naming_order[index + direction], naming_order[index]]; changeMapping({ naming_order });
                }}>{direction < 0 ? <ArrowUp size={15} /> : <ArrowDown size={15} />}</button>)}</div>}>
                <div className="asset-export-body">{!items.length && <p className="field-help">선택된 {label} 항목이 없습니다.</p>}
                  {items.map(item => <label key={item} className="asset-export-mapping"><span className="asset-export-source"><span className="asset-export-source-name">{item}</span>{block === "atmosphere" && <button type="button" className="icon-button asset-export-preview-shortcut" disabled={!!busy} aria-label={`${item} 시간대 바로보기`} title="시간대 바로보기" onClick={event => { event.preventDefault(); event.stopPropagation(); void openAtmospherePreview(item); }}><Eye size={14} /></button>}</span><ArrowRight size={15} aria-hidden="true" /><input aria-label={`${label} ${item} 치환 이름`} placeholder={block === "theme" ? theme : "치환 이름 입력"} value={block === "theme" ? entry.mapping.export_name : entry.mapping[`${block}_mapping`][item] || ""} disabled={!!busy || !enabled}
                    onChange={event => changeMapping(block === "theme" ? { export_name: event.target.value } : { [`${block}_mapping`]: { ...entry.mapping[`${block}_mapping`], [item]: event.target.value } })} /></label>)}
                </div>
              </Panel>;
            })}
            <div className="asset-actions asset-export-tools">
              <button type="button" className="button" disabled={!!busy || missingSelection} title="기존 정상 매핑을 유지하고 빈 이름과 충돌 이름만 수정합니다." onClick={() => void run("LLM 자동 수정 중…", () => llm("auto_fix"))}><Sparkles size={14} />LLM 자동 수정</button>
              <button type="button" className="button" disabled={!!busy || missingSelection} title="선택 범위의 이름을 새 추천으로 교체합니다." onClick={() => void run("LLM 전체 매핑 중…", () => llm("full"))}><Sparkles size={14} />LLM 전체 매핑</button>
            </div>
            <Panel title="내보내기 확인" aside={<button type="button" className="button" disabled={!!busy || validating} onClick={() => void run("확인 중…", async () => { await validate(); })}><RefreshCw size={14} />다시 확인</button>}>
              <div className="asset-export-body">
                {validating && <p role="status">파일명과 내보낼 이미지를 확인하는 중…</p>}
                {plan && <><ExportIssues issues={plan.errors} /><ExportIssues issues={plan.warnings} warning />
                  <p className="asset-export-count">{plan.success && <Check size={16} />}내보낼 파일 {plan.file_count}개</p>
                  {!!plan.files.length && <div className="asset-export-files"><table><thead><tr><th>장소</th><th>시간대</th><th>최종 파일명</th></tr></thead><tbody>{plan.files.map((file, index) => <tr key={index}><td>{file.place}</td><td>{file.atmosphere}</td><td>{file.filename}</td></tr>)}</tbody></table></div>}
                </>}
              </div>
            </Panel>
          </>}
        </>}
        {step === 4 && !!selectedThemes.length && <Panel title="선택한 테마 내보내기" aside={<span className="badge">{selectedThemes.length}개</span>}>
          <div className="asset-export-body">
            {!batchReady && !loadError && <p role="status">테마 설정을 불러오는 중… ({batchThemes.length}/{selectedThemes.length})</p>}
            <p className="field-help">모든 테마의 내보내기 설정을 확인한 뒤 ZIP을 만듭니다. 이름 설정 변경 사항은 자동으로 저장됩니다. 대표 이미지는 배경 생성에서 지정할 수 있습니다.</p>
            <ExportPostprocessChoice
              postprocess={postprocess}
              applyPostprocess={preferPostprocess}
              disabled={!!busy}
              onChange={setPreferPostprocess}
              onOpenPostprocess={onOpenPostprocess}
            />
            <AssetExportProgress
              job={exportJob.job}
              cancelling={exportJob.cancelling}
              itemLabel="테마"
              itemUnit="개"
              downloadUrl={exportJob.downloadUrl}
              onCancel={() => void exportJob.cancel()}
            />
            {batchPlan ? <><p className="asset-export-count">{batchPlan.success && <Check size={16} />}{batchPlan.theme_count}개 테마 · 내보낼 파일 {batchPlan.file_count}개</p>
              {batchPlan.themes.map(item => <div className="asset-export-batch-result" key={item.theme}>
                <div className="asset-export-toolbar"><strong>{item.theme}</strong><span>{item.file_count}개 · {item.success ? "내보내기 가능" : "확인 필요"}</span><button type="button" className="button" disabled={!!busy} onClick={() => editTheme(item.theme)}>설정 보기</button></div>
                <ExportIssues issues={item.errors} /><ExportIssues issues={item.warnings} warning />
              </div>)}
            </> : selectedThemes.map(name => <div className="asset-export-batch-result" key={name}>
              <div className="asset-export-toolbar"><strong>{name}</strong><span>{drafts[name] ? `장소 ${drafts[name].places.length}개 · 시간대 ${drafts[name].atmospheres.length}개 · ${assetExportFormats[drafts[name].mapping.export_format]}` : "설정 불러오는 중…"}</span><button type="button" className="button" disabled={!!busy || !drafts[name]} onClick={() => editTheme(name)}>설정 보기</button></div>
            </div>)}
          </div>
        </Panel>}
      </div>
      <footer className="asset-export-footer">
        <button type="button" className="button" disabled={!!busy || step === 0} onClick={() => changeStep(step - 1)}><ChevronLeft size={15} />이전</button>
        <span role="status">{footerStatus}</span>
        <div className="asset-actions">
          {step < 4 ? <button type="button" className="button primary" disabled={nextDisabled} onClick={() => changeStep(step + 1)}>다음 단계<ChevronRight size={15} /></button>
            : <><button type="button" className="button" disabled={!!busy || !batchReady} onClick={() => void run("선택한 테마 확인 중…", async () => { await validateBatch(); })}><RefreshCw size={15} />선택한 테마 확인</button>
              <button type="button" className="button primary" disabled={!!busy || !batchReady} onClick={() => void run("내보내기 준비 중…", exportZip)}><Download size={15} />선택한 {selectedThemes.length}개 ZIP 내보내기</button></>}
        </div>
      </footer>
    </div>
    {atmospherePreview && <Modal title={`시간대 미리보기 · ${atmospherePreview.atmosphere}`} className="asset-export-preview-modal" backgroundable={false} onClose={() => setAtmospherePreview(null)}>
      <p className="field-help">{atmospherePreview.theme} · 이미지가 있는 장소만 표시합니다.</p>
      {atmospherePreview.loading && <p role="status">이미지를 불러오는 중…</p>}
      {atmospherePreview.error && <p className="settings-feedback error" role="alert">{atmospherePreview.error}</p>}
      {!atmospherePreview.loading && !atmospherePreview.error && !atmospherePreview.items.length && <Empty title="미리보기 이미지가 없습니다">이 시간대로 생성된 장소 이미지가 없습니다.</Empty>}
      {!!atmospherePreview.items.length && <>
        <p className="field-help">장소 {atmospherePreview.items.length}개</p>
        <div className="asset-export-preview-grid">{atmospherePreview.items.map(item => <figure key={item.place}>
          <img src={bgAssetMedia(atmospherePreview.theme, item.place, atmospherePreview.atmosphere, item.filename)} alt={`${item.place} · ${atmospherePreview.atmosphere}`} loading="lazy" />
          <figcaption title={item.place}>{item.place}{item.image_count > 1 ? ` · ${item.image_count}장` : ""}</figcaption>
        </figure>)}</div>
      </>}
    </Modal>}
    {!!importSource && <Modal title="설정 가져오기" className="asset-export-import-modal" backgroundable={false} closeDisabled={importing} onClose={() => { setImportSource(""); setImportError(""); }}>
      <p className="asset-export-import-question">해당 테마의 이름 치환 규칙을 가져오시겠습니까?</p>
      <p className="field-help"><strong>{importSource}</strong>의 이름 치환 규칙을 현재 테마 <strong>{theme}</strong>에 적용합니다. 변경 사항은 자동으로 저장됩니다.</p>
      {importError && <p className="settings-feedback error" role="alert">{importError}</p>}
      <div className="modal-actions">
        <button type="button" className="button secondary" disabled={importing} onClick={() => { setImportSource(""); setImportError(""); }}>취소</button>
        <button type="button" className="button primary" disabled={importing} onClick={() => void importNameMapping(importSource)}>{importing ? "가져오는 중…" : "가져오기"}</button>
      </div>
    </Modal>}
  </>;
}
