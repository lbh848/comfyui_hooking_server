import { useMemo, useRef, useState } from "react";
import { ArrowRight, CheckSquare, ChevronLeft, ChevronRight, Group, Search, Square, Users, X } from "lucide-react";
import { Badge, Empty, Modal, Note, SettingsTabs } from "./components";
import { AssetBatchPresets } from "./AssetBatchPresets";
import { AssetBatchSettings } from "./AssetBatchSettings";
import { AssetGroupedOptions } from "./AssetScopeControls";
import { SearchableSelect } from "./SearchableSelect";
import {
  getAssetPresetValues,
  loadAssetCharacterSettings,
  type AssetRecord,
  type AssetSettingsSection,
} from "./asset";
import {
  applyAssetChainRangeSelection,
  assetBatchPatchFromCurrentSlot,
  assetBatchSettingsValues,
  assetBatchSlot,
  buildAssetBatchSlotPatch,
  excludeAssetBatchSection,
  normalizeAssetBatchLoadedSection,
  updateAssetBatchPatch,
} from "./assetBatch";
import type { Resources } from "./useResources";

export type AssetBatchBulkTab = "single" | "multi";
type MultiOutfitMode = "character" | "keep_slot" | "common_preset";

export type AssetBatchBulkApplyPayload = {
  slotPatch: AssetRecord;
  activeOnly: boolean;
  batchCharacters?: string[];
  batchCharacterKeepOutfit?: boolean;
  batchCharacterKeepExpression?: boolean;
  summary: string;
};

export function AssetBatchBulkModal({
  initialTab,
  tags,
  stylePresets,
  inventory,
  currentSlot,
  chainsCount,
  activeChainsCount,
  inactiveChainsCount,
  repeat,
  initialBatchCharacters,
  initialKeepOutfit,
  initialKeepExpression,
  modelSelection,
  busy,
  styleBusy,
  characterBusy,
  error,
  onLoadPreset,
  reloadTags,
  onApply,
  onClose,
}: {
  initialTab: AssetBatchBulkTab;
  tags: AssetRecord;
  stylePresets: AssetRecord[];
  inventory: Resources;
  currentSlot: AssetRecord;
  chainsCount: number;
  activeChainsCount: number;
  inactiveChainsCount: number;
  repeat: number;
  initialBatchCharacters: string[];
  initialKeepOutfit: boolean;
  initialKeepExpression: boolean;
  modelSelection: AssetRecord | null;
  busy: boolean;
  styleBusy: boolean;
  characterBusy: boolean;
  error: string;
  onLoadPreset: (section: AssetSettingsSection, id: string, apply: (patch: AssetRecord) => void) => void;
  reloadTags: () => void;
  onApply: (payload: AssetBatchBulkApplyPayload) => void;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<AssetBatchBulkTab>(initialTab);
  const [bulk, setBulk] = useState<AssetRecord>({});
  const [bulkKeepExpression, setBulkKeepExpression] = useState(true);
  const [bulkActiveOnly, setBulkActiveOnly] = useState(false);

  const [selectedCharacters, setSelectedCharacters] = useState<string[]>(() => initialBatchCharacters);
  const [groupFilter, setGroupFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [anchor, setAnchor] = useState<string | null>(null);
  const shiftPressedRef = useRef(false);
  const [outfitMode, setOutfitMode] = useState<MultiOutfitMode>(() => (initialKeepOutfit ? "keep_slot" : "character"));
  const [multiKeepExpression, setMultiKeepExpression] = useState<boolean>(() => initialKeepExpression);
  const [commonOutfit, setCommonOutfit] = useState("");
  const [styleBulk, setStyleBulk] = useState<AssetRecord>({});

  const bulkValues = assetBatchSlot(assetBatchSettingsValues(bulk), modelSelection);
  const styleBulkValues = assetBatchSlot(assetBatchSettingsValues(styleBulk), modelSelection);
  const singleSlotPatch = buildAssetBatchSlotPatch(bulk, { keepExpression: bulkKeepExpression });
  const hasSingleChanges = Object.keys(singleSlotPatch).length > 0;
  const multiStylePatch = buildAssetBatchSlotPatch(styleBulk, { section: "style" });
  const hasStyleChanges = Object.keys(multiStylePatch).length > 0;
  const outfitsMap = getAssetPresetValues(tags, "outfits");
  const outfitNames = useMemo(
    () => Object.keys(outfitsMap).sort((a, b) => a.localeCompare(b, "ko", { numeric: true })),
    [outfitsMap],
  );

  const allCharacters = useMemo(
    () => Object.keys(tags.characters || {}).sort((a, b) => a.localeCompare(b, "ko", { numeric: true })),
    [tags.characters],
  );
  const groupFor = (name: string): string => (typeof tags.characters?.[name]?.group === "string" ? tags.characters[name].group.trim() : "");
  const outfitFor = (name: string): string => {
    const entry = tags.characters?.[name];
    return entry?.settings?.values?.outfit || entry?.outfit || "";
  };
  const groups = useMemo(
    () => [...new Set(allCharacters.map(groupFor).filter(Boolean))].sort((a, b) => a.localeCompare(b, "ko")),
    [allCharacters, tags.characters],
  );
  const ungroupedCount = useMemo(
    () => allCharacters.filter(name => !groupFor(name)).length,
    [allCharacters, tags.characters],
  );
  const selectedSet = useMemo(() => new Set(selectedCharacters), [selectedCharacters]);
  const selectedCountByGroup = useMemo(() => {
    const counts = new Map<string, number>();
    for (const name of selectedCharacters) {
      const group = groupFor(name);
      const key = group ? `group:${group}` : "ungrouped";
      counts.set(key, (counts.get(key) || 0) + 1);
    }
    return counts;
  }, [selectedCharacters, tags.characters]);

  const visibleCharacters = useMemo(() => {
    const normalized = search.trim().toLocaleLowerCase();
    return allCharacters.filter(name => {
      if (groupFilter === "ungrouped" && groupFor(name)) return false;
      if (groupFilter.startsWith("group:") && groupFor(name) !== groupFilter.slice(6)) return false;
      if (!normalized) return true;
      return name.toLocaleLowerCase().includes(normalized) || groupFor(name).toLocaleLowerCase().includes(normalized);
    });
  }, [allCharacters, groupFilter, search, tags.characters]);

  const visibleSelectedCount = visibleCharacters.filter(name => selectedSet.has(name)).length;
  const targetSlotCount = bulkActiveOnly ? activeChainsCount : chainsCount;
  const effectiveActiveCount = activeChainsCount;
  const missingCommonOutfit = outfitMode === "common_preset" && !commonOutfit;
  const multiReady = selectedCharacters.length > 0 && targetSlotCount > 0 && !missingCommonOutfit;
  const totalGeneratedImages = effectiveActiveCount * Math.max(1, selectedCharacters.length) * Math.max(1, repeat);

  function toggleCharacter(name: string, nextChecked: boolean, shiftKey: boolean) {
    const result = applyAssetChainRangeSelection(selectedSet, visibleCharacters, name, anchor, nextChecked, shiftKey);
    setAnchor(result.anchor);
    setSelectedCharacters(previous => {
      const kept = previous.filter(item => result.selected.has(item));
      const keptSet = new Set(kept);
      for (const item of visibleCharacters) {
        if (result.selected.has(item) && !keptSet.has(item)) kept.push(item);
      }
      return kept;
    });
  }

  function selectVisibleAll() {
    setSelectedCharacters(previous => {
      const seen = new Set(previous);
      const next = [...previous];
      for (const name of visibleCharacters) {
        if (!seen.has(name)) {
          seen.add(name);
          next.push(name);
        }
      }
      return next;
    });
  }

  function deselectVisible() {
    const visibleSet = new Set(visibleCharacters);
    setSelectedCharacters(previous => previous.filter(name => !visibleSet.has(name)));
  }

  function moveSelected(index: number, direction: -1 | 1) {
    const target = index + direction;
    if (target < 0 || target >= selectedCharacters.length) return;
    setSelectedCharacters(previous => {
      const next = [...previous];
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  }

  function handleApplySingle() {
    if (!hasSingleChanges) return;
    const explicitCharacter = typeof singleSlotPatch.character === "string" && !!singleSlotPatch.character.trim();
    onApply({
      slotPatch: singleSlotPatch,
      activeOnly: bulkActiveOnly,
      batchCharacters: explicitCharacter ? [] : undefined,
      summary: bulkActiveOnly
        ? `활성 슬롯 ${activeChainsCount}개에 일괄 설정을 적용했습니다.`
        : `${chainsCount}개 슬롯에 일괄 설정을 적용했습니다.`,
    });
  }

  function handleApplyMulti() {
    if (!multiReady) return;
    const slotPatch: AssetRecord = { ...multiStylePatch };
    if (outfitMode === "common_preset" && commonOutfit) {
      slotPatch.outfit = commonOutfit;
      slotPatch.raw_outfit_tags = structuredClone(outfitsMap[commonOutfit] || []);
    }

    if (selectedCharacters.length === 1) {
      const singleName = selectedCharacters[0];
      const charValues = normalizeAssetBatchLoadedSection("character", {
        ...loadAssetCharacterSettings(singleName, tags).values,
        character: singleName,
      });
      if (multiKeepExpression) {
        delete charValues.expression;
        delete charValues.raw_expression_tags;
      }
      if (outfitMode !== "character") {
        delete charValues.outfit;
        delete charValues.raw_outfit_tags;
      }
      const mergedPatch = { ...charValues, character: singleName, ...slotPatch };
      onApply({
        slotPatch: mergedPatch,
        activeOnly: bulkActiveOnly,
        batchCharacters: [],
        batchCharacterKeepOutfit: false,
        batchCharacterKeepExpression: true,
        summary: `${singleName} 설정을 ${targetSlotCount}개 슬롯에 적용했습니다.`,
      });
      return;
    }

    const keepOutfit = outfitMode !== "character";
    onApply({
      slotPatch,
      activeOnly: bulkActiveOnly,
      batchCharacters: selectedCharacters,
      batchCharacterKeepOutfit: keepOutfit,
      batchCharacterKeepExpression: multiKeepExpression,
      summary: `캐릭터 ${selectedCharacters.length}명 순차 실행을 설정했습니다. (활성 ${effectiveActiveCount}슬롯 × ${selectedCharacters.length}명${repeat > 1 ? ` × ${repeat}회` : ""} = ${totalGeneratedImages}장)`,
    });
  }

  const formProps = { tags, reloadTags, inventory, disabled: busy };

  return <Modal title="일괄 설정" className="asset-modal asset-bulk-modal" closeDisabled={busy} onClose={() => { if (!busy) onClose(); }}>
    <div className="asset-bulk-mode-bar">
      <SettingsTabs
        id="asset-batch-bulk-mode"
        label="일괄 설정 캐릭터 모드"
        values={{ single: "단일 캐릭터", multi: `여러 캐릭터 · 그룹${selectedCharacters.length >= 2 ? ` (${selectedCharacters.length})` : ""}` }}
        value={tab}
        onChange={value => setTab(value as AssetBatchBulkTab)}
      />
    </div>

    {tab === "single" ? <>
      <p>캐릭터와 그림체를 불러오면 저장된 적용값으로 이 창을 채웁니다. 아래 적용 버튼을 누르면 이 창에서 수정한 최종 설정값을 대상 슬롯에 적용합니다. ‘적용 안 함’을 선택한 항목은 슬롯별 기존 값을 유지합니다.</p>
      {initialBatchCharacters.length >= 2 && (
        <Note>현재 캐릭터 {initialBatchCharacters.length}명 순차 실행 중입니다. 여기서 단일 캐릭터를 지정하면 순차 실행이 해제되며, ‘적용 안 함’으로 두고 그림체 등만 수정하면 순차 실행이 유지됩니다.</Note>
      )}
      <AssetBatchPresets
        slot={bulk}
        tags={tags}
        stylePresets={stylePresets}
        disabled={busy || styleBusy || characterBusy}
        onExclude={section => setBulk(previous => excludeAssetBatchSection(previous, section))}
        onLoad={(section, id) => onLoadPreset(section, id, patch => setBulk(previous => updateAssetBatchPatch(previous, normalizeAssetBatchLoadedSection(section, patch))))}
      />
      <label className="asset-check">
        <input type="checkbox" checked={bulkKeepExpression} disabled={busy} onChange={event => setBulkKeepExpression(event.target.checked)} />
        슬롯별 표정·구도 유지
      </label>
      <p className="field-help">체크를 해제하면 불러오거나 편집한 표정·구도도 대상 슬롯에 적용합니다.</p>
      {inactiveChainsCount > 0 && (
        <label className="asset-check">
          <input type="checkbox" checked={bulkActiveOnly} disabled={busy || !activeChainsCount} onChange={event => setBulkActiveOnly(event.target.checked)} />
          활성 슬롯에만 적용 ({activeChainsCount}개 · 비활성 {inactiveChainsCount}개 유지)
        </label>
      )}
      <button type="button" className="button" disabled={busy} onClick={() => setBulk(assetBatchPatchFromCurrentSlot(currentSlot))}>
        현재 적용값 불러오기
      </button>
      <AssetBatchSettings {...formProps} slot={bulkValues} batchPatch={bulk} onChange={patch => setBulk(previous => updateAssetBatchPatch(previous, patch))} />
      {error && <p className="settings-feedback error" role="alert">{error}</p>}
      <div className="asset-actions asset-bulk-footer">
        <button type="button" className="button" disabled={busy} onClick={onClose}>취소</button>
        <button type="button" className="button primary" disabled={busy || !targetSlotCount || !hasSingleChanges} onClick={handleApplySingle}>
          {bulkActiveOnly ? `활성 슬롯 ${activeChainsCount}개에 적용` : "전체 슬롯에 적용"}
        </button>
      </div>
    </> : <div className="asset-bulk-multi">
      <p className="field-help">현재 표정 체인 슬롯은 그대로 유지한 채, 선택한 캐릭터들을 순서대로 교체하며 일괄 생성합니다. 각 캐릭터의 저장된 설정(외모·LoRA·참조 이미지 등)이 자동으로 적용됩니다.</p>

      <section className="asset-bulk-multi-section" aria-label="순차 실행 캐릭터 선택">
        <header className="asset-bulk-multi-header">
          <div className="asset-bulk-multi-title">
            <Users size={15} aria-hidden="true" />
            <h3>순차 실행할 캐릭터 선택</h3>
            <Badge tone={selectedCharacters.length >= 2 ? "rose" : "neutral"}>{selectedCharacters.length}명 선택</Badge>
          </div>
          <div className="asset-actions">
            <button type="button" className="button secondary small" disabled={busy || !visibleCharacters.length || visibleSelectedCount === visibleCharacters.length} onClick={selectVisibleAll}>
              <CheckSquare size={13} />현재 목록 전체 선택
            </button>
            <button type="button" className="button secondary small" disabled={busy || !visibleSelectedCount} onClick={deselectVisible}>
              <Square size={13} />현재 목록 해제
            </button>
            {selectedCharacters.length > 0 && (
              <button type="button" className="button secondary small" disabled={busy} onClick={() => setSelectedCharacters([])}>전체 해제</button>
            )}
          </div>
        </header>

        <div className="asset-chain-tool-filters">
          <label className="search-field asset-chain-tool-search">
            <Search size={15} aria-hidden="true" />
            <input
              type="search"
              aria-label="캐릭터 검색"
              placeholder="캐릭터 이름 또는 그룹 검색"
              value={search}
              disabled={busy}
              onChange={event => setSearch(event.target.value)}
            />
          </label>
        </div>

        {(groups.length > 0 || ungroupedCount > 0) && (
          <div className="asset-chain-tool-groups" role="group" aria-label="캐릭터 그룹 필터">
            <button
              type="button"
              className="button secondary small"
              aria-pressed={groupFilter === "all"}
              disabled={busy}
              onClick={() => setGroupFilter("all")}
            >전체 ({allCharacters.length})</button>
            {groups.map(group => {
              const key = `group:${group}`;
              const count = allCharacters.filter(name => groupFor(name) === group).length;
              const picked = selectedCountByGroup.get(key) || 0;
              const pressed = groupFilter === key;
              return <button
                key={group}
                type="button"
                className={`button secondary small${picked > 0 ? " has-selection" : ""}`}
                aria-pressed={pressed}
                disabled={busy}
                onClick={() => setGroupFilter(pressed ? "all" : key)}
              ><Group size={12} aria-hidden="true" />{group} ({picked > 0 ? `${picked}/${count}` : count})</button>;
            })}
            {ungroupedCount > 0 && (
              <button
                type="button"
                className={`button secondary small${(selectedCountByGroup.get("ungrouped") || 0) > 0 ? " has-selection" : ""}`}
                aria-pressed={groupFilter === "ungrouped"}
                disabled={busy}
                onClick={() => setGroupFilter(groupFilter === "ungrouped" ? "all" : "ungrouped")}
              >미지정 ({(selectedCountByGroup.get("ungrouped") || 0) > 0 ? `${selectedCountByGroup.get("ungrouped")}/${ungroupedCount}` : ungroupedCount})</button>
            )}
          </div>
        )}

        <p className="field-help asset-bulk-range-hint">Shift+클릭으로 범위를 한 번에 선택하거나 해제할 수 있습니다. 그룹을 누른 뒤 ‘현재 목록 전체 선택’을 누르면 해당 그룹 전체를 바로 담을 수 있습니다.</p>

        <div className="asset-bulk-char-list" aria-label="캐릭터 목록">
          {!visibleCharacters.length ? (
            <Empty title={allCharacters.length ? "검색 결과가 없습니다" : "저장된 캐릭터가 없습니다"}>
              {allCharacters.length ? "다른 그룹을 선택하거나 검색어를 바꿔 보세요." : "캐릭터 설정에서 캐릭터를 먼저 추가해 주세요."}
            </Empty>
          ) : (
            <div className="asset-bulk-char-grid">
              {visibleCharacters.map(name => {
                const checked = selectedSet.has(name);
                const group = groupFor(name);
                const savedOutfit = outfitFor(name);
                const order = checked ? selectedCharacters.indexOf(name) + 1 : 0;
                return <label
                  key={name}
                  className={`asset-bulk-char-option${checked ? " is-selected" : ""}`}
                  onMouseDown={event => {
                    shiftPressedRef.current = event.shiftKey;
                    if (event.shiftKey) event.preventDefault();
                  }}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={busy}
                    onKeyDown={event => { shiftPressedRef.current = event.shiftKey; }}
                    onChange={event => {
                      const shift = shiftPressedRef.current;
                      shiftPressedRef.current = false;
                      toggleCharacter(name, event.target.checked, shift);
                    }}
                  />
                  <span className="asset-bulk-char-text">
                    <span className="asset-bulk-char-name">
                      {order > 0 && <span className="asset-bulk-char-order">{order}</span>}
                      <strong>{name}</strong>
                    </span>
                    <small>{group || "미지정"}{savedOutfit ? ` · 복장: ${savedOutfit}` : ""}</small>
                  </span>
                </label>;
              })}
            </div>
          )}
        </div>

        {selectedCharacters.length > 0 && (
          <div className="asset-bulk-order-strip" aria-label="선택된 캐릭터 실행 순서">
            <span className="asset-bulk-order-label">실행 순서</span>
            <ol className="asset-bulk-order-chips">
              {selectedCharacters.map((name, index) => <li key={name} className="asset-bulk-order-item">
                <span className="asset-bulk-order-chip">
                  <span className="asset-bulk-char-order">{index + 1}</span>
                  <strong>{name}</strong>
                  <button type="button" className="icon-button" aria-label={`${name} 앞으로 이동`} disabled={busy || index === 0} onClick={() => moveSelected(index, -1)}><ChevronLeft size={12} /></button>
                  <button type="button" className="icon-button" aria-label={`${name} 뒤로 이동`} disabled={busy || index === selectedCharacters.length - 1} onClick={() => moveSelected(index, 1)}><ChevronRight size={12} /></button>
                  <button type="button" className="icon-button" aria-label={`${name} 제외`} disabled={busy} onClick={() => setSelectedCharacters(previous => previous.filter(item => item !== name))}><X size={12} /></button>
                </span>
                {index < selectedCharacters.length - 1 && <ArrowRight size={13} className="asset-bulk-order-arrow" aria-hidden="true" />}
              </li>)}
            </ol>
          </div>
        )}
      </section>

      <section className="asset-bulk-multi-section" aria-label="표정·복장 및 공통 그림체 설정">
        <label className="asset-check">
          <input type="checkbox" checked={multiKeepExpression} disabled={busy} onChange={event => setMultiKeepExpression(event.target.checked)} />
          슬롯별 표정·구도 유지
        </label>
        <p className="field-help asset-bulk-range-hint">체크를 유지하면 각 슬롯의 표정·구도를 모든 캐릭터에 그대로 적용합니다. 체크를 해제하면 각 캐릭터에 저장된 기본 표정·구도를 사용합니다.</p>
        <div className="asset-bulk-outfit-row">
          <fieldset className="asset-chain-save-scope" disabled={busy}>
            <legend>복장 적용 방식</legend>
            <label className="asset-check">
              <input type="radio" name="batch-multi-outfit-mode" checked={outfitMode === "character"} onChange={() => setOutfitMode("character")} />
              <span>각 캐릭터의 저장된 복장 사용 (기본)</span>
            </label>
            <label className="asset-check">
              <input type="radio" name="batch-multi-outfit-mode" checked={outfitMode === "keep_slot"} onChange={() => setOutfitMode("keep_slot")} />
              <span>현재 체인 슬롯의 복장 유지</span>
            </label>
            <label className="asset-check">
              <input type="radio" name="batch-multi-outfit-mode" checked={outfitMode === "common_preset"} onChange={() => setOutfitMode("common_preset")} />
              <span>공통 복장 프리셋 지정</span>
            </label>
            {outfitMode === "common_preset" && (
              <label className="field asset-bulk-common-outfit">공통 복장
                <SearchableSelect aria-label="공통 복장" value={commonOutfit} disabled={busy || !outfitNames.length} onChange={event => setCommonOutfit(event.target.value)}>
                  <option value="">{outfitNames.length ? "복장 프리셋 선택" : "저장된 복장 없음"}</option>
                  <AssetGroupedOptions items={outfitNames.map(name => ({ id: name, name, scope: tags.preset_scopes?.outfits?.[name] || "local" }))} />
                </SearchableSelect>
              </label>
            )}
          </fieldset>
        </div>

        <AssetBatchPresets
          slot={styleBulk}
          tags={tags}
          stylePresets={stylePresets}
          disabled={busy || styleBusy}
          hideCharacter
          onExclude={section => setStyleBulk(previous => excludeAssetBatchSection(previous, section))}
          onLoad={(section, id) => onLoadPreset(section, id, patch => setStyleBulk(previous => updateAssetBatchPatch(previous, normalizeAssetBatchLoadedSection(section, patch))))}
        />
        <AssetBatchSettings
          {...formProps}
          sections={["style"]}
          slot={styleBulkValues}
          batchPatch={styleBulk}
          onChange={patch => setStyleBulk(previous => updateAssetBatchPatch(previous, patch))}
        />
        <p className="field-help">그림체 불러오기를 ‘적용 안 함’으로 두면 기존 체인 슬롯의 그림체 설정을 그대로 유지합니다.</p>
        {inactiveChainsCount > 0 && (hasStyleChanges || outfitMode === "common_preset") && (
          <label className="asset-check">
            <input type="checkbox" checked={bulkActiveOnly} disabled={busy || !activeChainsCount} onChange={event => setBulkActiveOnly(event.target.checked)} />
            그림체·복장 변경을 활성 슬롯에만 적용 ({activeChainsCount}개 · 비활성 {inactiveChainsCount}개 유지)
          </label>
        )}
      </section>

      {error && <p className="settings-feedback error" role="alert">{error}</p>}
      <div className="asset-actions asset-bulk-footer">
        <span className="field-help asset-bulk-footer-summary">
          {selectedCharacters.length >= 2
            ? `활성 ${effectiveActiveCount}슬롯 × ${selectedCharacters.length}명${repeat > 1 ? ` × ${repeat}회` : ""} = 총 ${totalGeneratedImages}장`
            : selectedCharacters.length === 1
              ? `1명 선택 시 단일 캐릭터로 바로 적용됩니다.`
              : `캐릭터를 2명 이상 선택하면 순차 실행이 활성화됩니다.`}
        </span>
        <div className="asset-actions">
          <button type="button" className="button" disabled={busy} onClick={onClose}>취소</button>
          <button type="button" className="button primary" disabled={busy || !multiReady} onClick={handleApplyMulti}>
            {selectedCharacters.length >= 2
              ? `${selectedCharacters.length}명 순차 실행 적용 (${totalGeneratedImages}장)`
              : selectedCharacters.length === 1
                ? `${selectedCharacters[0]} 단일 적용`
                : "순차 실행 적용"}
          </button>
        </div>
      </div>
    </div>}
  </Modal>;
}
