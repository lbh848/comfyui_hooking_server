import { useMemo, useRef, useState } from "react";
import { CheckSquare, Filter, Layers, Search, Square } from "lucide-react";
import { Badge, Empty, Modal } from "./components";
import { getAssetPresetValues, type AssetRecord } from "./asset";
import {
  applyAssetChainRangeSelection,
  assetChainBulkFields,
  buildAssetChainGroups,
  buildAssetChainSlotsFromPresets,
  parseAssetChainRange,
  type AssetChainBulkFieldKey,
} from "./assetBatch";

type BaseSource = "current" | "last" | "empty";
type ApplyMode = "append" | "replace";

type PresetRow = {
  name: string;
  scope: string;
  customGroup: string;
  preview: string;
  group: string;
  inChain: boolean;
};

export function AssetChainBulkAddModal({
  tags,
  currentSlot,
  chains,
  stylePresets,
  disabled,
  onApply,
  onClose,
}: {
  tags: AssetRecord;
  currentSlot: AssetRecord;
  chains: AssetRecord[];
  stylePresets: AssetRecord[];
  disabled: boolean;
  onApply: (slots: AssetRecord[], mode: ApplyMode, fieldLabel: string) => void;
  onClose: () => void;
}) {
  const [fieldKey, setFieldKey] = useState<AssetChainBulkFieldKey>("expression");
  const [baseSource, setBaseSource] = useState<BaseSource>(() => {
    if (chains.length > 0) return "last";
    if (currentSlot.character || currentSlot.asset_style_preset_id) return "current";
    return "empty";
  });
  const [applyMode, setApplyMode] = useState<ApplyMode>(() => (chains.length > 0 ? "append" : "replace"));
  const [query, setQuery] = useState("");
  const [activeGroup, setActiveGroup] = useState("");
  const [selectedOnly, setSelectedOnly] = useState(false);
  const [skipExisting, setSkipExisting] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const [anchor, setAnchor] = useState<string | null>(null);
  const [rangeInput, setRangeInput] = useState("");
  const [rangeError, setRangeError] = useState("");
  const shiftPressedRef = useRef(false);

  const field = assetChainBulkFields.find(item => item.key === fieldKey) || assetChainBulkFields[0];

  const existingValues = useMemo(() => {
    const set = new Set<string>();
    for (const slot of chains) {
      const value = typeof slot[field.key] === "string" ? slot[field.key].trim() : "";
      if (value) set.add(value);
    }
    return set;
  }, [chains, field.key]);

  const rawRows = useMemo(() => {
    const values = field.key === "natural_language_preset"
      ? (tags.natural_language_presets || {})
      : getAssetPresetValues(tags, field.category);
    const scopes = tags.preset_scopes?.[field.category] || {};
    const customGroups = tags.preset_groups?.[field.category] || {};
    const names = Object.keys(values).sort((a, b) => a.localeCompare(b, "ko", { numeric: true }));
    const { groups, resolveGroup } = buildAssetChainGroups(names, customGroups);
    const rows: PresetRow[] = names.map(name => {
      const rawValue = values[name];
      const preview = Array.isArray(rawValue)
        ? rawValue.join(", ")
        : typeof rawValue === "string"
          ? rawValue
          : "";
      return {
        name,
        scope: scopes[name] || "local",
        customGroup: scopes[name] === "local" ? (customGroups[name] || "") : "",
        preview,
        group: resolveGroup(name),
        inChain: existingValues.has(name),
      };
    });
    return { rows, groups };
  }, [tags, field.key, field.category, existingValues]);

  const selectedCountByGroup = useMemo(() => {
    const counts = new Map<string, number>();
    for (const row of rawRows.rows) {
      if (selected.has(row.name)) {
        counts.set(row.group, (counts.get(row.group) || 0) + 1);
      }
    }
    return counts;
  }, [rawRows.rows, selected]);

  const visibleRows = useMemo(() => {
    const normalizedQuery = query.trim().toLocaleLowerCase();
    return rawRows.rows.filter(row => {
      if (selectedOnly && !selected.has(row.name)) return false;
      if (activeGroup && row.group !== activeGroup) return false;
      if (!normalizedQuery) return true;
      return row.name.toLocaleLowerCase().includes(normalizedQuery)
        || row.preview.toLocaleLowerCase().includes(normalizedQuery);
    });
  }, [rawRows.rows, query, activeGroup, selectedOnly, selected]);

  const visibleIds = useMemo(() => visibleRows.map(row => row.name), [visibleRows]);

  const selectedOrderedNames = useMemo(
    () => rawRows.rows.filter(row => selected.has(row.name)).map(row => row.name),
    [rawRows.rows, selected],
  );

  const overlapCount = useMemo(
    () => selectedOrderedNames.filter(name => existingValues.has(name)).length,
    [selectedOrderedNames, existingValues],
  );

  const effectiveNames = useMemo(
    () => (applyMode === "append" && skipExisting
      ? selectedOrderedNames.filter(name => !existingValues.has(name))
      : selectedOrderedNames),
    [applyMode, skipExisting, selectedOrderedNames, existingValues],
  );

  const resolvedBaseSlot = useMemo<AssetRecord>(() => {
    if (baseSource === "last" && chains.length > 0) return chains[chains.length - 1];
    if (baseSource === "current") return currentSlot;
    return {};
  }, [baseSource, chains, currentSlot]);

  const baseSummary = useMemo(() => {
    if (baseSource === "empty") return "빈 슬롯 (선택한 프리셋 항목만 채움)";
    const styleName = stylePresets.find(item => item.id === resolvedBaseSlot.asset_style_preset_id)?.name;
    const parts = [
      resolvedBaseSlot.character ? `캐릭터 ${resolvedBaseSlot.character}` : "캐릭터 미지정",
      styleName ? `그림체 ${styleName}` : "그림체 미지정",
      resolvedBaseSlot.outfit ? `복장 ${resolvedBaseSlot.outfit}` : "",
    ].filter(Boolean);
    return parts.join(" · ");
  }, [baseSource, resolvedBaseSlot, stylePresets]);

  function changeField(nextKey: AssetChainBulkFieldKey) {
    setFieldKey(nextKey);
    setSelected(new Set());
    setAnchor(null);
    setActiveGroup("");
    setQuery("");
    setSelectedOnly(false);
    setRangeInput("");
    setRangeError("");
  }

  function toggleRow(name: string, nextChecked: boolean, shiftKey: boolean) {
    const result = applyAssetChainRangeSelection(selected, visibleIds, name, anchor, nextChecked, shiftKey);
    setSelected(result.selected);
    setAnchor(result.anchor);
    setRangeError("");
  }

  function applyRange(select: boolean) {
    const parsed = parseAssetChainRange(rangeInput, visibleRows.length);
    if (parsed.error) {
      setRangeError(parsed.error);
      return;
    }
    setRangeError("");
    setSelected(previous => {
      const next = new Set(previous);
      for (const number of parsed.numbers) {
        const target = visibleRows[number - 1];
        if (!target) continue;
        if (select) next.add(target.name);
        else next.delete(target.name);
      }
      return next;
    });
  }

  function handleConfirm() {
    if (disabled || !effectiveNames.length) return;
    const nextSlots = buildAssetChainSlotsFromPresets(resolvedBaseSlot, field.key, effectiveNames, tags);
    onApply(nextSlots, applyMode, field.label);
  }

  const visibleSelectedCount = visibleRows.filter(row => selected.has(row.name)).length;

  return <Modal
    title="슬롯 일괄 추가"
    className="asset-chain-tool-modal"
    backgroundable={false}
    closeDisabled={disabled}
    onClose={onClose}
  >
    <div className="asset-chain-tool-body">
      <div className="asset-chain-tool-config">
        <label className="field">추가할 프리셋 종류
          <select value={fieldKey} disabled={disabled} onChange={event => changeField(event.target.value as AssetChainBulkFieldKey)}>
            {assetChainBulkFields.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}
          </select>
        </label>
        <label className="field">기본 설정 원본
          <select value={baseSource} disabled={disabled} onChange={event => setBaseSource(event.target.value as BaseSource)}>
            <option value="current">현재 에셋 생성 적용값</option>
            {chains.length > 0 && <option value="last">마지막 체인 슬롯 기준</option>}
            <option value="empty">빈 슬롯 (선택 항목만 채움)</option>
          </select>
        </label>
        <label className="field">추가 방식
          <select value={applyMode} disabled={disabled} onChange={event => setApplyMode(event.target.value as ApplyMode)}>
            <option value="append">기존 슬롯 뒤에 추가 ({chains.length}개 유지)</option>
            <option value="replace">현재 슬롯 교체</option>
          </select>
        </label>
      </div>
      <p className="field-help asset-chain-tool-summary">적용 기준: {baseSummary}</p>

      <div className="asset-chain-tool-filters">
        <label className="search-field asset-chain-tool-search">
          <Search size={15} aria-hidden="true" />
          <input
            type="search"
            aria-label={`${field.label} 프리셋 검색`}
            placeholder={`${field.label} 이름이나 태그 검색`}
            value={query}
            disabled={disabled}
            onChange={event => setQuery(event.target.value)}
          />
        </label>
        <div className="asset-actions">
          <button
            type="button"
            className="button secondary small"
            aria-pressed={selectedOnly}
            disabled={disabled || (!selectedOnly && selected.size === 0)}
            onClick={() => setSelectedOnly(value => !value)}
          ><Filter size={13} />선택만 보기 ({selected.size})</button>
          <button
            type="button"
            className="button secondary small"
            disabled={disabled || !visibleRows.length || visibleSelectedCount === visibleRows.length}
            onClick={() => setSelected(previous => new Set([...previous, ...visibleIds]))}
          ><CheckSquare size={13} />표시 항목 전체 선택</button>
          <button
            type="button"
            className="button secondary small"
            disabled={disabled || !visibleSelectedCount}
            onClick={() => setSelected(previous => {
              const next = new Set(previous);
              for (const id of visibleIds) next.delete(id);
              return next;
            })}
          ><Square size={13} />표시 항목 해제</button>
          {selected.size > 0 && (
            <button
              type="button"
              className="button secondary small"
              disabled={disabled}
              onClick={() => { setSelected(new Set()); setSelectedOnly(false); }}
            >전체 해제</button>
          )}
        </div>
      </div>

      {rawRows.groups.length > 0 && (
        <div className="asset-chain-tool-groups" role="group" aria-label="접두사 그룹 필터">
          <button
            type="button"
            className="button secondary small"
            aria-pressed={activeGroup === ""}
            disabled={disabled}
            onClick={() => setActiveGroup("")}
          >전체 ({rawRows.rows.length})</button>
          {rawRows.groups.map(group => {
            const picked = selectedCountByGroup.get(group.key) || 0;
            const pressed = activeGroup === group.key;
            return <button
              key={group.key}
              type="button"
              className={`button secondary small${picked > 0 ? " has-selection" : ""}`}
              aria-pressed={pressed}
              disabled={disabled}
              onClick={() => setActiveGroup(pressed ? "" : group.key)}
            >{group.label} ({picked > 0 ? `${picked}/${group.count}` : group.count})</button>;
          })}
        </div>
      )}

      <div className="asset-chain-tool-range">
        <div className="asset-chain-tool-range-input">
          <input
            type="text"
            aria-label="목록 번호 범위 입력"
            placeholder="목록 번호 범위 (예: 1-30, 45)"
            value={rangeInput}
            disabled={disabled || !visibleRows.length}
            onChange={event => { setRangeInput(event.target.value); if (rangeError) setRangeError(""); }}
            onKeyDown={event => { if (event.key === "Enter") { event.preventDefault(); applyRange(true); } }}
          />
          <button type="button" className="button secondary small" disabled={disabled || !visibleRows.length} onClick={() => applyRange(true)}>범위 선택</button>
          <button type="button" className="button secondary small" disabled={disabled || !visibleRows.length} onClick={() => applyRange(false)}>범위 해제</button>
        </div>
        <span className="field-help">Shift+클릭으로 범위를 한 번에 선택할 수 있습니다 · 표시 {visibleRows.length} / {rawRows.rows.length}개</span>
      </div>
      {rangeError && <p className="settings-feedback error" role="alert">{rangeError}</p>}

      <div className="asset-chain-tool-list-wrap" aria-label={`${field.label} 프리셋 목록`}>
        {!visibleRows.length ? (
          <Empty title={rawRows.rows.length ? "조건에 맞는 프리셋이 없습니다" : `등록된 ${field.label} 프리셋이 없습니다`}>
            {rawRows.rows.length ? "검색어나 그룹 필터를 바꿔 보세요." : "프리셋 관리에서 먼저 프리셋을 추가해 주세요."}
          </Empty>
        ) : (
          <ul className="asset-chain-tool-list">
            {visibleRows.map((row, index) => {
              const checked = selected.has(row.name);
              return <li key={row.name} className={`asset-chain-tool-row${checked ? " is-selected" : ""}`}>
                <label
                  className="asset-chain-tool-row-main"
                  onMouseDown={event => {
                    shiftPressedRef.current = event.shiftKey;
                    if (event.shiftKey) event.preventDefault();
                  }}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={disabled}
                    onKeyDown={event => { shiftPressedRef.current = event.shiftKey; }}
                    onChange={event => {
                      const shift = shiftPressedRef.current;
                      shiftPressedRef.current = false;
                      toggleRow(row.name, event.target.checked, shift);
                    }}
                  />
                  <span className="asset-chain-tool-index">{String(index + 1).padStart(2, "0")}</span>
                  <div className="asset-chain-tool-row-text">
                    <span className="asset-chain-tool-row-title">
                      <strong>{row.name}</strong>
                      <Badge tone={row.scope === "builtin" ? "lavender" : "neutral"}>{row.scope === "builtin" ? "배포" : "사용자"}</Badge>
                      {row.customGroup && <Badge tone="rose">{row.customGroup}</Badge>}
                      {row.inChain && <Badge tone="green">체인에 있음</Badge>}
                    </span>
                    {row.preview && <span className="asset-chain-tool-row-preview">{row.preview}</span>}
                  </div>
                </label>
              </li>;
            })}
          </ul>
        )}
      </div>
    </div>

    <div className="asset-actions asset-chain-tool-footer">
      <div className="asset-chain-tool-footer-meta">
        <Badge tone={effectiveNames.length ? "rose" : "neutral"}>선택 {effectiveNames.length}개</Badge>
        {applyMode === "append" && overlapCount > 0 && (
          <label className="asset-check asset-chain-tool-skip-check">
            <input type="checkbox" checked={skipExisting} disabled={disabled} onChange={event => setSkipExisting(event.target.checked)} />
            이미 체인에 있는 항목 제외 ({overlapCount}개)
          </label>
        )}
      </div>
      <div className="asset-actions">
        <button type="button" className="button" disabled={disabled} onClick={onClose}>취소</button>
        <button type="button" className="button primary" disabled={disabled || !effectiveNames.length} onClick={handleConfirm}>
          <Layers size={14} />
          {applyMode === "replace"
            ? `선택한 ${effectiveNames.length}개로 교체`
            : `선택한 ${effectiveNames.length}개 슬롯 추가`}
        </button>
      </div>
    </div>
  </Modal>;
}
