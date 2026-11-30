import { useMemo, useRef, useState } from "react";
import {
  CheckSquare,
  Eye,
  EyeOff,
  LoaderCircle,
  RotateCcw,
  Save,
  Search,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";
import { Badge, Empty, Modal, Toggle } from "./components";
import { assetOutputLabels, assetRequest, type AssetRecord } from "./asset";
import {
  applyAssetChainRangeSelection,
  buildAssetChainGroups,
  isAssetChainSlotEnabled,
  parseAssetChainRange,
  resolveAssetBatchCharacterSlot,
  setAssetChainSlotEnabled,
} from "./assetBatch";

type StatusFilter = "all" | "active" | "inactive";

export function AssetChainSlotManagerModal({
  chains,
  stylePresets,
  tags,
  batchCharacters = [],
  batchCharacterKeepOutfit = false,
  batchCharacterKeepExpression = true,
  disabled,
  onApply,
  onSaveSubset,
  onClose,
}: {
  chains: AssetRecord[];
  stylePresets: AssetRecord[];
  tags: AssetRecord;
  batchCharacters?: string[];
  batchCharacterKeepOutfit?: boolean;
  batchCharacterKeepExpression?: boolean;
  disabled: boolean;
  onApply: (nextChains: AssetRecord[]) => void;
  onSaveSubset: (slots: AssetRecord[], suggestedName?: string) => void;
  onClose: () => void;
}) {
  const [workingChains, setWorkingChains] = useState<AssetRecord[]>(() => chains);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [query, setQuery] = useState("");
  const [activeGroup, setActiveGroup] = useState("");
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const [anchor, setAnchor] = useState<string | null>(null);
  const [rangeInput, setRangeInput] = useState("");
  const [rangeError, setRangeError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [checkingMissing, setCheckingMissing] = useState(false);
  const shiftPressedRef = useRef(false);

  const styleNames = useMemo(
    () => new Map(stylePresets.map(preset => [preset.id, preset.name])),
    [stylePresets],
  );

  const dirty = useMemo(() => {
    if (workingChains.length !== chains.length) return true;
    return workingChains.some((slot, index) => (
      slot._id !== chains[index]._id
      || isAssetChainSlotEnabled(slot) !== isAssetChainSlotEnabled(chains[index])
    ));
  }, [workingChains, chains]);

  const activeCount = useMemo(
    () => workingChains.filter(isAssetChainSlotEnabled).length,
    [workingChains],
  );
  const inactiveCount = workingChains.length - activeCount;

  const sequentialMode = batchCharacters.length >= 2;
  const hasCharacterSlot = useMemo(
    () => sequentialMode || workingChains.some(slot => typeof slot.character === "string" && slot.character.trim().length > 0),
    [sequentialMode, workingChains],
  );

  const indexedSlots = useMemo(() => {
    const names = workingChains.map(slot => (typeof slot.expression === "string" ? slot.expression : ""));
    const { groups, resolveGroup } = buildAssetChainGroups(names);
    const items = workingChains.map((slot, index) => {
      const expression = typeof slot.expression === "string" ? slot.expression.trim() : "";
      const character = typeof slot.character === "string" ? slot.character.trim() : "";
      const outfit = typeof slot.outfit === "string" ? slot.outfit.trim() : "";
      const naturalPreset = typeof slot.natural_language_preset === "string" ? slot.natural_language_preset.trim() : "";
      const styleName = styleNames.get(slot.asset_style_preset_id) || "";
      return {
        slot,
        id: String(slot._id),
        number: index + 1,
        enabled: isAssetChainSlotEnabled(slot),
        expression,
        character,
        outfit,
        naturalPreset,
        styleName,
        group: resolveGroup(expression),
      };
    });
    return { items, groups };
  }, [workingChains, styleNames]);

  const groupStats = useMemo(() => {
    const map = new Map<string, { active: number; total: number; selected: number }>();
    for (const item of indexedSlots.items) {
      const entry = map.get(item.group) || { active: 0, total: 0, selected: 0 };
      entry.total += 1;
      if (item.enabled) entry.active += 1;
      if (selected.has(item.id)) entry.selected += 1;
      map.set(item.group, entry);
    }
    return map;
  }, [indexedSlots.items, selected]);

  const visibleItems = useMemo(() => {
    const normalizedQuery = query.trim().toLocaleLowerCase();
    return indexedSlots.items.filter(item => {
      if (statusFilter === "active" && !item.enabled) return false;
      if (statusFilter === "inactive" && item.enabled) return false;
      if (activeGroup && item.group !== activeGroup) return false;
      if (!normalizedQuery) return true;
      const haystack = `${item.number} ${String(item.number).padStart(2, "0")} ${item.expression} ${item.character} ${item.outfit} ${item.naturalPreset} ${item.styleName}`.toLocaleLowerCase();
      return haystack.includes(normalizedQuery);
    });
  }, [indexedSlots.items, statusFilter, activeGroup, query]);

  const visibleIds = useMemo(() => visibleItems.map(item => item.id), [visibleItems]);

  const selectedSlots = useMemo(
    () => workingChains.filter(slot => selected.has(String(slot._id))),
    [workingChains, selected],
  );

  const visibleSelectedCount = visibleItems.filter(item => selected.has(item.id)).length;
  const blocked = disabled || checkingMissing;

  function toggleSelect(id: string, nextChecked: boolean, shiftKey: boolean) {
    const result = applyAssetChainRangeSelection(selected, visibleIds, id, anchor, nextChecked, shiftKey);
    setSelected(result.selected);
    setAnchor(result.anchor);
    setRangeError("");
  }

  function toggleSlotEnabled(id: string, enabled: boolean) {
    setWorkingChains(previous => previous.map(slot => (
      String(slot._id) === id ? setAssetChainSlotEnabled(slot, enabled) : slot
    )));
    setFeedback("");
  }

  function applyRange(select: boolean) {
    const parsed = parseAssetChainRange(rangeInput, workingChains.length);
    if (parsed.error) {
      setRangeError(parsed.error);
      return;
    }
    setRangeError("");
    setSelected(previous => {
      const next = new Set(previous);
      for (const number of parsed.numbers) {
        const slot = workingChains[number - 1];
        if (!slot) continue;
        const id = String(slot._id);
        if (select) next.add(id);
        else next.delete(id);
      }
      return next;
    });
    setFeedback(`슬롯 번호 범위 ${parsed.numbers.length}개를 ${select ? "선택" : "해제"}했습니다.`);
  }

  function setSelectedEnabled(enabled: boolean) {
    if (!selected.size) return;
    setWorkingChains(previous => previous.map(slot => (
      selected.has(String(slot._id)) ? setAssetChainSlotEnabled(slot, enabled) : slot
    )));
    setFeedback(`선택한 ${selected.size}개 슬롯을 ${enabled ? "활성화" : "비활성화"}했습니다.`);
  }

  function enableSelectedOnly() {
    if (!selected.size) return;
    setWorkingChains(previous => previous.map(slot => (
      setAssetChainSlotEnabled(slot, selected.has(String(slot._id)))
    )));
    setFeedback(`선택한 ${selected.size}개 슬롯만 활성화하고 나머지를 비활성화했습니다.`);
  }

  function setAllEnabled(enabled: boolean) {
    if (!workingChains.length) return;
    setWorkingChains(previous => previous.map(slot => setAssetChainSlotEnabled(slot, enabled)));
    setFeedback(`전체 ${workingChains.length}개 슬롯을 ${enabled ? "활성화" : "비활성화"}했습니다.`);
  }

  function deleteSelected() {
    if (!selected.size) return;
    const count = selected.size;
    setWorkingChains(previous => previous.filter(slot => !selected.has(String(slot._id))));
    setSelected(new Set());
    setAnchor(null);
    setFeedback(`선택한 ${count}개 슬롯을 목록에서 삭제했습니다. ‘변경 적용’을 누르면 반영됩니다.`);
  }

  async function selectUngeneratedSlots() {
    const uniqueCharacters = sequentialMode
      ? batchCharacters.filter(name => !!tags.characters?.[name])
      : [...new Set(
        workingChains
          .map(slot => (typeof slot.character === "string" ? slot.character.trim() : ""))
          .filter(Boolean),
      )];
    if (!uniqueCharacters.length) return;
    setCheckingMissing(true);
    setRangeError("");
    setFeedback("");
    try {
      const countsByCharacter = new Map<string, Map<string, number>>();
      await Promise.all(uniqueCharacters.map(async character => {
        const result = await assetRequest(`asset_mode/characters/${encodeURIComponent(character)}/gallery`);
        const map = new Map<string, number>();
        for (const item of result.gallery || []) {
          const key = `${item.outfit || "기본"}\0${item.expression || "기본"}`;
          map.set(key, Number(item.image_count) || 0);
        }
        countsByCharacter.set(character, map);
      }));
      const missingIds = new Set<string>();
      let skippedUnassigned = 0;
      for (const slot of workingChains) {
        if (sequentialMode) {
          const hasMissing = uniqueCharacters.some(character => {
            const resolved = resolveAssetBatchCharacterSlot(slot, character, tags, batchCharacterKeepOutfit, batchCharacterKeepExpression);
            const labels = assetOutputLabels(resolved);
            const key = `${labels.outfit}\0${labels.expression}`;
            return (countsByCharacter.get(character)?.get(key) || 0) === 0;
          });
          if (hasMissing) missingIds.add(String(slot._id));
          continue;
        }
        const character = typeof slot.character === "string" ? slot.character.trim() : "";
        if (!character) {
          skippedUnassigned += 1;
          continue;
        }
        const labels = assetOutputLabels(slot);
        const key = `${labels.outfit}\0${labels.expression}`;
        const existing = countsByCharacter.get(character)?.get(key) || 0;
        if (existing === 0) missingIds.add(String(slot._id));
      }
      setSelected(missingIds);
      const unassignedNote = skippedUnassigned > 0 ? ` (캐릭터 미지정 ${skippedUnassigned}개 제외)` : "";
      setFeedback(
        missingIds.size > 0
          ? (sequentialMode
            ? `순차 실행 캐릭터(${uniqueCharacters.length}명) 중 미생성 이미지가 있는 슬롯 ${missingIds.size}개를 선택했습니다.`
            : `미생성 슬롯 ${missingIds.size}개를 선택했습니다.${unassignedNote}`)
          : `확인된 모든 슬롯에 이미 생성된 이미지가 있습니다.${unassignedNote}`,
      );
    } catch (cause) {
      setRangeError(cause instanceof Error ? cause.message : "미생성 슬롯을 확인하지 못했습니다.");
    } finally {
      setCheckingMissing(false);
    }
  }

  function handleSaveSubset() {
    if (!selectedSlots.length) return;
    const suggested = activeGroup && activeGroup !== "__other__" ? activeGroup : "";
    onSaveSubset(selectedSlots, suggested);
  }

  return <Modal
    title="슬롯 편집 · 활성 관리"
    className="asset-chain-tool-modal"
    backgroundable={false}
    closeDisabled={blocked}
    onClose={onClose}
  >
    <div className="asset-chain-tool-body">
      <div className="asset-chain-manager-summary">
        <div className="asset-chain-manager-badges">
          <Badge tone="neutral">전체 {workingChains.length}개</Badge>
          <Badge tone="green">활성 {activeCount}개</Badge>
          <Badge tone={inactiveCount > 0 ? "rose" : "neutral"}>비활성 {inactiveCount}개</Badge>
          {dirty && <Badge tone="lavender">변경 있음</Badge>}
        </div>
        <div className="asset-actions">
          <button type="button" className="button secondary small" disabled={blocked || activeCount === workingChains.length} onClick={() => setAllEnabled(true)}>
            <Eye size={13} />모두 활성화
          </button>
          <button type="button" className="button secondary small" disabled={blocked || activeCount === 0} onClick={() => setAllEnabled(false)}>
            <EyeOff size={13} />모두 비활성화
          </button>
        </div>
      </div>

      <div className="asset-chain-tool-filters">
        <div className="asset-chain-status-tabs" role="group" aria-label="슬롯 활성 상태 필터">
          {([
            ["all", `전체 (${workingChains.length})`],
            ["active", `활성 (${activeCount})`],
            ["inactive", `비활성 (${inactiveCount})`],
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              className="button secondary small"
              aria-pressed={statusFilter === key}
              disabled={blocked}
              onClick={() => setStatusFilter(key)}
            >{label}</button>
          ))}
        </div>
        <label className="search-field asset-chain-tool-search">
          <Search size={15} aria-hidden="true" />
          <input
            type="search"
            aria-label="슬롯 검색"
            placeholder="슬롯 번호, 표정·구도, 복장, 캐릭터 검색"
            value={query}
            disabled={blocked}
            onChange={event => setQuery(event.target.value)}
          />
        </label>
      </div>

      {indexedSlots.groups.length > 0 && (
        <div className="asset-chain-tool-groups" role="group" aria-label="표정·구도 접두사 그룹 필터">
          <button
            type="button"
            className="button secondary small"
            aria-pressed={activeGroup === ""}
            disabled={blocked}
            onClick={() => setActiveGroup("")}
          >전체 ({activeCount}/{workingChains.length})</button>
          {indexedSlots.groups.map(group => {
            const stat = groupStats.get(group.key) || { active: 0, total: group.count, selected: 0 };
            const pressed = activeGroup === group.key;
            return <button
              key={group.key}
              type="button"
              className={`button secondary small${stat.selected > 0 ? " has-selection" : ""}`}
              aria-pressed={pressed}
              disabled={blocked}
              onClick={() => setActiveGroup(pressed ? "" : group.key)}
            >{group.label} ({stat.active}/{stat.total})</button>;
          })}
        </div>
      )}

      <div className="asset-chain-tool-range">
        <div className="asset-chain-tool-range-input">
          <input
            type="text"
            aria-label="슬롯 번호 범위 입력"
            placeholder="슬롯 번호 범위 (예: 1-30, 45)"
            value={rangeInput}
            disabled={blocked || !workingChains.length}
            onChange={event => { setRangeInput(event.target.value); if (rangeError) setRangeError(""); }}
            onKeyDown={event => { if (event.key === "Enter") { event.preventDefault(); applyRange(true); } }}
          />
          <button type="button" className="button secondary small" disabled={blocked || !workingChains.length} onClick={() => applyRange(true)}>범위 선택</button>
          <button type="button" className="button secondary small" disabled={blocked || !workingChains.length} onClick={() => applyRange(false)}>범위 해제</button>
        </div>
        <div className="asset-actions">
          <button
            type="button"
            className="button secondary small"
            disabled={blocked || !visibleItems.length || visibleSelectedCount === visibleItems.length}
            onClick={() => setSelected(previous => new Set([...previous, ...visibleIds]))}
          ><CheckSquare size={13} />표시 항목 전체 선택</button>
          <button
            type="button"
            className="button secondary small"
            disabled={blocked || !visibleSelectedCount}
            onClick={() => setSelected(previous => {
              const next = new Set(previous);
              for (const id of visibleIds) next.delete(id);
              return next;
            })}
          ><Square size={13} />표시 항목 해제</button>
          {selected.size > 0 && (
            <button type="button" className="button secondary small" disabled={blocked} onClick={() => setSelected(new Set())}>전체 해제</button>
          )}
          <button
            type="button"
            className="button secondary small"
            disabled={blocked || !hasCharacterSlot}
            title={hasCharacterSlot ? "캐릭터 폴더에 아직 이미지가 없는 슬롯만 선택합니다." : "캐릭터가 지정된 슬롯이 있을 때 사용할 수 있습니다."}
            onClick={() => void selectUngeneratedSlots()}
          >
            {checkingMissing ? <LoaderCircle size={13} className="asset-chain-spin" /> : <Sparkles size={13} />}
            미생성 슬롯 선택
          </button>
        </div>
      </div>

      <div className="asset-chain-manager-bulk-bar" role="group" aria-label="선택 슬롯 일괄 작업">
        <Badge tone={selected.size > 0 ? "rose" : "neutral"}>선택 {selected.size}개</Badge>
        <div className="asset-actions">
          <button type="button" className="button secondary small" disabled={blocked || !selected.size} onClick={() => setSelectedEnabled(true)}>
            <Eye size={13} />선택 활성화
          </button>
          <button type="button" className="button secondary small" disabled={blocked || !selected.size} onClick={() => setSelectedEnabled(false)}>
            <EyeOff size={13} />선택 비활성화
          </button>
          <button type="button" className="button secondary small" disabled={blocked || !selected.size} onClick={enableSelectedOnly}>
            선택만 활성화
          </button>
          <button type="button" className="button secondary small" disabled={blocked || !selected.size} onClick={handleSaveSubset}>
            <Save size={13} />선택 슬롯 프리셋 저장
          </button>
          <button type="button" className="button danger small" disabled={blocked || !selected.size} onClick={deleteSelected}>
            <Trash2 size={13} />선택 삭제
          </button>
        </div>
      </div>

      {rangeError && <p className="settings-feedback error" role="alert">{rangeError}</p>}
      {feedback && !rangeError && <p className="field-help asset-chain-tool-feedback" role="status">{feedback}</p>}

      <div className="asset-chain-tool-list-wrap" aria-label="체인 슬롯 목록">
        {!visibleItems.length ? (
          <Empty title={workingChains.length ? "조건에 맞는 슬롯이 없습니다" : "남은 체인 슬롯이 없습니다"}>
            {workingChains.length ? "상태 필터나 검색어, 그룹 필터를 확인해 보세요." : "취소를 누르거나 되돌리기로 기존 슬롯을 복구할 수 있습니다."}
          </Empty>
        ) : (
          <ul className="asset-chain-tool-list">
            {visibleItems.map(item => {
              const checked = selected.has(item.id);
              const metaParts = [
                sequentialMode ? `순차 ${batchCharacters.length}명 (${batchCharacters[0]} 외 ${batchCharacters.length - 1}명)` : (item.character || "캐릭터 미지정"),
                item.outfit ? `복장: ${item.outfit}` : "",
                item.styleName ? `그림체: ${item.styleName}` : "",
                item.naturalPreset ? `자연어: ${item.naturalPreset}` : "",
              ].filter(Boolean);
              return <li
                key={item.id}
                className={`asset-chain-tool-row${checked ? " is-selected" : ""}${item.enabled ? "" : " is-disabled"}`}
              >
                <label
                  className="asset-chain-tool-row-main"
                  onMouseDown={event => {
                    shiftPressedRef.current = event.shiftKey;
                    if (event.shiftKey) event.preventDefault();
                  }}
                >
                  <input
                    type="checkbox"
                    aria-label={`슬롯 ${item.number} 선택`}
                    checked={checked}
                    disabled={blocked}
                    onKeyDown={event => { shiftPressedRef.current = event.shiftKey; }}
                    onChange={event => {
                      const shift = shiftPressedRef.current;
                      shiftPressedRef.current = false;
                      toggleSelect(item.id, event.target.checked, shift);
                    }}
                  />
                  <span className="asset-chain-tool-index">{String(item.number).padStart(2, "0")}</span>
                  <div className="asset-chain-tool-row-text">
                    <span className="asset-chain-tool-row-title">
                      <strong>{item.expression || "(표정·구도 미지정)"}</strong>
                    </span>
                    <span className="asset-chain-tool-row-preview">{metaParts.join(" · ")}</span>
                  </div>
                </label>
                <div className="asset-chain-tool-row-state">
                  <Badge tone={item.enabled ? "green" : "neutral"}>{item.enabled ? "활성" : "비활성"}</Badge>
                  <Toggle
                    checked={item.enabled}
                    disabled={blocked}
                    label={`슬롯 ${item.number} 활성화`}
                    onChange={next => toggleSlotEnabled(item.id, next)}
                  />
                </div>
              </li>;
            })}
          </ul>
        )}
      </div>
      <p className="field-help asset-chain-tool-hint">Shift+클릭으로 목록 범위를 한 번에 선택하거나 해제할 수 있습니다 · 표시 {visibleItems.length} / {workingChains.length}개</p>
    </div>

    <div className="asset-actions asset-chain-tool-footer">
      <div className="asset-chain-tool-footer-meta">
        {dirty && (
          <button
            type="button"
            className="button secondary small"
            disabled={blocked}
            onClick={() => {
              setWorkingChains(chains);
              setSelected(new Set());
              setAnchor(null);
              setFeedback("편집 전 상태로 되돌렸습니다.");
            }}
          ><RotateCcw size={13} />되돌리기</button>
        )}
      </div>
      <div className="asset-actions">
        <button type="button" className="button" disabled={blocked} onClick={onClose}>취소</button>
        <button
          type="button"
          className="button primary"
          disabled={blocked || !dirty}
          onClick={() => onApply(workingChains)}
        >변경 적용</button>
      </div>
    </div>
  </Modal>;
}
