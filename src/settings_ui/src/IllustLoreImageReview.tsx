import { memo, useMemo, useState } from "react";
import { RefreshCw } from "lucide-react";
import { LazyDetails, Panel } from "./components";
import { SearchableSelect, type SearchableSelectItem } from "./SearchableSelect";
import { IllustrationFeedback } from "./IllustBackups";
import { CharacterImportedLore } from "./IllustCharacterLore";
import { LoreNpcCardDetails, LoreNpcNameTagEditor } from "./IllustLoreNpcImport";
import type { CharacterLoreEntry } from "./characterLore";
import { getLoreNpcProfiles, type LoreImageGroup, type LoreNpc } from "./loreNpcShared";

const UNMATCHED_PAGE_SIZE = 50;

function suggestCustomCharacterName(groupLabel: string): string {
  return groupLabel
    .replace(/\.(?:webp|png|jpe?g|gif|bmp|avif)$/i, "")
    .trim()
    .replace(/[^\p{L}\p{N}_.-]+/gu, "_")
    .replace(/^[_.-]+|[_.-]+$/g, "");
}

export const IllustLoreImageReview = memo(function IllustLoreImageReview({
  candidates,
  loreEntries,
  groups,
  groupAssignments,
  groupProfileAssignments,
  excludedFileIndexes,
  existingNames,
  customCharacters = [],
  selectedMatched,
  selectedImageless,
  npcResults,
  npcErrors,
  disabled,
  hasFiles,
  onGroupChange,
  onGroupProfileChange,
  onAssignCustomName,
  onToggleMatched,
  onToggleAllMatched,
  onSelectNewMatched,
  onToggleImageless,
  onToggleAllImageless,
  onNameTagChange,
  onReclassify,
}: {
  candidates: LoreNpc[];
  loreEntries: CharacterLoreEntry[];
  groups: LoreImageGroup[];
  groupAssignments: Record<number, string>;
  groupProfileAssignments?: Record<number, number | null>;
  excludedFileIndexes: ReadonlySet<number>;
  existingNames: ReadonlySet<string>;
  customCharacters?: string[];
  selectedMatched: string[];
  selectedImageless: string[];
  npcResults: ReadonlyMap<string, string>;
  npcErrors: ReadonlyMap<string, string>;
  disabled: boolean;
  hasFiles: boolean;
  onGroupChange: (groupId: number, character: string) => void;
  onGroupProfileChange?: (groupId: number, profileIndex: number | null) => void;
  onAssignCustomName?: (groupId: number, rawName: string) => string | null;
  onToggleMatched: (name: string, checked: boolean) => void;
  onToggleAllMatched: (checked: boolean) => void;
  onSelectNewMatched?: () => void;
  onToggleImageless: (name: string, checked: boolean) => void;
  onToggleAllImageless: (checked: boolean) => void;
  onNameTagChange: (name: string, nextTag: string, profileIndex?: number) => void;
  onReclassify?: () => void;
}) {
  const [search, setSearch] = useState("");
  const [unmatchedPage, setUnmatchedPage] = useState(0);
  const [customTargetGroupId, setCustomTargetGroupId] = useState<number | null>(null);
  const [customTargetName, setCustomTargetName] = useState("");
  const [customTargetError, setCustomTargetError] = useState("");
  const needle = search.trim().toLowerCase();
  const registered = useMemo(() => new Set(Array.from(existingNames, name => name.toLowerCase())), [existingNames]);
  const selectedMatchedSet = useMemo(() => new Set(selectedMatched), [selectedMatched]);
  const selectedImagelessSet = useMemo(() => new Set(selectedImageless), [selectedImageless]);
  const candidateNameSet = useMemo(() => new Set(candidates.map(candidate => candidate.name)), [candidates]);

  const nonCandidateCustomNames = useMemo(
    () => customCharacters.filter(name => !candidateNameSet.has(name)),
    [customCharacters, candidateNameSet],
  );
  const nonCandidateCustomSet = useMemo(() => new Set(nonCandidateCustomNames), [nonCandidateCustomNames]);
  const nonCandidateExistingNames = useMemo(
    () => Array.from(existingNames).filter(name => !candidateNameSet.has(name) && !nonCandidateCustomSet.has(name)),
    [existingNames, candidateNameSet, nonCandidateCustomSet],
  );

  const candidateSelectItems = useMemo<SearchableSelectItem[]>(() => [
    { value: "", label: "미분류 (가져오지 않음)" },
    ...candidates.map(candidate => ({
      value: candidate.name,
      label: `${candidate.name}${candidate.aliases.length ? ` (${candidate.aliases.slice(0, 2).join(", ")})` : ""}`,
      search: candidate.aliases.join(" "),
    })),
    ...nonCandidateCustomNames.map(name => ({
      value: name,
      label: `${name} (${registered.has(name.toLowerCase()) ? "기존 캐릭터" : "직접 지정"})`,
      search: name,
    })),
    ...nonCandidateExistingNames.map(name => ({
      value: name,
      label: `${name} (기존 캐릭터)`,
      search: name,
    })),
  ], [candidates, nonCandidateCustomNames, nonCandidateExistingNames, registered]);

  const activeCountByGroup = useMemo(() => new Map(groups.map(group => [
    group.id,
    group.indexes.filter(index => !excludedFileIndexes.has(index)).length,
  ])), [groups, excludedFileIndexes]);

  const groupsByCharacter = useMemo(() => {
    const map = new Map<string, LoreImageGroup[]>();
    for (const candidate of candidates) map.set(candidate.name, []);
    for (const name of nonCandidateCustomNames) map.set(name, []);
    for (const name of nonCandidateExistingNames) map.set(name, []);
    for (const group of groups) {
      const assigned = groupAssignments[group.id] ?? (group.character || "");
      if (assigned && map.has(assigned)) map.get(assigned)!.push(group);
    }
    return map;
  }, [candidates, nonCandidateCustomNames, nonCandidateExistingNames, groups, groupAssignments]);

  const unmatchedGroups = useMemo(() => groups.filter(group => {
    const assigned = groupAssignments[group.id] ?? (group.character || "");
    return !assigned || !groupsByCharacter.has(assigned);
  }), [groups, groupAssignments, groupsByCharacter]);

  const matchedCandidates = useMemo(() => candidates.filter(candidate => {
    const assigned = groupsByCharacter.get(candidate.name) || [];
    return assigned.some(group => (activeCountByGroup.get(group.id) || 0) > 0);
  }), [candidates, groupsByCharacter, activeCountByGroup]);

  const matchedCustomNames = useMemo(() => [...nonCandidateCustomNames, ...nonCandidateExistingNames].filter(name => {
    const assigned = groupsByCharacter.get(name) || [];
    return assigned.some(group => (activeCountByGroup.get(group.id) || 0) > 0);
  }), [nonCandidateCustomNames, nonCandidateExistingNames, groupsByCharacter, activeCountByGroup]);

  const imagelessCandidates = useMemo(() => candidates.filter(candidate => {
    const assigned = groupsByCharacter.get(candidate.name) || [];
    return !assigned.some(group => (activeCountByGroup.get(group.id) || 0) > 0);
  }), [candidates, groupsByCharacter, activeCountByGroup]);

  const matchedImageCount = useMemo(() => {
    const loreSum = matchedCandidates.reduce((sum, candidate) => {
      const assigned = groupsByCharacter.get(candidate.name) || [];
      return sum + assigned.reduce((groupSum, group) => groupSum + (activeCountByGroup.get(group.id) || 0), 0);
    }, 0);
    const customSum = matchedCustomNames.reduce((sum, name) => {
      const assigned = groupsByCharacter.get(name) || [];
      return sum + assigned.reduce((groupSum, group) => groupSum + (activeCountByGroup.get(group.id) || 0), 0);
    }, 0);
    return loreSum + customSum;
  }, [matchedCandidates, matchedCustomNames, groupsByCharacter, activeCountByGroup]);

  const unmatchedFileCount = useMemo(
    () => unmatchedGroups.reduce((sum, group) => sum + group.count, 0),
    [unmatchedGroups],
  );

  const totalMatchedCount = matchedCandidates.length + matchedCustomNames.length;
  const selectedMatchedCount = matchedCandidates.filter(candidate => selectedMatchedSet.has(candidate.name)).length
    + matchedCustomNames.filter(name => selectedMatchedSet.has(name)).length;
  const newMatchedCount = matchedCandidates.filter(candidate => !registered.has(candidate.name.toLowerCase())).length
    + matchedCustomNames.filter(name => !registered.has(name.toLowerCase())).length;
  const existingMatchedCount = totalMatchedCount - newMatchedCount;
  const selectableImageless = imagelessCandidates.filter(
    candidate => !registered.has(candidate.name.toLowerCase()) && !npcResults.has(candidate.name),
  );
  const selectedImagelessCount = selectableImageless.filter(candidate => selectedImagelessSet.has(candidate.name)).length;

  const matchesCandidate = (candidate: LoreNpc, assignedGroups: LoreImageGroup[]) => {
    if (!needle) return true;
    if (candidate.name.toLowerCase().includes(needle)) return true;
    if (candidate.aliases.some(alias => alias.toLowerCase().includes(needle))) return true;
    if (candidate.profiles?.some(profile =>
      profile.label.toLowerCase().includes(needle)
      || profile.aliases.some(alias => alias.toLowerCase().includes(needle)),
    )) return true;
    return assignedGroups.some(group =>
      group.group.toLowerCase().includes(needle)
      || group.samples.some(sample => sample.toLowerCase().includes(needle)),
    );
  };

  const matchesCustomName = (name: string, assignedGroups: LoreImageGroup[]) => {
    if (!needle) return true;
    if (name.toLowerCase().includes(needle)) return true;
    return assignedGroups.some(group =>
      group.group.toLowerCase().includes(needle)
      || group.samples.some(sample => sample.toLowerCase().includes(needle)),
    );
  };

  const matchesGroup = (group: LoreImageGroup) => {
    if (!needle) return true;
    return group.group.toLowerCase().includes(needle)
      || group.samples.some(sample => sample.toLowerCase().includes(needle))
      || group.reason.toLowerCase().includes(needle);
  };

  const visibleMatched = matchedCandidates.filter(candidate => matchesCandidate(candidate, groupsByCharacter.get(candidate.name) || []));
  const visibleMatchedCustom = matchedCustomNames.filter(name => matchesCustomName(name, groupsByCharacter.get(name) || []));
  const visibleUnmatched = unmatchedGroups.filter(matchesGroup);
  const visibleImageless = imagelessCandidates.filter(candidate => matchesCandidate(candidate, []));
  const unmatchedPageCount = Math.max(1, Math.ceil(visibleUnmatched.length / UNMATCHED_PAGE_SIZE));
  const currentUnmatchedPage = Math.min(unmatchedPage, unmatchedPageCount - 1);
  const pagedUnmatched = visibleUnmatched.slice(
    currentUnmatchedPage * UNMATCHED_PAGE_SIZE,
    (currentUnmatchedPage + 1) * UNMATCHED_PAGE_SIZE,
  );

  const candidateByName = useMemo(
    () => new Map(candidates.map(candidate => [candidate.name, candidate])),
    [candidates],
  );

  const submitCustomName = (groupId: number) => {
    if (!onAssignCustomName) return;
    const errorMessage = onAssignCustomName(groupId, customTargetName);
    if (errorMessage) {
      setCustomTargetError(errorMessage);
      return;
    }
    setCustomTargetGroupId(null);
    setCustomTargetName("");
    setCustomTargetError("");
  };

  const renderGroupRow = (group: LoreImageGroup, currentCharacter: string) => {
    const activeCount = activeCountByGroup.get(group.id) || 0;
    const excludedCount = group.count - activeCount;
    const targetCandidate = currentCharacter ? candidateByName.get(currentCharacter) : undefined;
    const targetProfiles = targetCandidate ? getLoreNpcProfiles(targetCandidate) : [];
    const currentProfileIndex = groupProfileAssignments?.[group.id] ?? (typeof group.profile_index === "number" ? group.profile_index : null);
    const isCustomOpen = !currentCharacter && customTargetGroupId === group.id;
    return <div className="illust-lore-group-row" key={group.id}>
      <div className="illust-lore-group-meta">
        <div>
          <strong>{group.group}</strong>{" "}
          <span className="field-help">
            {activeCount.toLocaleString()}장{excludedCount > 0 ? ` (${excludedCount.toLocaleString()}장 제외됨)` : ""}
          </span>
        </div>
        {group.samples.length > 0 && <p className="field-help">예시: {group.samples.slice(0, 4).join(", ")}</p>}
        {group.reason && <p className="field-help">분류 근거: {group.reason}</p>}
      </div>
      <div className="illust-lore-group-select">
        <label className="field">
          <span className="sr-only">{group.group} 묶음 대상 캐릭터</span>
          <SearchableSelect
            aria-label={`${group.group} 묶음 대상 캐릭터`}
            value={currentCharacter}
            disabled={disabled}
            items={candidateSelectItems}
            onValueChange={next => {
              if (customTargetGroupId === group.id) {
                setCustomTargetGroupId(null);
                setCustomTargetError("");
              }
              onGroupChange(group.id, next);
            }}
          />
        </label>
        {!currentCharacter && onAssignCustomName && !isCustomOpen && (
          <button
            type="button"
            className="button secondary small"
            disabled={disabled}
            onClick={() => {
              setCustomTargetGroupId(group.id);
              setCustomTargetName(suggestCustomCharacterName(group.group));
              setCustomTargetError("");
            }}
          >직접 이름 지정</button>
        )}
        {targetProfiles.length > 1 && onGroupProfileChange && (
          <label className="field">
            <span className="sr-only">{group.group} 묶음 대상 프로필</span>
            <select
              aria-label={`${group.group} 묶음 대상 프로필`}
              value={currentProfileIndex === null ? "" : String(currentProfileIndex)}
              disabled={disabled}
              onChange={event => onGroupProfileChange(group.id, event.target.value === "" ? null : Number(event.target.value))}
            >
              <option value="">자동 매칭</option>
              {targetProfiles.map((profile, index) => (
                <option key={profile.id || index} value={String(index)}>[{index + 1}] {profile.label || `카드 ${index + 1}`}</option>
              ))}
            </select>
          </label>
        )}
      </div>
      {isCustomOpen && (
        <div className="illust-lore-group-custom-form">
          <label className="field">
            <span className="sr-only">{group.group} 묶음의 캐릭터 이름</span>
            <input
              autoFocus
              value={customTargetName}
              disabled={disabled}
              placeholder="영문, 숫자, _, -, ."
              aria-invalid={!!customTargetError}
              onChange={event => {
                setCustomTargetName(event.target.value);
                if (customTargetError) setCustomTargetError("");
              }}
              onKeyDown={event => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  submitCustomName(group.id);
                } else if (event.key === "Escape") {
                  event.preventDefault();
                  setCustomTargetGroupId(null);
                  setCustomTargetError("");
                }
              }}
            />
          </label>
          <button type="button" className="button primary small" disabled={disabled} onClick={() => submitCustomName(group.id)}>지정</button>
          <button type="button" className="button secondary small" disabled={disabled} onClick={() => { setCustomTargetGroupId(null); setCustomTargetError(""); }}>취소</button>
          {customTargetError && <p className="field-error">{customTargetError}</p>}
        </div>
      )}
    </div>;
  };

  return <Panel
    title="로어북 기반 분류 결과"
    aside={<span className="badge">일반 {totalMatchedCount}명 · NPC {imagelessCandidates.length}명 · 미분류 {unmatchedFileCount.toLocaleString()}장</span>}
    className="illust-character-import-group"
  >
    <div className="illust-form illust-character-import-body">
      <div className="illust-image-toolbar">
        <label className="field illust-lore-search">인물·이미지 묶음 검색
          <input value={search} onChange={event => { setSearch(event.target.value); setUnmatchedPage(0); }} placeholder="이름, 별칭 또는 파일명" />
        </label>
        {hasFiles && candidates.length > 0 && onReclassify && (
          <button type="button" className="button secondary" disabled={disabled} onClick={onReclassify}>
            <RefreshCw size={14} />이미지 다시 분류
          </button>
        )}
      </div>

      {totalMatchedCount > 0 && <section className="illust-lore-connection-group" data-connected="true">
        <div className="illust-lore-section-head">
          <h3>
            이미지가 매칭된 캐릭터 · 일반 캐릭터 등록
            <span className="badge">{selectedMatchedCount}/{totalMatchedCount}명 선택 · 이미지 {matchedImageCount.toLocaleString()}장</span>
          </h3>
          <div className="illust-actions">
            {onSelectNewMatched && existingMatchedCount > 0 && newMatchedCount > 0 && (
              <button type="button" className="button secondary small" disabled={disabled}
                onClick={onSelectNewMatched}>새 캐릭터만 선택 ({newMatchedCount}명)</button>
            )}
            <button type="button" className="button secondary small" disabled={disabled || selectedMatchedCount === totalMatchedCount}
              onClick={() => onToggleAllMatched(true)}>모두 선택</button>
            <button type="button" className="button secondary small" disabled={disabled || selectedMatchedCount === 0}
              onClick={() => onToggleAllMatched(false)}>모두 해제</button>
          </div>
        </div>
        <p className="field-help">선택한 캐릭터는 일반 캐릭터로 등록되어 매칭된 이미지, 프로필 구성(별칭·선택 기준·매칭 힌트)과 근거 로어북을 저장합니다. 외형 태그는 대표 이미지 선정 후 삽화 데이터 준비에서 로어북과 함께 추출됩니다. 직접 지정한 캐릭터는 이미지와 이름으로만 가져오며, 기존 외형 카드가 있는 캐릭터는 기존 카드를 유지합니다.</p>
        <div className="illust-lore-list">
          {visibleMatched.map(candidate => {
            const { name } = candidate;
            const assignedGroups = groupsByCharacter.get(name) || [];
            const imageCount = assignedGroups.reduce((sum, group) => sum + (activeCountByGroup.get(group.id) || 0), 0);
            const checked = selectedMatchedSet.has(name);
            const isExisting = registered.has(name.toLowerCase());
            return <div className="illust-lore-entry" key={name}>
              <div className="illust-lore-candidate-head">
                <label className="illust-check">
                  <input type="checkbox" disabled={disabled} checked={checked}
                    onChange={event => onToggleMatched(name, event.target.checked)} />
                  <strong>{name}</strong>
                </label>
                <div className="illust-actions">
                  <span className="badge">{isExisting ? "기존 캐릭터" : "새 일반 캐릭터"}</span>
                  {(candidate.profiles?.length || 0) > 1 && <span className="badge">프로필 {candidate.profiles!.length}개</span>}
                  <span className="badge">이미지 {imageCount.toLocaleString()}장</span>
                  <span className="field-help">로어북 {candidate.entry_indexes.length}개</span>
                </div>
              </div>
              {candidate.aliases.length > 0 && <p className="field-help">{candidate.aliases.join(" · ")}</p>}
              {candidate.description && <p className="illust-lore-text">{candidate.description}</p>}
              <LoreNpcNameTagEditor candidate={candidate} disabled={disabled} onChange={(nextTag, profileIndex) => onNameTagChange(name, nextTag, profileIndex)} />
              <LoreNpcCardDetails card={candidate.card} profiles={candidate.profiles} />
              <LazyDetails
                className="illust-lore-entry"
                summary={`배정된 이미지 묶음 ${assignedGroups.length}개 · ${imageCount.toLocaleString()}장`}
              >{() => (
                <div className="illust-form illust-lore-content">
                  {assignedGroups.map(group => renderGroupRow(group, name))}
                </div>
              )}</LazyDetails>
              <CharacterImportedLore entries={candidate.entry_indexes.map(index => loreEntries[index]).filter(Boolean)} />
            </div>;
          })}
          {visibleMatchedCustom.map(name => {
            const assignedGroups = groupsByCharacter.get(name) || [];
            const imageCount = assignedGroups.reduce((sum, group) => sum + (activeCountByGroup.get(group.id) || 0), 0);
            const checked = selectedMatchedSet.has(name);
            const isExisting = registered.has(name.toLowerCase());
            return <div className="illust-lore-entry" key={`custom:${name}`}>
              <div className="illust-lore-candidate-head">
                <label className="illust-check">
                  <input type="checkbox" disabled={disabled} checked={checked}
                    onChange={event => onToggleMatched(name, event.target.checked)} />
                  <strong>{name}</strong>
                </label>
                <div className="illust-actions">
                  <span className="badge">{isExisting ? "기존 캐릭터" : "직접 지정 · 새 캐릭터"}</span>
                  <span className="badge">이미지 {imageCount.toLocaleString()}장</span>
                </div>
              </div>
              <LazyDetails
                className="illust-lore-entry"
                summary={`배정된 이미지 묶음 ${assignedGroups.length}개 · ${imageCount.toLocaleString()}장`}
              >{() => (
                <div className="illust-form illust-lore-content">
                  {assignedGroups.map(group => renderGroupRow(group, name))}
                </div>
              )}</LazyDetails>
            </div>;
          })}
          {!visibleMatched.length && !visibleMatchedCustom.length && <p className="field-help">검색 결과와 일치하는 캐릭터가 없습니다.</p>}
        </div>
      </section>}

      {unmatchedGroups.length > 0 && <section className="illust-lore-connection-group" data-connected="false">
        <LazyDetails
          defaultOpen={totalMatchedCount === 0}
          forceOpen={totalMatchedCount === 0 || !!needle}
          summary={<>
            <strong>미분류 이미지 (가져오기 제외)</strong>{" "}
            <span className="badge">{unmatchedGroups.length}묶음 · {unmatchedFileCount.toLocaleString()}장</span>
          </>}
        >{() => (
          <div className="illust-form illust-lore-content">
            <p className="field-help">배경·아이콘·비인물 이미지이거나 로어북 인물에 매칭되지 않은 이미지입니다. 필요한 묶음만 기존 캐릭터에 배정하거나 직접 이름 지정으로 새 캐릭터로 가져올 수 있습니다.</p>
            <div className="illust-lore-list">
              {pagedUnmatched.map(group => renderGroupRow(group, ""))}
              {!visibleUnmatched.length && <p className="field-help">검색 결과와 일치하는 미분류 묶음이 없습니다.</p>}
            </div>
            {unmatchedPageCount > 1 && <div className="illust-actions">
              <button type="button" className="button secondary small" disabled={currentUnmatchedPage === 0}
                onClick={() => setUnmatchedPage(currentUnmatchedPage - 1)}>이전</button>
              <span className="field-help">총 {visibleUnmatched.length.toLocaleString()}묶음 · {currentUnmatchedPage + 1}/{unmatchedPageCount}페이지</span>
              <button type="button" className="button secondary small" disabled={currentUnmatchedPage >= unmatchedPageCount - 1}
                onClick={() => setUnmatchedPage(currentUnmatchedPage + 1)}>다음</button>
            </div>}
          </div>
        )}</LazyDetails>
      </section>}

      {imagelessCandidates.length > 0 && <section className="illust-lore-connection-group" data-connected="true">
        <div className="illust-lore-section-head">
          <h3>
            이미지 없는 인물 · 로어북 기반 NPC 생성
            <span className="badge">{selectedImagelessCount}명 생성 예정</span>
          </h3>
          {selectableImageless.length > 0 && <div className="illust-actions">
            <button type="button" className="button secondary small" disabled={disabled || selectedImagelessCount === selectableImageless.length}
              onClick={() => onToggleAllImageless(true)}>모두 선택</button>
            <button type="button" className="button secondary small" disabled={disabled || selectedImagelessCount === 0}
              onClick={() => onToggleAllImageless(false)}>모두 해제</button>
          </div>}
        </div>
        <p className="field-help">매칭된 이미지가 없는 인물입니다. 체크하면 기존 로어북 기반 NPC 생성과 동일하게 외형 카드로 프로필별 대표 이미지를 생성하고 수명을 잠급니다.</p>
        <div className="illust-lore-list">
          {visibleImageless.map(candidate => {
            const { name } = candidate;
            const status = npcResults.get(name) || (registered.has(name.toLowerCase()) ? "이미 등록됨" : "");
            return <div className="illust-lore-entry" key={name}>
              <label className="illust-check">
                <input type="checkbox" disabled={disabled || !!status} checked={!status && selectedImagelessSet.has(name)}
                  onChange={event => onToggleImageless(name, event.target.checked)} />
                <strong>{name}</strong>{(candidate.profiles?.length || 0) > 1 && <span className="badge">프로필 {candidate.profiles!.length}개</span>}{status && <span>{status}</span>}
              </label>
              {candidate.aliases.length > 0 && <p className="field-help">{candidate.aliases.join(" · ")}</p>}
              <p className="illust-lore-text">{candidate.description}</p>
              <LoreNpcNameTagEditor candidate={candidate} disabled={disabled || !!status} onChange={(nextTag, profileIndex) => onNameTagChange(name, nextTag, profileIndex)} />
              <LoreNpcCardDetails card={candidate.card} profiles={candidate.profiles} />
              {!status && npcErrors.has(name) && <IllustrationFeedback error={npcErrors.get(name)} />}
              <CharacterImportedLore entries={candidate.entry_indexes.map(index => loreEntries[index]).filter(Boolean)} />
            </div>;
          })}
          {!visibleImageless.length && <p className="field-help">검색 결과와 일치하는 이미지 없는 인물이 없습니다.</p>}
        </div>
      </section>}
    </div>
  </Panel>;
});
