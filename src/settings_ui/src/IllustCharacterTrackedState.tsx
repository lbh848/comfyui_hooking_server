import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, ArrowRight, RefreshCw, Save } from "lucide-react";
import { Badge, Toggle } from "./components";
import { IllustrationFeedback, IllustrationLoading } from "./IllustBackups";
import { TRACKED_STATE_SIDES, findTrackedCharacterState, illustrationText, latestTrackedTags } from "./IllustHistory";
import { query, useIllustrationAction, type IllustrationData } from "./illustration";
import { useBotApi, useBotResource } from "./BotApiScope";

export type CharacterTrackedSummary = {
  historyId: string;
  historyTitle: string;
  updatedAt: number;
  profileId: string;
  profileLabel: string;
  outfit: string;
  hair: string;
  timePlace: string;
};

function formatTime(value: number) {
  return value ? new Date(value * 1000).toLocaleString("ko-KR") : "—";
}

function formatTimePlace(value: IllustrationData | null | undefined): string {
  if (!value || typeof value !== "object") return "";
  return [value.time, value.place, value.lighting]
    .map(item => String(item || "").trim())
    .filter(item => item && item.toLowerCase() !== "unknown")
    .join(" · ");
}

export function summarizeCharacterTrackedState(
  histories: IllustrationData[] | null | undefined,
  characterName: string,
  profiles: IllustrationData[] | null | undefined,
): CharacterTrackedSummary | null {
  if (!Array.isArray(histories) || !histories.length) return null;
  for (const history of histories) {
    const match = findTrackedCharacterState(history.characters, characterName)
      || findTrackedCharacterState(history.state_before, characterName);
    if (!match) continue;
    const state = match.state;
    const tags = latestTrackedTags(state);
    const profileId = String(state.active_visual_profile_id || "").trim();
    const matchedProfile = (profiles || []).find((item: IllustrationData) => item.id === profileId);
    const profileLabel = matchedProfile?.label || profileId || "미지정";
    return {
      historyId: String(history.history_id || ""),
      historyTitle: String(history.title || history.history_id || ""),
      updatedAt: Number(history.updated_at || 0),
      profileId,
      profileLabel,
      outfit: tags.outfit,
      hair: tags.hair,
      timePlace: formatTimePlace(state.time_place),
    };
  }
  return null;
}

type EditableSide = {
  profileId: string;
  profileState: string;
  outfit: string;
  hair: string;
  rawText: string;
  isJson: boolean;
  present: boolean;
};

function toEditableSide(tracked: IllustrationData | null | undefined): EditableSide {
  if (!tracked || typeof tracked !== "object") {
    return { profileId: "", profileState: "", outfit: "", hair: "", rawText: "", isJson: true, present: false };
  }
  const tags = latestTrackedTags(tracked);
  return {
    profileId: String(tracked.active_visual_profile_id || ""),
    profileState: String(tracked.active_visual_profile_state || ""),
    outfit: tags.outfit,
    hair: tags.hair,
    rawText: tags.isJson ? "" : illustrationText(tags.raw),
    isJson: tags.isJson,
    present: true,
  };
}

function areSidesEqual(a: EditableSide, b: EditableSide): boolean {
  return a.present === b.present
    && a.profileId === b.profileId
    && a.isJson === b.isJson
    && (a.isJson
      ? a.outfit.trim() === b.outfit.trim() && a.hair.trim() === b.hair.trim()
      : a.rawText.trim() === b.rawText.trim());
}

function applyEditableSide(original: IllustrationData | null | undefined, characterName: string, draft: EditableSide): IllustrationData {
  const base: IllustrationData = { canonical_name: characterName, ...(original || {}) };
  base.active_visual_profile_id = draft.profileId;
  base.active_visual_profile_state = draft.profileState;
  const serialized = draft.isJson
    ? JSON.stringify({ outfit: draft.outfit.trim(), hair: draft.hair.trim() })
    : draft.rawText;
  const hasAnyTag = draft.isJson
    ? !!(draft.outfit.trim() || draft.hair.trim() || original?.call1_status || original?.call1_status_history?.length)
    : !!(draft.rawText.trim() || original?.call1_status || original?.call1_status_history?.length);
  if (hasAnyTag) {
    base.call1_status = serialized;
    // Keep one clean current checkpoint so stale tags in earlier entries cannot resurface.
    base.call1_status_history = [serialized];
  } else {
    delete base.call1_status;
    delete base.call1_status_history;
  }
  return base;
}

export function IllustCharacterTrackedState({
  botName,
  characterName,
  profiles,
  histories: suppliedHistories,
  loading: suppliedLoading = false,
  error: suppliedError = "",
  onReload,
  onSaved,
}: {
  botName: string;
  characterName: string;
  profiles: IllustrationData[];
  histories?: IllustrationData[];
  loading?: boolean;
  error?: string;
  onReload?: () => void;
  onSaved?: (history: IllustrationData) => void;
}) {
  const api = useBotApi();
  const shouldFetchOwn = suppliedHistories === undefined && api.scope !== "emotion" && !!botName;
  const ownResource = useBotResource(shouldFetchOwn ? `illustration_context/chat-histories/by-bot?${query({ bot_name: botName })}` : null, true);
  const allHistories: IllustrationData[] = suppliedHistories ?? ownResource.data?.histories ?? [];
  const loading = suppliedHistories === undefined ? (!ownResource.data && !ownResource.error) : suppliedLoading;
  const error = suppliedHistories === undefined ? ownResource.error : suppliedError;
  const reload = onReload || ownResource.reload;

  const matchingHistories = useMemo(() => {
    return allHistories.filter(
      history => !!findTrackedCharacterState(history.characters, characterName) || !!findTrackedCharacterState(history.state_before, characterName),
    );
  }, [allHistories, characterName]);

  const [selectedHistoryId, setSelectedHistoryId] = useState("");
  const activeHistory = useMemo(() => {
    if (!matchingHistories.length) return null;
    return matchingHistories.find(item => item.history_id === selectedHistoryId) || matchingHistories[0];
  }, [matchingHistories, selectedHistoryId]);

  const originalCurrent = useMemo(
    () => findTrackedCharacterState(activeHistory?.characters, characterName)?.state || null,
    [activeHistory, characterName],
  );
  const originalBefore = useMemo(
    () => findTrackedCharacterState(activeHistory?.state_before, characterName)?.state || null,
    [activeHistory, characterName],
  );

  const initialPair = useMemo(() => ({
    current: toEditableSide(originalCurrent),
    before: toEditableSide(originalBefore),
  }), [originalCurrent, originalBefore]);

  const [draft, setDraft] = useState(initialPair);
  const [baseSnapshot, setBaseSnapshot] = useState(() => JSON.stringify(initialPair));
  const [syncBoth, setSyncBoth] = useState(() => areSidesEqual(initialPair.current, initialPair.before));
  const saveAction = useIllustrationAction();

  useEffect(() => {
    setDraft(initialPair);
    setBaseSnapshot(JSON.stringify(initialPair));
    setSyncBoth(areSidesEqual(initialPair.current, initialPair.before));
  }, [activeHistory?.history_id, activeHistory?.revision, initialPair]);

  const dirty = !!activeHistory && JSON.stringify(draft) !== baseSnapshot;
  const sidesMatch = areSidesEqual(draft.current, draft.before);
  const activeProfile = profiles.find(item => item.id === draft.current.profileId);
  const timePlaceText = formatTimePlace(originalCurrent?.time_place || originalBefore?.time_place);

  function patchSide(sideKey: "current" | "before", patch: Partial<EditableSide>) {
    setDraft(prev => {
      const nextPrimary = { ...prev[sideKey], ...patch, present: true };
      if (!syncBoth) {
        return { ...prev, [sideKey]: nextPrimary };
      }
      const otherKey = sideKey === "current" ? "before" : "current";
      const canMirrorContent = prev.current.isJson === prev.before.isJson;
      const mirrorPatch: Partial<EditableSide> = canMirrorContent
        ? patch
        : {
            ...(patch.profileId !== undefined ? { profileId: patch.profileId } : {}),
            ...(patch.profileState !== undefined ? { profileState: patch.profileState } : {}),
          };
      if (!Object.keys(mirrorPatch).length) {
        return { ...prev, [sideKey]: nextPrimary };
      }
      return {
        ...prev,
        [sideKey]: nextPrimary,
        [otherKey]: { ...prev[otherKey], ...mirrorPatch, present: true },
      };
    });
  }

  async function saveTrackedState() {
    if (!activeHistory) return;
    await saveAction.run(async () => {
      const currentChanged = JSON.stringify(draft.current) !== JSON.stringify(initialPair.current);
      const beforeChanged = JSON.stringify(draft.before) !== JSON.stringify(initialPair.before);
      const nextCurrent = draft.current.present || currentChanged
        ? applyEditableSide(originalCurrent, characterName, draft.current)
        : undefined;
      const nextBefore = draft.before.present || beforeChanged
        ? applyEditableSide(originalBefore, characterName, draft.before)
        : undefined;
      const result = await api.request("illustration_context/chat-histories/by-bot", {
        history_id: activeHistory.history_id,
        character: characterName,
        ...(nextCurrent !== undefined ? { character_state: nextCurrent } : {}),
        ...(nextBefore !== undefined ? { state_before: nextBefore } : {}),
      });
      if (result.history) {
        onSaved?.(result.history);
      }
      if (shouldFetchOwn) ownResource.reload();
      else onReload?.();
    }, "최근 추적 상태를 저장했습니다.");
  }

  function renderSideEditor(sideKey: "current" | "before") {
    const side = draft[sideKey];
    const meta = sideKey === "current" ? TRACKED_STATE_SIDES.characters : TRACKED_STATE_SIDES.state_before;
    const matched = profiles.find(item => item.id === side.profileId);
    const copyDisabled = saveAction.busy || sidesMatch || (sideKey === "before" && !draft.before.present) || (sideKey === "current" && !draft.current.present);
    return <section className={`illust-tracked-side${syncBoth ? " is-synced" : ""}`} aria-label={`${characterName} ${meta.label}`}>
      <header className="illust-tracked-side-head">
        <div>
          <h4>{meta.label}</h4>
          <p className="field-help">{meta.shortHelp}</p>
        </div>
        {sideKey === "current" ? (
          <button
            type="button"
            className="button secondary small"
            disabled={copyDisabled}
            title="다음 대화 저장 상태를 리롤·현재 장면 재생성 시작 상태로 복사합니다."
            onClick={() => setDraft(prev => ({ ...prev, before: { ...prev.current, present: true } }))}
          >리롤로 복사<ArrowRight size={13} /></button>
        ) : (
          <button
            type="button"
            className="button secondary small"
            disabled={copyDisabled}
            title="리롤·현재 장면 재생성 시작 상태를 다음 대화 저장 상태로 복사합니다."
            onClick={() => setDraft(prev => ({ ...prev, current: { ...prev.before, present: true } }))}
          ><ArrowLeft size={13} />다음 대화로 복사</button>
        )}
      </header>
      {sideKey === "before" && !side.present && (
        <p className="field-help illust-tracked-empty-note">이 턴 시작 전 저장 기록이 없습니다. 비워 두면 첫 등장으로 처리되며, 직접 입력하거나 복사해 지정할 수 있습니다.</p>
      )}
      <label className="field">적용 프로필 카드
        <select aria-label={`${characterName} ${meta.label} 적용 프로필 카드`} value={side.profileId} onChange={event => patchSide(sideKey, { profileId: event.target.value, profileState: "" })}>
          <option value="">대화와 설정으로 판단</option>
          {profiles.map(item => <option key={item.id} value={item.id}>{item.label} · {item.id}</option>)}
          {side.profileId && !matched && <option value={side.profileId}>{side.profileId} · 저장된 카드</option>}
        </select>
      </label>
      {side.isJson ? <div className="illust-tracked-tag-fields">
        <label className="field">복장<textarea rows={2} aria-label={`${characterName} ${meta.label} 복장`} value={side.outfit} placeholder="추적된 복장 태그 없음" onChange={event => patchSide(sideKey, { outfit: event.target.value })} /></label>
        <label className="field">머리<textarea rows={2} aria-label={`${characterName} ${meta.label} 머리`} value={side.hair} placeholder="추적된 머리 태그 없음" onChange={event => patchSide(sideKey, { hair: event.target.value })} /></label>
      </div> : <label className="field">저장된 상태 원문<textarea rows={3} value={side.rawText} onChange={event => patchSide(sideKey, { rawText: event.target.value })} /></label>}
    </section>;
  }

  return <section className="illust-character-section illust-tracked-state-section" aria-label={`${characterName} 최근 추적 상태`}>
    <div className="illust-tracked-state-header">
      <div className="illust-actions">
        <h3>최근 추적 상태</h3>
        {activeHistory ? <>
          <Badge tone="lavender">{activeProfile?.label || draft.current.profileId || "프로필 미지정"}</Badge>
          <Badge tone={sidesMatch ? "green" : "neutral"}>{sidesMatch ? "다음 대화·리롤 동일" : "다음 대화·리롤 다름"}</Badge>
          <span className="field-help">{formatTime(Number(activeHistory.updated_at || 0))}</span>
        </> : !loading && <Badge>기록 없음</Badge>}
        {dirty && <Badge tone="rose">저장하지 않은 변경</Badge>}
      </div>
      <div className="illust-actions">
        {matchingHistories.length > 1 && <label className="illust-tracked-history-select">
          <span className="sr-only">채팅 히스토리 선택</span>
          <select value={activeHistory?.history_id || ""} disabled={saveAction.busy} onChange={event => setSelectedHistoryId(event.target.value)}>
            {matchingHistories.map(item => <option key={item.history_id} value={item.history_id}>{(item.title || item.history_id).slice(0, 36)} · {formatTime(Number(item.updated_at || 0))}</option>)}
          </select>
        </label>}
        <button type="button" className="button secondary small" disabled={saveAction.busy} onClick={() => reload()}><RefreshCw size={13} />새로고침</button>
      </div>
    </div>
    {loading ? <IllustrationLoading error={error} retry={reload} /> : error ? <IllustrationFeedback error={error} /> : !activeHistory ? (
      <p className="field-help">최근 채팅 히스토리에서 이 캐릭터가 추적된 기록이 없습니다. 삽화를 생성하면 최근 프로필·복장·머리 상태가 여기에 표시됩니다.</p>
    ) : <fieldset className="illust-form illust-tracked-editor" disabled={saveAction.busy}>
      <div className="illust-tracked-meta">
        <span className="illust-tracked-chat-title" title={activeHistory.title || activeHistory.history_id}>채팅: {activeHistory.title || activeHistory.history_id}</span>
        {timePlaceText && <span className="illust-tracked-time-place" title={timePlaceText}>시간·장소: {timePlaceText}</span>}
      </div>
      <div className="illust-tracked-sides">
        {renderSideEditor("current")}
        {renderSideEditor("before")}
      </div>
      <div className="illust-tracked-actions">
        <label className="illust-tracked-sync-toggle" title="켜면 한쪽에서 수정한 프로필·복장·머리가 양쪽에 동시에 반영됩니다.">
          <Toggle
            checked={syncBoth}
            onChange={setSyncBoth}
            label="다음 대화·리롤 함께 수정"
            disabled={saveAction.busy}
          />
          <span>다음 대화·리롤 함께 수정</span>
        </label>
        <div className="illust-actions">
          {dirty && <button type="button" className="button secondary small" disabled={saveAction.busy} onClick={() => {
            setDraft(initialPair);
            setSyncBoth(areSidesEqual(initialPair.current, initialPair.before));
            saveAction.clearError();
          }}>되돌리기</button>}
          <button type="button" className="button primary small" disabled={!dirty || saveAction.busy} onClick={() => void saveTrackedState()}><Save size={13} />{saveAction.busy ? "저장 중…" : "추적 상태 저장"}</button>
        </div>
      </div>
      <IllustrationFeedback {...saveAction} />
    </fieldset>}
  </section>;
}
