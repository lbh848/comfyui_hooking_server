import { useEffect, useRef, useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import "../../frontend/static/bot_visual_guide.js";
import { Badge, Empty } from "./components";
import { IllustrationFeedback, IllustrationLoading } from "./IllustBackups";
import { enc, useIllustrationAction, type IllustrationData } from "./illustration";
import { useBotApi, useBotResource } from "./BotApiScope";
import { useWorkSession } from "./illustrationWorkSession";

type SplitMode = "variants" | "outfits";

type ProfileProposal = {
  existing_id: string | null;
  label: string;
  gender_tag: string;
  aliases: string[];
  image_match_hints: string[];
  selection_guide: string;
  evidence: string;
};

type CharacterSplitSuggestion = {
  character: string;
  profiles: ProfileProposal[];
  confidence: "high" | "medium" | "low";
  folder_group_count: number;
  image_count: number;
};

type SplitCharacterRow = {
  character: string;
  currentCount: number;
  primaryGenderTag: string;
  selected: boolean;
  isGenerated: boolean;
  suggestion: CharacterSplitSuggestion | null;
};

const SPLIT_PHASE = "visual_profile_split";
const MAX_VISUAL_CARDS = 20;

const parseCommaList = (value: string) => value.split(/,\s*/);

export function IllustProfileSplit({
  botName,
  instructionLength,
  instructionDirty,
  readOnly,
  beforeGenerate,
  onApplied,
  onBusyChange,
  onDirtyChange,
}: {
  botName: string;
  instructionLength: number;
  instructionDirty: boolean;
  readOnly: boolean;
  beforeGenerate: () => Promise<void>;
  onApplied: () => void;
  onBusyChange: (busy: boolean) => void;
  onDirtyChange: (dirty: boolean) => void;
}) {
  const api = useBotApi();
  const resource = useBotResource(`illustration/extra?bot_name=${enc(botName)}`);
  const [saved, setSaved] = useWorkSession<{
    suggestions: Record<string, CharacterSplitSuggestion>;
    selectedNames: string[];
    targetNames: string[];
    requestId: string;
    itemId: string;
    search: string;
    splitMode: SplitMode;
    removeUnlisted: boolean;
    message: string;
    error: string;
  }>(`${api.scope}:profile-split:${botName}`, {
    suggestions: {},
    selectedNames: [],
    targetNames: [],
    requestId: "",
    itemId: "",
    search: "",
    splitMode: "outfits",
    removeUnlisted: false,
    message: "",
    error: "",
  });
  const [rows, setRows] = useState<SplitCharacterRow[]>([]);
  const [targetNames, setTargetNames] = useState<string[]>(saved.targetNames);
  const [search, setSearch] = useState(saved.search);
  const [splitMode, setSplitMode] = useState<SplitMode>(saved.splitMode);
  const [removeUnlisted, setRemoveUnlisted] = useState<boolean>(saved.removeUnlisted);
  const [language, setLanguage] = useState(() => {
    try { return localStorage.getItem("visualGuideOutputLanguage") === "ko" ? "ko" : "en"; }
    catch { return "en"; }
  });
  const [requestId, setRequestId] = useState(saved.requestId);
  const generating = !!requestId;
  const [progress, setProgress] = useState<IllustrationData | null>(null);
  const [itemId, setItemId] = useState(saved.itemId);
  const [cancelRequested, setCancelRequested] = useState(false);
  const [error, setError] = useState(saved.error);
  const [message, setMessage] = useState(saved.message);
  const savedSuggestionsRef = useRef<Record<string, CharacterSplitSuggestion>>(saved.suggestions);
  const savedSelectedRef = useRef<string[]>(saved.selectedNames);
  const initializedRef = useRef(false);
  const submitting = useRef(false);
  const submitError = useRef("");
  const controller = useRef<AbortController | null>(null);
  const applyAction = useIllustrationAction();
  const cancelAction = useIllustrationAction();
  const busy = generating || applyAction.busy;

  const selected = rows.filter(row => row.selected);
  const ready = selected.filter(row => row.suggestion && row.suggestion.profiles.length > 0);
  const needle = search.trim().toLocaleLowerCase();
  const visible = rows.filter(row => {
    if (!needle) return true;
    if (row.character.toLocaleLowerCase().includes(needle)) return true;
    return !!row.suggestion?.profiles.some(profile =>
      profile.label.toLocaleLowerCase().includes(needle)
      || profile.aliases.some(alias => alias.toLocaleLowerCase().includes(needle))
      || profile.image_match_hints.some(hint => hint.toLocaleLowerCase().includes(needle)));
  });
  const sortedVisible = [...visible].sort((left, right) => Number(left.isGenerated) - Number(right.isGenerated));

  useEffect(() => {
    if (!resource.data) return;
    const entries = Object.entries((resource.data.characters || {}) as Record<string, IllustrationData>);
    setRows(current => {
      const currentByName = new Map(current.map(row => [row.character, row]));
      const hasSavedSelection = savedSelectedRef.current.length > 0;
      const savedSelectedSet = new Set(savedSelectedRef.current);
      return entries.map(([key, value]) => {
        const name = String(value.name || key);
        const profiles = Array.isArray(value.profiles) ? value.profiles : [];
        const previous = currentByName.get(name);
        const restoredSuggestion = !initializedRef.current ? savedSuggestionsRef.current[name] || null : null;
        return {
          character: name,
          currentCount: Math.max(1, profiles.length),
          primaryGenderTag: String(profiles[0]?.render_overrides?.gender_tag || "1girl"),
          selected: previous
            ? previous.selected
            : !initializedRef.current && hasSavedSelection
              ? savedSelectedSet.has(name)
              : profiles.length <= 1,
          isGenerated: value.npc_generated === true,
          suggestion: previous ? previous.suggestion : restoredSuggestion,
        };
      });
    });
    initializedRef.current = true;
  }, [resource.data]);

  useEffect(() => {
    const suggestions: Record<string, CharacterSplitSuggestion> = {};
    const selectedNames: string[] = [];
    for (const row of rows) {
      if (row.suggestion) suggestions[row.character] = row.suggestion;
      if (row.selected) selectedNames.push(row.character);
    }
    setSaved({
      suggestions,
      selectedNames,
      targetNames,
      requestId,
      itemId,
      search,
      splitMode,
      removeUnlisted,
      message,
      error,
    });
  }, [rows, targetNames, requestId, itemId, search, splitMode, removeUnlisted, message, error, setSaved]);

  useEffect(() => { onBusyChange(busy); }, [busy, onBusyChange]);
  useEffect(() => { onDirtyChange(rows.some(row => !!row.suggestion)); }, [rows, onDirtyChange]);
  useEffect(() => () => onDirtyChange(false), [onDirtyChange]);
  useEffect(() => () => { controller.current?.abort(); onBusyChange(false); }, [onBusyChange]);

  useEffect(() => {
    if (!requestId || !resource.data) return;
    const polling = new AbortController();
    let timer: number;
    let revision = -1;
    let missing = 0;
    let finished = false;

    function mergeSuggestions(incoming: CharacterSplitSuggestion[]) {
      if (!incoming.length) return;
      const byName = new Map(incoming.map(item => [item.character.toLocaleLowerCase(), item]));
      setRows(current => current.map(row => {
        const hit = byName.get(row.character.toLocaleLowerCase());
        return hit ? { ...row, suggestion: hit } : row;
      }));
    }

    function receive(nextItemId: string, detail: IllustrationData) {
      if (finished || detail.phase !== SPLIT_PHASE || detail.request_id !== requestId || detail.bot_name !== botName) return;
      const nextRevision = Number(detail.revision || 0);
      if (nextRevision < revision) return;
      setItemId(nextItemId);
      setProgress(detail);
      if (detail.cancel_requested || detail.stage === "cancelling") setCancelRequested(true);
      if (nextRevision !== revision && Array.isArray(detail.suggestions)) {
        mergeSuggestions(detail.suggestions as CharacterSplitSuggestion[]);
      }
      revision = nextRevision;
    }

    const onProgress = (event: Event) => {
      const value = (event as CustomEvent<IllustrationData>).detail;
      if (value.item_type === "visual_profile_guide" && value.detail?.phase === SPLIT_PHASE) {
        receive(value.item_id, value.detail || {});
      }
    };

    const onStatus = (event: Event) => {
      receiveStatus((event as CustomEvent<IllustrationData>).detail);
    };

    function receiveStatus(value: IllustrationData) {
      if (finished || polling.signal.aborted) return false;
      const item = (value.items || []).find((entry: IllustrationData) =>
        entry.type === "visual_profile_guide"
        && entry.params?.phase === SPLIT_PHASE
        && entry.params?.request_id === requestId
        && entry.params?.bot_name === botName);
      if (!item) return false;
      missing = 0;
      if (submitError.current) { submitError.current = ""; setError(""); }
      receive(item.id, { ...item.progress_detail, phase: SPLIT_PHASE, request_id: requestId, bot_name: botName });
      if (["completed", "failed", "cancelled"].includes(item.status)) {
        finished = true;
        const suggestions = (item.result?.suggestions || item.progress_detail?.suggestions || []) as CharacterSplitSuggestion[];
        const failures = (item.result?.failures || item.progress_detail?.failures || []) as IllustrationData[];
        mergeSuggestions(suggestions);
        setError(
          failures.length
            ? failures.map(failure => `${failure.character}: ${failure.error}`).join("\n")
            : item.status === "failed"
              ? item.error || "프로필 분리 분석에 실패했습니다."
              : "",
        );
        setMessage(
          item.status === "failed"
            ? "완료된 제안은 검토 후 적용할 수 있습니다."
            : item.status === "cancelled"
              ? `프로필 분리 분석을 중단했습니다. 완료된 제안 ${suggestions.length}명을 검토할 수 있습니다.`
              : failures.length
                ? `제안 ${suggestions.length}명 생성 · 실패 ${failures.length}명. 완료된 제안은 검토 후 적용할 수 있습니다.`
                : `제안 ${suggestions.length}명을 생성했습니다. 내용을 검토한 뒤 적용하세요.`,
        );
        setRequestId(""); setItemId(""); setProgress(null); setCancelRequested(false);
      }
      return true;
    }

    async function poll() {
      try {
        const state = await api.request("queue/status", undefined, polling.signal);
        if (polling.signal.aborted) return;
        if (!receiveStatus(state) && !submitting.current && !finished && ++missing >= 5) {
          finished = true;
          setError(submitError.current || "진행 중이던 프로필 분리 분석 작업을 찾을 수 없습니다. 다시 실행하세요.");
          setRequestId(""); setItemId(""); setProgress(null); setCancelRequested(false);
        }
      } catch (pollError) {
        if (!polling.signal.aborted) {
          setError(submitError.current || `작업 상태 연결 실패: ${(pollError as Error).message}`);
        }
      } finally {
        if (!polling.signal.aborted && !finished) timer = window.setTimeout(poll, 1500);
      }
    }

    window.addEventListener("illustration-queue-progress", onProgress);
    window.addEventListener("illustration-queue-status", onStatus);
    void poll();
    return () => {
      polling.abort();
      clearTimeout(timer);
      window.removeEventListener("illustration-queue-progress", onProgress);
      window.removeEventListener("illustration-queue-status", onStatus);
    };
  }, [api, botName, requestId, resource.data]);

  function selectCharacters(mode: "all" | "none" | "single") {
    if (readOnly || busy) return;
    const visibleNames = new Set(visible.map(row => row.character));
    setRows(current => current.map(row => visibleNames.has(row.character)
      ? { ...row, selected: mode === "all" || (mode === "single" && row.currentCount <= 1) }
      : row));
  }

  function updateProfile(character: string, profileIndex: number, changes: Partial<ProfileProposal>) {
    if (readOnly || busy) return;
    setRows(current => current.map(row => {
      if (row.character !== character || !row.suggestion) return row;
      const nextProfiles = row.suggestion.profiles.map((profile, index) =>
        index === profileIndex ? { ...profile, ...changes } : profile);
      return { ...row, suggestion: { ...row.suggestion, profiles: nextProfiles } };
    }));
  }

  function addProfile(character: string) {
    if (readOnly || busy) return;
    setRows(current => current.map(row => {
      if (row.character !== character || !row.suggestion || row.suggestion.profiles.length >= MAX_VISUAL_CARDS) return row;
      const nextIndex = row.suggestion.profiles.length + 1;
      return {
        ...row,
        suggestion: {
          ...row.suggestion,
          profiles: [
            ...row.suggestion.profiles,
            {
              existing_id: null,
              label: `카드 ${nextIndex}`,
              gender_tag: row.suggestion.profiles[0]?.gender_tag || row.primaryGenderTag || "1girl",
              aliases: [],
              image_match_hints: [],
              selection_guide: "",
              evidence: "직접 추가한 프로필",
            },
          ],
        },
      };
    }));
  }

  function removeProfile(character: string, profileIndex: number) {
    if (readOnly || busy || profileIndex <= 0) return;
    setRows(current => current.map(row => {
      if (row.character !== character || !row.suggestion) return row;
      return {
        ...row,
        suggestion: {
          ...row.suggestion,
          profiles: row.suggestion.profiles.filter((_, index) => index !== profileIndex),
        },
      };
    }));
  }

  async function generate() {
    if (readOnly || busy || !selected.length) return;
    const nextRequestId = crypto.randomUUID();
    const submission = new AbortController();
    controller.current = submission;
    submitting.current = true;
    const names = selected.map(row => row.character);
    const nameSet = new Set(names);
    setTargetNames(names);
    setRows(current => current.map(row => nameSet.has(row.character) ? { ...row, suggestion: null } : row));
    setRequestId(nextRequestId);
    setError("");
    setMessage("");
    setItemId("");
    setCancelRequested(false);
    setProgress(null);
    submitError.current = "";
    let sent = false;
    try {
      await beforeGenerate();
      if (submission.signal.aborted) return;
      sent = true;
      const result = await api.request("bot_mode/character_cards/suggest_profile_split", {
        bot_name: botName,
        characters: names,
        split_mode: splitMode,
        output_language: language,
        request_id: nextRequestId,
        background: true,
      }, submission.signal);
      if (!submission.signal.aborted && result.item_id) setItemId(result.item_id);
    } catch (generateError) {
      if (!submission.signal.aborted) {
        const text = (generateError as Error).message;
        submitError.current = text;
        setError(text);
        if (!sent || (generateError as Error & { status?: number }).status) setRequestId("");
      }
    } finally {
      submitting.current = false;
    }
  }

  function apply() {
    if (readOnly || busy || !ready.length) return;
    for (const row of ready) {
      const emptyGuide = row.suggestion!.profiles.find(profile => !profile.selection_guide.trim());
      if (emptyGuide) {
        setError(`${row.character} · ${emptyGuide.label || "프로필"}의 자연어 선택 기준을 입력하세요.`);
        return;
      }
    }
    setError("");
    void applyAction.run(async () => {
      const items = ready.map(row => ({
        character: row.character,
        remove_unlisted: removeUnlisted,
        profiles: row.suggestion!.profiles.map((profile, index) => ({
          existing_id: index === 0 ? profile.existing_id : profile.existing_id || null,
          label: profile.label.trim() || `카드 ${index + 1}`,
          gender_tag: profile.gender_tag || row.primaryGenderTag || "1girl",
          aliases: profile.aliases.map(alias => alias.trim()).filter(Boolean),
          image_match_hints: profile.image_match_hints.map(hint => hint.trim()).filter(Boolean),
          selection_guide: profile.selection_guide.trim(),
          evidence: profile.evidence,
        })),
      }));
      const result = await api.request("bot_mode/character_cards/apply_profile_split", {
        bot_name: botName,
        items,
      });
      const appliedSet = new Set<string>(result.applied_characters || items.map(item => item.character));
      setRows(current => current.map(row => appliedSet.has(row.character) ? { ...row, suggestion: null } : row));
      setMessage(
        `프로필 구성을 적용했습니다. 캐릭터 ${appliedSet.size}명 · 유지/갱신 ${result.updated_profiles || 0}개 · 추가 ${result.added_profiles || 0}개${result.removed_profiles ? ` · 정리 ${result.removed_profiles}개` : ""}`,
      );
      resource.reload();
      onApplied();
    });
  }

  const progressText = cancelRequested
    ? "중단 요청 중…"
    : !progress
      ? "LLM 큐 등록 중…"
      : progress.total
        ? `프로필 분리 분석 ${progress.completed || 0}/${progress.total} · ${progress.character || ""}`
        : "LLM 큐 대기 중…";

  return <>
    <div className="illust-form illust-visual-guide-content">
      <p className="field-help">
        {instructionDirty
          ? `현재 입력한 출력 지침 ${instructionLength.toLocaleString()}자를 저장한 뒤, 연결된 로어북과 캐릭터 폴더 파일명 구조를 함께 분석해 프로필을 분리합니다.`
          : instructionLength > 0
            ? `저장된 출력 지침 ${instructionLength.toLocaleString()}자, 연결된 로어북, 캐릭터 폴더 파일명 구조를 함께 분석해 프로필을 분리합니다.`
            : "출력 지침이 비어 있어도 연결된 로어북과 캐릭터 폴더 파일명 구조가 있으면 프로필을 분리할 수 있습니다."}
      </p>
      <p className="field-help">적용 시 기존 프로필의 대표 이미지·태그·로라는 유지되며, 대표 이미지 일괄 설정에서 분리된 프로필별로 대표 이미지를 배정합니다.</p>
      {!resource.data ? <IllustrationLoading error={resource.error} retry={resource.reload} /> : !rows.length ? (
        <Empty title="분석할 캐릭터가 없습니다">캐릭터 추가에서 캐릭터와 이미지를 먼저 등록하세요.</Empty>
      ) : <>
        <div className="illust-inline-form illust-visual-guide-toolbar">
          <label className="field">캐릭터·프로필 검색<input type="search" value={search} onChange={event => setSearch(event.target.value)} /></label>
          <label className="field illust-profile-split-mode">분리 기준
            <select value={splitMode} disabled={readOnly || busy} onChange={event => setSplitMode(event.target.value as SplitMode)}>
              <option value="outfits">반복 감정 복장·상태 포함</option>
              <option value="variants">변형·연령·상태만</option>
            </select>
          </label>
          <label className="field">작성 언어
            <select value={language} disabled={readOnly || busy} onChange={event => {
              setLanguage(event.target.value);
              try { localStorage.setItem("visualGuideOutputLanguage", event.target.value); } catch { /* Ignore storage errors. */ }
            }}>
              <option value="ko">한국어</option>
              <option value="en">English</option>
            </select>
          </label>
        </div>
        <div className="illust-actions illust-visual-guide-run-toolbar">
          <span className="illust-visual-guide-selection-summary" role="status">
            <strong>선택 {selected.length}명</strong>
            <span>전체 {rows.length}명 · 적용 가능 {ready.length}명</span>
          </span>
          <fieldset className="illust-actions illust-visual-guide-selection" disabled={readOnly || busy}>
            <button type="button" className="button secondary" onClick={() => selectCharacters("single")}>단일 프로필만 선택</button>
            <button type="button" className="button secondary" onClick={() => selectCharacters("all")}>전체 선택</button>
            <button type="button" className="button secondary" onClick={() => selectCharacters("none")}>전체 해제</button>
          </fieldset>
          <div className="illust-visual-guide-generate">
            <button type="button" className="button primary" disabled={readOnly || busy || !selected.length} onClick={() => void generate()}>
              선택 {selected.length}명 프로필 분리 분석
            </button>
          </div>
          {generating && (
            <button
              type="button"
              className="button danger"
              disabled={!itemId || cancelRequested || cancelAction.busy}
              onClick={() => void cancelAction.run(async () => {
                await api.request("bot_mode/character_cards/suggest_metadata/cancel", { item_id: itemId });
                setCancelRequested(true);
              }, "중단을 요청했습니다.")}
            >
              중단
            </button>
          )}
        </div>
        {generating && <p className="field-help" role="status">{progressText}</p>}
        <IllustrationFeedback error={error || applyAction.error || cancelAction.error} message={message} />
        <div className="illust-form illust-visual-guide-list" role="region" aria-label="프로필 분리 분석 결과" tabIndex={0}>
          {!sortedVisible.length ? <Empty title="검색된 캐릭터가 없습니다">검색어를 바꿔보세요.</Empty> : sortedVisible.flatMap((row, index, list) => {
            const pending = generating && targetNames.includes(row.character) && !row.suggestion;
            const addedCount = row.suggestion ? row.suggestion.profiles.filter((profile, profileIndex) => profileIndex > 0 && !profile.existing_id).length : 0;
            const divider = row.isGenerated && index > 0 && !list[index - 1].isGenerated
              ? <div key={`divider:${row.character}`} className="illust-character-group-divider" role="separator" aria-label="생성된 캐릭터 구분선"><span>생성된 캐릭터</span></div>
              : null;
            return [divider, (
              <details
                key={row.character}
                className="illust-rep-batch-character illust-visual-guide-character"
                data-status={pending ? "pending" : row.suggestion ? "ready" : "missing"}
                data-selection={row.selected ? "all" : "none"}
                open={!!row.suggestion}
              >
                <summary>
                  <label className="illust-visual-guide-group-select" onClick={event => event.stopPropagation()} onKeyDown={event => event.stopPropagation()}>
                    <input
                      type="checkbox"
                      aria-label={`${row.character} 선택`}
                      checked={row.selected}
                      disabled={readOnly || busy}
                      onChange={event => setRows(current => current.map(item => item.character === row.character ? { ...item, selected: event.target.checked } : item))}
                    />
                  </label>
                  <strong>{row.character}</strong>
                  <Badge tone="neutral">현재 {row.currentCount}개</Badge>
                  {row.suggestion && (
                    <>
                      <Badge tone="green">제안 {row.suggestion.profiles.length}개{addedCount ? ` (+${addedCount} 추가)` : ""}</Badge>
                      <Badge tone={row.suggestion.confidence === "low" ? "rose" : "neutral"}>
                        신뢰도 {({ high: "높음", medium: "보통", low: "낮음" } as Record<string, string>)[row.suggestion.confidence]}
                      </Badge>
                    </>
                  )}
                  <span className="illust-visual-guide-status">
                    {pending ? "분석 대기·진행 중" : row.suggestion ? "제안 준비됨" : "미분석"}
                  </span>
                </summary>
                <div className="illust-form illust-visual-guide-cards">
                  {!row.suggestion ? (
                    <p className="field-help">
                      {pending ? "출력 지침·로어북·파일명 구조를 분석하는 중…" : "선택 후 ‘프로필 분리 분석’을 실행하세요."}
                    </p>
                  ) : (
                    <>
                      <p className="field-help">폴더 이미지 {row.suggestion.image_count.toLocaleString()}장 · 파일명 묶음 {row.suggestion.folder_group_count.toLocaleString()}개 참고</p>
                      <div className="illust-profile-split-list">
                        {row.suggestion.profiles.map((profile, profileIndex) => (
                          <article className="illust-profile-split-card" key={`${row.character}:${profileIndex}`}>
                            <div className="illust-profile-split-card-head">
                              <div className="illust-actions">
                                <strong>[{profileIndex + 1}]</strong>
                                <Badge tone={profileIndex === 0 ? "lavender" : profile.existing_id ? "neutral" : "green"}>
                                  {profileIndex === 0 ? "기본 유지" : profile.existing_id ? "기존 유지" : "새 프로필 추가"}
                                </Badge>
                              </div>
                              {profileIndex > 0 && (
                                <button
                                  type="button"
                                  className="button danger small"
                                  disabled={readOnly || busy}
                                  aria-label={`${row.character} 제안 프로필 ${profileIndex + 1} 삭제`}
                                  onClick={() => removeProfile(row.character, profileIndex)}
                                >
                                  <Trash2 size={12} aria-hidden="true" />삭제
                                </button>
                              )}
                            </div>
                            <fieldset className="illust-profile-split-fields" disabled={readOnly || busy}>
                              <label className="field">프로필 이름
                                <input
                                  maxLength={80}
                                  value={profile.label}
                                  onChange={event => updateProfile(row.character, profileIndex, { label: event.target.value })}
                                />
                              </label>
                              <label className="field">성별 태그
                                <select
                                  value={profile.gender_tag || row.primaryGenderTag || "1girl"}
                                  onChange={event => updateProfile(row.character, profileIndex, { gender_tag: event.target.value })}
                                >
                                  {ComfyVisualGuide.genderTags.map(tag => <option key={tag}>{tag}</option>)}
                                </select>
                              </label>
                              <label className="field illust-profile-split-wide">작중 별칭
                                <input
                                  value={profile.aliases.join(", ")}
                                  placeholder="쉼표로 구분"
                                  onChange={event => updateProfile(row.character, profileIndex, { aliases: parseCommaList(event.target.value) })}
                                />
                              </label>
                              <label className="field illust-profile-split-wide">이미지 매칭 힌트
                                <input
                                  value={profile.image_match_hints.join(", ")}
                                  placeholder="예: artoria_alter, saber_alter (쉼표로 구분)"
                                  onChange={event => updateProfile(row.character, profileIndex, { image_match_hints: parseCommaList(event.target.value) })}
                                />
                              </label>
                              <label className="field illust-profile-split-wide">자연어 선택 기준
                                <textarea
                                  rows={3}
                                  maxLength={4000}
                                  value={profile.selection_guide}
                                  onChange={event => updateProfile(row.character, profileIndex, { selection_guide: event.target.value })}
                                />
                              </label>
                              {profile.evidence && <p className="field-help illust-profile-split-wide">판단 근거 · {profile.evidence}</p>}
                            </fieldset>
                          </article>
                        ))}
                      </div>
                      <div className="illust-actions">
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={readOnly || busy || row.suggestion.profiles.length >= MAX_VISUAL_CARDS}
                          onClick={() => addProfile(row.character)}
                        >
                          <Plus size={14} aria-hidden="true" />프로필 추가
                        </button>
                      </div>
                    </>
                  )}
                </div>
              </details>
            )];
          })}
        </div>
      </>}
    </div>
    <div className="illust-actions illust-dialog-actions illust-visual-guide-footer">
      <label className="illust-check">
        <input
          type="checkbox"
          checked={removeUnlisted}
          disabled={readOnly || busy}
          onChange={event => setRemoveUnlisted(event.target.checked)}
        />
        제안에 없는 기존 보조 프로필 정리
      </label>
      <button type="button" className="button primary" disabled={readOnly || busy || !ready.length} onClick={apply}>
        {applyAction.busy ? "적용 중…" : `선택 제안 ${ready.length}명 적용`}
      </button>
    </div>
  </>;
}
