import { useEffect, useRef, useState } from "react";
import { Check, ChevronLeft, ChevronRight, Images, Search, Sparkles, Square, Trash2, X } from "lucide-react";
import { Badge, Empty, Modal } from "./components";
import { IllustrationFeedback } from "./IllustBackups";
import { useBotApi } from "./BotApiScope";
import { useUnsavedChanges } from "./unsavedChanges";
import { AutoRepresentativeModeModal, type AutoRepresentativeSelectionMode } from "./AutoRepresentativeModeModal";
import type { IllustrationData } from "./illustration";
import "../../frontend/static/bot_rep_batch.js";
import "./illust-auto-batch.css";

type Candidate = { filename: string; emotion: string; url: string };
type Selection = { visual_card_id: string; filename: string; reason: string; manual_override?: boolean; image_match_hints?: string[] };
type FolderGroup = {
  key: string;
  label: string;
  count: number;
  indexed_count: number;
  samples: Candidate[];
  assigned_card_id: string;
  match_source: string;
  indexed_candidates: Candidate[];
  all_candidates: Candidate[];
};
type Group = {
  key: string;
  visual_card_id: string;
  label: string;
  selection_guide: string;
  aliases: string[];
  current_rep: string;
  matched_folder_keys: string[];
  image_match_hints: string[];
  candidates: Candidate[];
  all_matched_candidates: Candidate[];
  fallback_first?: boolean;
  unmatched_profile?: boolean;
  match_source: string;
  too_many_candidates?: boolean;
};
type Row = {
  character: string;
  fingerprint: string;
  groups: Group[];
  folder_groups: FolderGroup[];
  all_candidates: Candidate[];
  current_count: number;
  new_count: number;
  removed_card_ids: string[];
  error: string;
};
type EffectiveProfile = {
  group: Group;
  matchedFolderKeys: string[];
  candidates: Candidate[];
  allMatchedCandidates: Candidate[];
  fallbackFirst: boolean;
  unmatched: boolean;
  manualChoice: string;
  skipped: boolean;
  protectedRep: boolean;
  tooMany: boolean;
  actionable: boolean;
  needsModel: boolean;
};
type ApplyMode = "protect" | "push";
type Step = 1 | 2 | 3;

const steps = ["검색 조건", "캐릭터·후보 확인", "실행 결과"];
const DEFAULT_MAX_CANDIDATES = 64;
const EXCLUDE_GROUP_VALUE = "__exclude__";
const SKIP_PROFILE_VALUE = "__skip__";
const splitIndices = (value: string) => [...new Set(value.toLowerCase().split(/[|,;\n]/).map(word => word.trim()).filter(Boolean))];

function matchSourceLabel(source: string): string {
  switch (source) {
    case "single": return "단일 프로필";
    case "hint": return "힌트 일치";
    case "rep": return "기존 대표";
    case "rule": return "별칭·이름 규칙";
    case "excluded": return "제외";
    case "unmatched": return "배정 없음";
    default: return "기본 배정";
  }
}

function effectiveProfileGroups(
  row: Row,
  groupOverrides: Record<string, Record<string, string>>,
  manualSelections: Record<string, Record<string, string>>,
  applyMode: ApplyMode,
  maxCandidates: number,
): EffectiveProfile[] {
  const charOverrides = groupOverrides[row.character] || {};
  const charManual = manualSelections[row.character] || {};
  const resolvedGroups = (row.folder_groups || []).map(fg => {
    const override = charOverrides[fg.key];
    const assignedCardId = override === EXCLUDE_GROUP_VALUE ? "" : override ?? fg.assigned_card_id;
    return { ...fg, assigned_card_id: assignedCardId };
  });
  const singleCard = row.groups.length === 1;
  return row.groups.map(group => {
    const assignedFg = resolvedGroups.filter(fg => fg.assigned_card_id === group.visual_card_id);
    const indexedByName = new Map<string, Candidate>();
    const matchedByName = new Map<string, Candidate>();
    for (const fg of assignedFg) {
      for (const candidate of fg.indexed_candidates || []) {
        if (!indexedByName.has(candidate.filename)) indexedByName.set(candidate.filename, candidate);
      }
      for (const candidate of fg.all_candidates || []) {
        if (!matchedByName.has(candidate.filename)) matchedByName.set(candidate.filename, candidate);
      }
    }
    const indexedList = [...indexedByName.values()].sort((a, b) => a.filename.localeCompare(b.filename, undefined, { sensitivity: "base" }));
    const matchedList = [...matchedByName.values()].sort((a, b) => a.filename.localeCompare(b.filename, undefined, { sensitivity: "base" }));
    let candidates: Candidate[];
    let fallbackFirst: boolean;
    if (indexedList.length) {
      candidates = indexedList;
      fallbackFirst = false;
    } else if (matchedList.length) {
      candidates = matchedList;
      fallbackFirst = true;
    } else if (singleCard && row.all_candidates.length) {
      candidates = row.all_candidates;
      fallbackFirst = true;
    } else {
      candidates = [];
      fallbackFirst = false;
    }
    const manualRaw = charManual[group.visual_card_id] || "";
    const skipped = manualRaw === SKIP_PROFILE_VALUE;
    const manualChoice = !skipped && manualRaw && row.all_candidates.some(candidate => candidate.filename === manualRaw) ? manualRaw : "";
    const protectedRep = applyMode === "protect" && !!group.current_rep && !manualChoice;
    const tooMany = !manualChoice && !fallbackFirst && candidates.length > maxCandidates;
    const actionable = !skipped && !protectedRep && (!!manualChoice || (candidates.length > 0 && !tooMany));
    const needsModel = actionable && !manualChoice && !fallbackFirst && candidates.length > 1;
    return {
      group,
      matchedFolderKeys: assignedFg.map(fg => fg.key),
      candidates,
      allMatchedCandidates: matchedList,
      fallbackFirst,
      unmatched: assignedFg.length === 0,
      manualChoice,
      skipped,
      protectedRep,
      tooMany,
      actionable,
      needsModel,
    };
  });
}

function IndexExample({ botName, characters, character, onCharacterChange, indices, excludeIndices, invalid, disabled, onPreview }: {
  botName: string; characters: IllustrationData[]; indices: string[]; excludeIndices: string[]; invalid: boolean; disabled: boolean;
  character: string; onCharacterChange: (character: string) => void;
  onPreview: (candidate: Candidate) => void;
}) {
  const api = useBotApi();
  const [result, setResult] = useState<{ key: string; row?: Row; error?: string } | null>(null);
  const query = JSON.stringify(indices);
  const excludeQuery = JSON.stringify(excludeIndices);
  const requestKey = JSON.stringify([botName, character, query, excludeQuery]);
  const current = result?.key === requestKey ? result : null;
  const loading = !!character && !invalid && !current;
  const row = !invalid ? current?.row : undefined;
  const images = row
    ? [...new Map(row.groups.flatMap(group => group.candidates).map(candidate => [candidate.filename, candidate])).values()]
    : [];

  useEffect(() => {
    if (!character || invalid) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const response = await api.request("bot_mode/auto_batch", {
          bot_name: botName,
          indices: JSON.parse(query),
          exclude_indices: JSON.parse(excludeQuery),
          characters: [character],
          example_only: true,
        }, controller.signal);
        if (!controller.signal.aborted) setResult({ key: requestKey, row: response.rows[0] });
      } catch (error) {
        if (!controller.signal.aborted) setResult({ key: requestKey, error: (error as Error).message });
      }
    }, 250);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [api, botName, character, query, excludeQuery, requestKey, invalid]);

  return <section className="illust-auto-index-example" aria-label="캐릭터 색인 예제">
    <header><div><h4>캐릭터 색인 예제</h4><p className="field-help">캐릭터의 실제 이미지로 검색 결과를 확인하세요. 검색 색인을 비우면 전체 이미지가 표시됩니다.</p></div>
      <label className="field">예제 캐릭터<select value={character} disabled={disabled || !characters.length} onChange={event => onCharacterChange(event.target.value)}>
        {!characters.length && <option value="">캐릭터 없음</option>}
        {characters.map(char => <option key={String(char.name)} value={String(char.name)}>{String(char.name)}</option>)}
      </select></label>
    </header>
    <p className="illust-auto-example-status field-help" role="status">{invalid ? "색인을 확인해 주세요." : loading ? `${character}의 이미지를 검색하는 중…` : row ? `${character} · ${row.groups.length && row.groups.every(g => g.fallback_first) ? "검색 후보 없음 · 전체 이미지" : indices.length ? "검색 결과" : "전체 이미지"} ${images.length}장` : !character ? "등록된 캐릭터가 없습니다." : ""}</p>
    {current?.error && !invalid && <p className="field-error" role="alert">{current.error}</p>}
    <div role="region" aria-label="캐릭터 색인 결과" aria-busy={loading}>
      {!!images.length && <ul className="illust-auto-example-grid">{images.map(candidate => <li key={candidate.filename}>
        <button type="button" className="illust-auto-example-card" aria-label={`${candidate.filename} 확대`} onClick={() => onPreview(candidate)}>
          <img loading="lazy" src={api.media(candidate.url)} alt={candidate.filename} /><span>{candidate.filename}</span>
        </button>
      </li>)}</ul>}
      {!images.length && <p className="illust-auto-example-empty">{invalid ? "올바른 색인을 입력하면 결과가 표시됩니다." : loading ? "이미지를 불러오는 중…" : current?.error ? "검색 결과를 불러오지 못했습니다." : !character ? "캐릭터를 등록하면 이미지를 확인할 수 있습니다." : indices.length ? "검색 색인에 일치하는 이미지가 없습니다." : "이 캐릭터에 등록된 이미지가 없습니다."}</p>}
    </div>
  </section>;
}

export type AutoBatchChange = { deletedCharacter?: string; appliedCharacters?: string[] };

export function IllustAutoBatch({ botName, characters, readOnly, initialIndices = "", onClose, onChanged, onBusyChange }: {
  botName: string; characters: IllustrationData[]; readOnly: boolean; initialIndices?: string; onClose: () => void;
  onChanged: (change: AutoBatchChange) => void; onBusyChange: (busy: boolean) => void;
}) {
  const api = useBotApi();
  const [step, setStep] = useState<Step>(1);
  const [indexInput, setIndexInput] = useState(initialIndices);
  const [excludeInput, setExcludeInput] = useState("");
  const indices = splitIndices(indexInput);
  const excludeIndices = splitIndices(excludeInput);
  const [exampleCharacter, setExampleCharacter] = useState(() => String((characters.find(char => !char.npc_generated) || characters[0])?.name || ""));
  const [selected, setSelected] = useState(() => new Set(characters.filter(char => !char.npc_generated).map(char => String(char.name))));
  const [characterSearch, setCharacterSearch] = useState("");
  const [rows, setRows] = useState<Row[]>([]);
  const [searchedIndices, setSearchedIndices] = useState<string[]>([]);
  const [searchedExcludes, setSearchedExcludes] = useState<string[]>([]);
  const [applyMode, setApplyMode] = useState<ApplyMode>("push");
  const [maxCandidates, setMaxCandidates] = useState(DEFAULT_MAX_CANDIDATES);
  const [maxConcurrency, setMaxConcurrency] = useState(1);
  const [decisionMaxConcurrency, setDecisionMaxConcurrency] = useState(1);
  const [legacyConfigured, setLegacyConfigured] = useState(true);
  const [decisionConfigured, setDecisionConfigured] = useState(false);
  const [decisionReason, setDecisionReason] = useState("");
  const [decisionModel, setDecisionModel] = useState("");
  const [prompt, setPrompt] = useState("");
  const [decisionPrompt, setDecisionPrompt] = useState("");
  const [modeModalOpen, setModeModalOpen] = useState(false);
  const [activeSelectionMode, setActiveSelectionMode] = useState<AutoRepresentativeSelectionMode | null>(null);
  const [results, setResults] = useState<Record<string, Record<string, Selection>>>({});
  const [groupOverrides, setGroupOverrides] = useState<Record<string, Record<string, string>>>({});
  const [manualProfileSelections, setManualProfileSelections] = useState<Record<string, Record<string, string>>>({});
  const [statuses, setStatuses] = useState<Record<string, string>>({});
  const [applied, setApplied] = useState<Set<string>>(new Set());
  const [runNames, setRunNames] = useState<string[]>([]);
  const [progress, setProgress] = useState({ done: 0, total: 0 });
  const [busy, setBusy] = useState(false);
  const [refreshingTransport, setRefreshingTransport] = useState(false);
  const [running, setRunning] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [preview, setPreview] = useState<Candidate | null>(null);
  const [detailCharacter, setDetailCharacter] = useState("");
  const [deleteTarget, setDeleteTarget] = useState("");
  const [deleteError, setDeleteError] = useState("");
  const [deletedCharacters, setDeletedCharacters] = useState<Set<string>>(new Set());
  const remainingCharacters = characters.filter(character => !deletedCharacters.has(String(character.name)));
  const bodyRef = useRef<HTMLDivElement>(null);
  const stop = useRef(false);

  const effectiveByChar = new Map(rows.map(row => [
    row.character,
    effectiveProfileGroups(row, groupOverrides, manualProfileSelections, applyMode, maxCandidates),
  ]));
  const actionableCount = (row: Row) => (effectiveByChar.get(row.character) || []).filter(item => item.actionable).length;
  const applicable = rows.filter(row => selected.has(row.character) && !row.error && !applied.has(row.character) && actionableCount(row) > 0);
  const applicableProfileTotal = applicable.reduce((count, row) => count + actionableCount(row), 0);
  const applicableNeedsModel = applicable.some(row => (effectiveByChar.get(row.character) || []).some(item => item.needsModel));
  const validRows = rows.filter(row => !row.error && actionableCount(row) > 0);
  const visibleRows = rows.filter(row => step === 3 ? runNames.includes(row.character) : row.character.toLowerCase().includes(characterSearch.toLowerCase()));
  const detailRow = rows.find(row => row.character === detailCharacter);
  const detailProfiles = detailRow ? effectiveByChar.get(detailRow.character) || [] : [];
  const detailIndices = searchedIndices.length ? searchedIndices : [""];
  const indexError = indices.length > 8 || indices.some(word => word.length > 80) ? "검색 색인은 최대 8개, 각 80자 이내로 입력하세요." : "";
  const excludeError = excludeIndices.length > 8 || excludeIndices.some(word => word.length > 80) ? "제외 색인은 최대 8개, 각 80자 이내로 입력하세요." : "";

  useEffect(() => { onBusyChange(busy); }, [busy, onBusyChange]);
  useEffect(() => { if (bodyRef.current) bodyRef.current.scrollTop = 0; }, [step]);
  useUnsavedChanges({ label: `${botName} 자동 대표 설정`, busy, busyLabel: deleteTarget ? "캐릭터 삭제 중" : running ? "대표 이미지 선택 중" : "후보 검색 중", modalTitle: `${botName} · 대표 이미지 일괄 설정` });

  function applyTransport(response: IllustrationData) {
    const nextMaxConcurrency = Math.max(1, Number(response.max_concurrency) || 1);
    const nextDecisionMaxConcurrency = Math.max(1, Number(response.decision_max_concurrency) || 1);
    const nextLegacyConfigured = response.llm_configured !== false;
    const nextDecisionConfigured = Boolean(response.decision_configured);
    const nextDecisionReason = String(response.decision_reason || "");
    const nextDecisionModel = String(response.decision_model || "");
    setMaxConcurrency(nextMaxConcurrency);
    setDecisionMaxConcurrency(nextDecisionMaxConcurrency);
    setLegacyConfigured(nextLegacyConfigured);
    setDecisionConfigured(nextDecisionConfigured);
    setDecisionReason(nextDecisionReason);
    setDecisionModel(nextDecisionModel);
    return {
      maxConcurrency: nextMaxConcurrency,
      decisionMaxConcurrency: nextDecisionMaxConcurrency,
      legacyConfigured: nextLegacyConfigured,
      decisionConfigured: nextDecisionConfigured,
      decisionReason: nextDecisionReason,
      decisionModel: nextDecisionModel,
    };
  }

  async function refreshTransport() {
    try {
      const response = await api.request("bot_mode/auto_batch", { operation: "transport" });
      return applyTransport(response);
    } catch {
      return {
        maxConcurrency,
        decisionMaxConcurrency,
        legacyConfigured,
        decisionConfigured,
        decisionReason,
        decisionModel,
      };
    }
  }

  async function openModeModal() {
    if (!applicable.length || busy || readOnly || refreshingTransport) return;
    setRefreshingTransport(true);
    try {
      await refreshTransport();
      setModeModalOpen(true);
    } finally {
      setRefreshingTransport(false);
    }
  }

  async function search() {
    if (indexError || excludeError) { setError(indexError || excludeError); return; }
    setBusy(true); setError(""); setMessage(""); setRows([]); setResults({}); setGroupOverrides({}); setManualProfileSelections({}); setStatuses({}); setApplied(new Set());
    try {
      const response = await api.request("bot_mode/auto_batch", {
        bot_name: botName,
        indices,
        exclude_indices: excludeIndices,
        characters: remainingCharacters.map(char => String(char.name)),
      });
      const fetchedRows: Row[] = response.rows || [];
      const hasExistingRep = fetchedRows.some(row => row.groups.some(group => !!group.current_rep));
      setRows(fetchedRows);
      setSearchedIndices(response.indices);
      setSearchedExcludes(response.exclude_indices || []);
      setApplyMode(hasExistingRep ? "protect" : "push");
      setMaxCandidates(response.max_candidates || DEFAULT_MAX_CANDIDATES);
      setCharacterSearch(""); setRunNames([]);
      applyTransport(response);
      if (!prompt) setPrompt(response.prompt);
      if (!decisionPrompt && response.decision_prompt) setDecisionPrompt(response.decision_prompt);
      setStep(2);
    } catch (error) { setError((error as Error).message); }
    finally { setBusy(false); }
  }

  async function run(selectionMode: AutoRepresentativeSelectionMode) {
    const targets = applicable;
    if (!targets.length || busy || readOnly) return;
    const activePrompt = selectionMode === "decision" ? decisionPrompt : prompt;
    setActiveSelectionMode(selectionMode);
    setStep(3);
    setRunNames(targets.map(row => row.character));
    setProgress({ done: 0, total: targets.length });
    setBusy(true); setRunning(true); setError(""); setMessage(""); setStopping(false); stop.current = false;
    let completed = 0, failed = 0;
    const appliedCharacters: string[] = [];
    type RunState = { row: Row; profiles: EffectiveProfile[]; selections: Selection[]; failed: boolean; applied: boolean };
    const states: RunState[] = targets.map(row => ({
      row,
      profiles: (effectiveByChar.get(row.character) || []).filter(item => item.actionable),
      selections: [],
      failed: false,
      applied: false,
    }));
    setResults(current => ({ ...current, ...Object.fromEntries(targets.map(row => [row.character, {}])) }));
    setStatuses(current => ({ ...current, ...Object.fromEntries(targets.map(row => [row.character, "대기 중"])) }));

    const withHints = (row: Row, item: EffectiveProfile, selection: Selection): Selection => {
      const hasOverride = Object.keys(groupOverrides[row.character] || {}).length > 0;
      if (hasOverride && item.matchedFolderKeys.length) {
        return { ...selection, image_match_hints: item.matchedFolderKeys };
      }
      return selection;
    };

    const localSelection = (row: Row, item: EffectiveProfile): Selection | null => {
      if (item.manualChoice) {
        return withHints(row, item, {
          visual_card_id: item.group.visual_card_id,
          filename: item.manualChoice,
          reason: "후보에서 직접 선택했습니다.",
          manual_override: true,
        });
      }
      if (item.fallbackFirst && item.candidates[0]) {
        return withHints(row, item, {
          visual_card_id: item.group.visual_card_id,
          filename: item.candidates[0].filename,
          reason: "검색 색인에 맞는 후보가 없어 배정된 묶음의 첫 번째 이미지를 선택했습니다.",
        });
      }
      if (item.candidates.length === 1) {
        return withHints(row, item, {
          visual_card_id: item.group.visual_card_id,
          filename: item.candidates[0].filename,
          reason: "후보가 한 장이므로 해당 이미지를 선택했습니다.",
        });
      }
      return null;
    };

    const flushApplyBatch = async (batchStates: RunState[]) => {
      if (!batchStates.length) return;
      setStatuses(current => ({
        ...current,
        ...Object.fromEntries(batchStates.map(state => [state.row.character, "대표 이미지 일괄 적용 중…"])),
      }));
      try {
        const result = await api.request("bot_mode/action", {
          action: "auto_batch_apply",
          bot_name: botName,
          mode: applyMode,
          indices: searchedIndices,
          exclude_indices: searchedExcludes,
          characters: batchStates.map(state => ({
            character: state.row.character,
            fingerprint: state.row.fingerprint,
            selections: state.selections,
          })),
        });
        const errorByChar = new Map<string, string[]>();
        for (const item of (result.character_errors || []) as IllustrationData[]) {
          const name = String(item.character || "");
          if (!name) continue;
          errorByChar.set(name, [...(errorByChar.get(name) || []), String(item.error || "적용 실패")]);
        }
        for (const item of (result.skipped || []) as IllustrationData[]) {
          const name = String(item.char_name || "");
          if (!name) continue;
          errorByChar.set(name, [...(errorByChar.get(name) || []), String(item.reason || "건너뜀")]);
        }
        const statusUpdates: Record<string, string> = {};
        const newlyApplied: string[] = [];
        for (const state of batchStates) {
          const name = state.row.character;
          const errs = errorByChar.get(name);
          if (errs?.length) {
            state.failed = true;
            failed++;
            statusUpdates[name] = `실패: ${errs.join(" · ")}`;
          } else {
            state.applied = true;
            completed++;
            appliedCharacters.push(name);
            newlyApplied.push(name);
            statusUpdates[name] = `적용 완료 · 프로필 ${state.selections.length}개`;
          }
        }
        if (newlyApplied.length) setApplied(current => new Set([...current, ...newlyApplied]));
        setStatuses(current => ({ ...current, ...statusUpdates }));
      } catch (applyError) {
        const errMsg = applyError instanceof Error ? applyError.message : String(applyError);
        const statusUpdates: Record<string, string> = {};
        for (const state of batchStates) {
          state.failed = true;
          failed++;
          statusUpdates[state.row.character] = `실패: ${errMsg}`;
        }
        setStatuses(current => ({ ...current, ...statusUpdates }));
      }
      setProgress({ done: completed + failed, total: targets.length });
    };

    try {
      const transport = await refreshTransport();
      const concurrency = selectionMode === "decision"
        ? transport.decisionMaxConcurrency
        : transport.maxConcurrency;
      const instantStates: RunState[] = [];
      const visionStates: RunState[] = [];
      for (const state of states) {
        const localAll = state.profiles.map(item => localSelection(state.row, item));
        if (localAll.every((sel): sel is Selection => sel !== null)) {
          state.selections.push(...localAll);
          instantStates.push(state);
        } else {
          visionStates.push(state);
        }
      }

      if (instantStates.length) {
        setResults(current => ({
          ...current,
          ...Object.fromEntries(instantStates.map(state => [
            state.row.character,
            Object.fromEntries(state.selections.map(sel => [sel.visual_card_id, sel])),
          ])),
        }));
        await flushApplyBatch(instantStates);
      }

      if (visionStates.length && !stop.current) {
        const pendingApply: RunState[] = [];
        let flushChain: Promise<void> = Promise.resolve();
        const scheduleFlush = (force = false) => {
          if (!pendingApply.length || (!force && pendingApply.length < 10)) return;
          const chunk = pendingApply.splice(0, pendingApply.length);
          flushChain = flushChain.then(() => flushApplyBatch(chunk));
        };

        await ComfyRepBatch.runLimited(visionStates.flatMap(state => state.profiles.map(item => async () => {
          if (stop.current || state.failed) return;
          const { row, profiles, selections } = state;
          const cardId = item.group.visual_card_id;
          try {
            setStatuses(current => ({ ...current, [row.character]: `대표 선택 중 · ${selections.length}/${profiles.length} 완료` }));
            const local = localSelection(row, item);
            const rawSelection: Selection = local ?? await api.request("bot_mode/auto_batch", {
              bot_name: botName,
              character: row.character,
              indices: searchedIndices,
              exclude_indices: searchedExcludes,
              fingerprint: row.fingerprint,
              operation: "select",
              visual_card_id: cardId,
              candidates: item.candidates.map(candidate => candidate.filename),
              prompt: activePrompt,
              selection_mode: selectionMode,
            }) as Selection;
            const selection = withHints(row, item, { ...rawSelection, visual_card_id: cardId });
            selections.push(selection);
            setResults(current => ({ ...current, [row.character]: { ...current[row.character], [cardId]: selection } }));
            if (stop.current || state.failed) return;
            if (selections.length < profiles.length) {
              setStatuses(current => ({ ...current, [row.character]: `대표 선택 중 · ${selections.length}/${profiles.length} 완료` }));
              return;
            }
            setStatuses(current => ({ ...current, [row.character]: "일괄 적용 대기 중…" }));
            pendingApply.push(state);
            scheduleFlush(false);
          } catch (error) {
            if (!state.failed) {
              state.failed = true;
              failed++;
              setStatuses(current => ({ ...current, [row.character]: `실패: ${(error as Error).message}` }));
              setProgress({ done: completed + failed, total: targets.length });
            }
          }
        })), concurrency);
        scheduleFlush(true);
        await flushChain;
      }

      if (stop.current) setStatuses(current => ({
        ...current,
        ...Object.fromEntries(states.filter(state => !state.applied && !state.failed).map(state => [state.row.character, "중단됨 · 적용하지 않음"])),
      }));
      setMessage(`${completed}명 적용 완료${failed ? ` · ${failed}명 실패` : ""}${stop.current ? " · 중단됨" : ""}`);
    } finally {
      setBusy(false); setRunning(false); setStopping(false);
      if (appliedCharacters.length) onChanged({ appliedCharacters });
    }
  }

  async function removeCharacter() {
    if (!deleteTarget || busy || readOnly) return;
    const character = deleteTarget;
    setBusy(true); setDeleteError("");
    try {
      await api.request("bot_mode/action", { action: "remove_character", bot_name: botName, char_name: character, include_bots: false });
      setDeletedCharacters(current => new Set([...current, character]));
      setRows(current => current.filter(row => row.character !== character));
      setSelected(current => { const next = new Set(current); next.delete(character); return next; });
      if (exampleCharacter === character) setExampleCharacter(String(remainingCharacters.find(item => item.name !== character)?.name || ""));
      setDeleteTarget("");
      onChanged({ deletedCharacter: character });
    } catch (error) { setDeleteError((error as Error).message); }
    finally { setBusy(false); }
  }

  function candidateImage(candidate: Candidate, chosen = false) {
    return <button type="button" key={candidate.filename} className={`illust-auto-thumbnail${chosen ? " chosen" : ""}`} aria-label={`${candidate.filename} 확대`} onClick={() => setPreview(candidate)}>
      <img loading="lazy" src={api.media(candidate.url)} alt={candidate.filename} /><span>{chosen && <Check size={12} />}{candidate.emotion || candidate.filename}</span>
    </button>;
  }

  function setGroupAssignment(character: string, groupKey: string, nextValue: string) {
    setGroupOverrides(current => ({
      ...current,
      [character]: { ...(current[character] || {}), [groupKey]: nextValue },
    }));
  }

  function setManualProfileChoice(character: string, cardId: string, nextValue: string) {
    setManualProfileSelections(current => {
      const charMap = { ...(current[character] || {}) };
      if (!nextValue) delete charMap[cardId];
      else charMap[cardId] = nextValue;
      return { ...current, [character]: charMap };
    });
    setResults(current => {
      const next = { ...current };
      delete next[character];
      return next;
    });
  }

  return <>
    <ol className="illust-auto-steps" aria-label="자동 대표 설정 단계">{steps.map((label, index) => <li key={label} aria-current={step === index + 1 ? "step" : undefined} className={step > index + 1 ? "complete" : ""}>
      <span>{step > index + 1 ? <Check size={16} /> : index + 1}</span><strong>{label}</strong>
    </li>)}</ol>
    <div className="illust-auto-body" ref={bodyRef}>
      {step === 1 && <section className="illust-auto-index-settings">
        <div className="illust-auto-heading"><h3>후보를 찾을 검색 색인을 입력하세요</h3><p>찾을 문자열을 직접 입력하세요. 파일명 전체에서 대소문자 구분 없이 포함 여부를 검색합니다.</p></div>
        <label className="field illust-auto-index-input">검색 색인<textarea rows={3} value={indexInput} disabled={busy} onChange={event => { setIndexInput(event.target.value); setError(""); }} placeholder="예: happy|smirk 또는 교복|정장" /></label>
        <p className="field-help">여러 색인은 | 또는 줄바꿈으로 구분합니다. 최대 8개, 각 80자까지 입력할 수 있습니다. 비워 두면 전체 이미지를 검색합니다.</p>
        <div className="illust-auto-index-summary"><strong>입력한 색인 <Badge tone="rose">{indices.length} / 8</Badge></strong><div className="illust-auto-chips">
          {indices.map(word => <button type="button" key={word} disabled={busy} onClick={() => { setIndexInput(indices.filter(value => value !== word).join("|")); setError(""); }} aria-label={`${word} 색인 제거`}>{word}<X size={14} /></button>)}
          {!indices.length && <span className="field-help">전체 이미지 표시</span>}
        </div></div>
        <label className="field illust-auto-index-input illust-auto-exclude-input">제외 색인<textarea rows={2} value={excludeInput} disabled={busy} onChange={event => { setExcludeInput(event.target.value); setError(""); }} placeholder="예: with tears|angry" /></label>
        <p className="field-help">이 문자열이 파일명에 포함된 이미지는 검색 결과와 전체 이미지 후보에서 제외됩니다. 여러 색인은 | 또는 줄바꿈으로 구분하며, 최대 8개, 각 80자까지 입력할 수 있습니다.</p>
        {!!excludeIndices.length && <div className="illust-auto-index-summary illust-auto-exclude-summary"><strong>제외 색인 <Badge tone="neutral">{excludeIndices.length} / 8</Badge></strong><div className="illust-auto-chips">
          {excludeIndices.map(word => <button type="button" key={word} disabled={busy} onClick={() => { setExcludeInput(excludeIndices.filter(value => value !== word).join("|")); setError(""); }} aria-label={`${word} 제외 색인 제거`}>{word}<X size={14} /></button>)}
        </div></div>}
        <IndexExample botName={botName} characters={remainingCharacters} character={exampleCharacter} onCharacterChange={setExampleCharacter} indices={indices} excludeIndices={excludeIndices} invalid={!!(indexError || excludeError)} disabled={busy} onPreview={setPreview} />
      </section>}
      {step === 2 && <>
        <div className="illust-auto-heading"><h3>기존 프로필과 후보 이미지를 확인하세요</h3><p>기존에 구성된 프로필은 그대로 유지하며, 각 프로필에 배정된 후보 중에서 대표 이미지만 선정합니다.</p></div>
        <div className="illust-auto-review-toolbar">
          <label className="field"><span className="sr-only">캐릭터 검색</span><input type="search" value={characterSearch} onChange={event => setCharacterSearch(event.target.value)} placeholder="캐릭터 검색" /></label>
          <label className="field">기존 대표 처리
            <select value={applyMode} disabled={busy} onChange={event => setApplyMode(event.target.value as ApplyMode)}>
              <option value="protect">보호: 대표 없는 프로필만</option>
              <option value="push">대체: 기존 대표도 교체</option>
            </select>
          </label>
          <div className="illust-actions"><button type="button" className="button secondary" onClick={() => setSelected(new Set(validRows.map(row => row.character)))}>전체 선택</button><button type="button" className="button secondary" onClick={() => setSelected(new Set())}>전체 해제</button><Badge tone="rose">{applicable.length}명 선택</Badge></div>
        </div>
        <div className="illust-auto-review-summary"><span>검색 색인: {searchedIndices.join(" · ") || "전체 이미지"}{searchedExcludes.length ? ` · 제외: ${searchedExcludes.join(" · ")}` : ""}</span><span>적용 가능 캐릭터 {validRows.length}명 / 전체 {rows.length}명</span></div>
        <details className="illust-auto-instructions">
          <summary>대표 이미지 선택 지침</summary>
          <label className="field">Legacy 선택 지침<textarea rows={5} value={prompt} onChange={event => setPrompt(event.target.value)} /></label>
          <p className="field-help">모델 설정: LLM API 관리 → 외부 LLM 분기 → 삽화 봇 만들기 → 자동 대표 설정</p>
          <label className="field">Decision 선택 지침<textarea rows={5} value={decisionPrompt} onChange={event => setDecisionPrompt(event.target.value)} /></label>
          <p className="field-help">모델 설정: LLM API 관리 → LLM 설정 → 판단 모델 (API 키: 프로바이더 공통 설정)</p>
        </details>
        <p className="illust-auto-apply-note">프로필을 새로 만들거나 삭제하지 않습니다. 프로필별 이미지 배정이 어긋난 경우 ‘전체 후보 보기’에서 파일명 묶음을 다른 프로필로 옮기거나 대표 이미지를 직접 지정하세요.</p>
      </>}
      {step === 3 && <section className="illust-auto-progress" aria-live="polite"><div><h3>{running ? "대표 이미지를 선택하고 있습니다" : "실행 결과"} {activeSelectionMode && <Badge tone={activeSelectionMode === "decision" ? "lavender" : "neutral"}>{activeSelectionMode === "decision" ? "Decision" : "Legacy"}</Badge>}</h3><strong>{progress.done} / {progress.total}명 처리</strong></div>
        <progress max={Math.max(progress.total, 1)} value={progress.done} aria-label="대표 설정 진행률" />
        <p>{running ? "상단의 백그라운드 버튼으로 내려도 작업이 계속됩니다. 하단 작업 표시에서 다시 열 수 있습니다." : message}</p>
      </section>}
      <IllustrationFeedback error={error || indexError || excludeError} />
      {step > 1 && <div className="illust-auto-character-grid">{visibleRows.map(row => {
        const profiles = effectiveByChar.get(row.character) || [];
        const candidates = [...new Map(profiles.flatMap(item => item.candidates).map(candidate => [candidate.filename, candidate])).values()];
        const chosenNames = new Set(profiles.map(item => results[row.character]?.[item.group.visual_card_id]?.filename || item.manualChoice || (item.fallbackFirst ? item.candidates[0]?.filename || "" : "")).filter(Boolean));
        const chosen = row.all_candidates.filter(candidate => chosenNames.has(candidate.filename));
        const thumbnails = step === 3 && chosen.length ? chosen : candidates.length ? [...chosen, ...candidates.filter(candidate => !chosenNames.has(candidate.filename))] : row.all_candidates.slice(0, 4);
        const available = !row.error && profiles.some(item => item.actionable);
        return <article key={row.character} className={`illust-auto-character-card${selected.has(row.character) && available ? " selected" : ""}`} aria-label={`${row.character} 대표 후보`}>
          <header>{step === 2 ? <label><input type="checkbox" checked={selected.has(row.character) && available} disabled={busy || !available || applied.has(row.character)} onChange={event => setSelected(current => { const next = new Set(current); if (event.target.checked) next.add(row.character); else next.delete(row.character); return next; })} /><strong>{row.character}</strong></label> : <strong>{row.character}</strong>}
            <div className="illust-auto-character-actions"><Badge tone={applied.has(row.character) ? "green" : "neutral"}>{applied.has(row.character) ? "적용 완료" : `프로필 ${row.groups.length}개`}</Badge>
              {step === 2 && <button type="button" className="button danger small" disabled={busy || readOnly} aria-label={`${row.character} 캐릭터 삭제`} onClick={() => { setDeleteError(""); setDeleteTarget(row.character); }}><Trash2 size={12} aria-hidden="true" />삭제</button>}
            </div>
          </header>
          {thumbnails.length ? <div className="illust-auto-thumbnails">{thumbnails.slice(0, 4).map(candidate => candidateImage(candidate, chosenNames.has(candidate.filename)))}</div> : <div className="illust-auto-no-candidates"><Images size={24} /><span>대표로 설정할 이미지가 없습니다</span></div>}
          {row.error && <p className="field-error">{row.error}</p>}
          {step === 2 && row.groups.length > 1 && profiles.some(item => item.unmatched) && (
            <p className="field-help">일부 프로필에 배정된 묶음이 없습니다. ‘에셋·프로필·별칭 설정 → 프로필 분리·구성’에서 먼저 정리하거나 ‘전체 후보 보기’에서 직접 배정하세요.</p>
          )}
          {step === 2 && <ul className="illust-auto-profile-summary">
            {profiles.map((item, idx) => (
              <li key={item.group.visual_card_id}>
                <strong>[{idx + 1}] {item.group.label}</strong>
                <span>{item.skipped
                  ? "건너뜀"
                  : item.protectedRep
                    ? "기존 대표 보호"
                    : item.manualChoice
                      ? "직접 선택"
                      : item.tooMany
                        ? `후보 초과(${item.candidates.length}/${maxCandidates})`
                        : item.candidates.length
                          ? `${item.fallbackFirst ? "폴더 대체 " : "후보 "}${item.candidates.length}장`
                          : "후보 없음(건너뜀)"}</span>
              </li>
            ))}
          </ul>}
          <p className="field-help" role={step === 3 ? "status" : undefined}>
            {step === 3 ? statuses[row.character] || "대기 중" : available ? `적용 예정 프로필 ${profiles.filter(item => item.actionable).length}개 / 전체 ${profiles.length}개` : "실행 대상에서 제외됩니다"}
          </p>
          {!!row.all_candidates.length && <button type="button" className="button secondary" onClick={() => setDetailCharacter(row.character)}><Images size={15} />{step === 3 ? "선택 결과와 후보 보기" : `전체 후보 ${row.all_candidates.length}장 보기`}<ChevronRight size={14} /></button>}
        </article>;
      })}</div>}
      {step === 2 && !visibleRows.length && <Empty title={rows.length ? "검색된 캐릭터가 없습니다" : "후보를 찾지 못했습니다"}>{rows.length ? "다른 캐릭터 이름으로 검색하세요." : "이전 단계에서 검색 색인을 바꿔 주세요."}</Empty>}
    </div>
    <footer className="illust-auto-footer"><span className="field-help" role="status">{step === 1 ? busy ? "후보 이미지를 찾는 중…" : `${indices.length ? `검색 색인 ${indices.length}개` : "전체 이미지 검색"}${excludeIndices.length ? ` · 제외 ${excludeIndices.length}개` : ""}` : step === 2 ? `캐릭터 ${applicable.length}명 · 프로필 ${applicableProfileTotal}개 적용 예정` : running ? "백그라운드 실행 가능" : message}</span><div className="illust-actions">
      {step > 1 && <button type="button" className="button secondary" disabled={busy} onClick={() => { setStep(step === 3 ? 2 : 1); setError(""); }}><ChevronLeft size={16} />{step === 3 ? "후보 확인" : "검색 조건 수정"}</button>}
      {step === 1 && <button type="button" className="button primary" disabled={busy || readOnly || !!indexError || !!excludeError || !remainingCharacters.length} onClick={() => void search()}><Search size={16} />{busy ? "후보 검색 중…" : "다음 · 캐릭터와 후보 확인"}<ChevronRight size={16} /></button>}
      {step === 2 && <button type="button" className="button primary" disabled={busy || readOnly || refreshingTransport || !applicable.length} onClick={() => { void openModeModal(); }}><Sparkles size={16} />자동 대표 설정 실행{applicable.length ? ` · ${applicable.length}명` : ""}</button>}
      {step === 3 && (running ? <button type="button" className="button secondary" disabled={stopping} onClick={() => { stop.current = true; setStopping(true); }}><Square size={15} />{stopping ? "현재 비교 후 중단…" : "중단"}</button> : <>{!!applicable.length && <button type="button" className="button secondary" disabled={readOnly || refreshingTransport} onClick={() => { void openModeModal(); }}>남은 {applicable.length}명 다시 실행</button>}<button type="button" className="button primary" onClick={onClose}><Check size={16} />완료</button></>)}
    </div></footer>
    {detailRow && <Modal title={`${detailRow.character} · 프로필별 후보`} onClose={() => setDetailCharacter("")} backgroundable={false} className="illust-auto-candidates-modal">
      <div className="illust-auto-candidate-table" tabIndex={0} role="region" aria-label={`${detailRow.character} 프로필별 후보`}>
        {detailRow.groups.length > 1 && detailRow.folder_groups.length > 1 && (
          <section className="illust-auto-group-assign">
            <h4>파일명 묶음 → 프로필 배정</h4>
            <p className="field-help">각 이미지 묶음이 속한 기존 프로필을 조정하면 아래 후보 목록이 즉시 갱신됩니다.</p>
            <div className="illust-auto-group-assign-list">
              {detailRow.folder_groups.map(fg => {
                const sample = fg.samples[0];
                const override = groupOverrides[detailRow.character]?.[fg.key];
                const currentVal = override ?? fg.assigned_card_id;
                return <div key={fg.key} className="illust-auto-group-assign-row">
                  {sample && <img src={api.media(sample.url)} alt={sample.filename} loading="lazy" />}
                  <div className="illust-auto-group-assign-meta">
                    <strong>{fg.label}</strong>
                    <span className="field-help">{fg.count}장 · 색인 일치 {fg.indexed_count}장 · {override ? "직접 변경" : matchSourceLabel(fg.match_source)}</span>
                  </div>
                  <label className="field">
                    <span className="sr-only">{fg.label} 대상 프로필</span>
                    <select
                      aria-label={`${fg.label} 대상 프로필`}
                      value={currentVal}
                      disabled={busy || readOnly || step !== 2 || applied.has(detailRow.character)}
                      onChange={event => setGroupAssignment(detailRow.character, fg.key, event.target.value)}
                    >
                      <option value={EXCLUDE_GROUP_VALUE}>제외</option>
                      {detailRow.groups.map((group, idx) => (
                        <option key={group.visual_card_id} value={group.visual_card_id}>[{idx + 1}] {group.label}</option>
                      ))}
                    </select>
                  </label>
                </div>;
              })}
            </div>
          </section>
        )}
        <div className="illust-auto-detail-profiles">
          {detailProfiles.map((item, idx) => {
            const cardId = item.group.visual_card_id;
            const selectedName = results[detailRow.character]?.[cardId]?.filename || item.manualChoice || (item.fallbackFirst ? item.candidates[0]?.filename || "" : "");
            const pickable = item.candidates.length ? item.candidates : detailRow.all_candidates;
            const canEdit = !busy && !readOnly && step === 2 && !applied.has(detailRow.character);
            return <section key={cardId} className="illust-auto-detail-profile">
              <header>
                <div className="illust-actions">
                  <strong>[{idx + 1}] {item.group.label}</strong>
                  {item.group.current_rep && <Badge tone="neutral">현재 대표 있음</Badge>}
                  {item.protectedRep && <Badge tone="lavender">보호됨</Badge>}
                  {item.skipped && <Badge tone="neutral">건너뜀</Badge>}
                  {item.manualChoice && <Badge tone="green">직접 선택됨</Badge>}
                  {!item.skipped && !item.manualChoice && item.fallbackFirst && <Badge tone="rose">폴더 대체</Badge>}
                  {!item.skipped && !item.manualChoice && !item.candidates.length && <Badge tone="rose">후보 없음</Badge>}
                  {item.tooMany && <Badge tone="rose">후보 초과 ({item.candidates.length}/{maxCandidates})</Badge>}
                </div>
                {canEdit && (
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => setManualProfileChoice(detailRow.character, cardId, item.skipped ? "" : SKIP_PROFILE_VALUE)}
                  >
                    {item.skipped ? "건너뛰기 해제" : "이번 실행에서 건너뛰기"}
                  </button>
                )}
              </header>
              {item.group.selection_guide && <p className="field-help">{item.group.selection_guide}</p>}
              {results[detailRow.character]?.[cardId]?.reason && <p className="field-help">선정 사유 · {results[detailRow.character][cardId].reason}</p>}
              {!item.skipped && (
                !item.fallbackFirst && item.candidates.length > 0 && searchedIndices.length > 0 ? (
                  <table><thead><tr>{detailIndices.map(word => <th scope="col" key={word}>{word || "전체 이미지"}</th>)}</tr></thead><tbody><tr>
                    {detailIndices.map(word => {
                      const matches = item.candidates.filter(candidate => candidate.emotion === word);
                      return <td key={word}>
                        {matches.map(candidate => {
                          const chosen = candidate.filename === selectedName;
                          return <div key={candidate.filename} className="illust-auto-detail-cell">
                            {candidateImage(candidate, chosen)}
                            {canEdit && <button type="button" className={`button small ${item.manualChoice === candidate.filename ? "primary" : "secondary"}`} onClick={() => setManualProfileChoice(detailRow.character, cardId, item.manualChoice === candidate.filename ? "" : candidate.filename)}>{item.manualChoice === candidate.filename ? "직접 선택 해제" : "대표로 직접 선택"}</button>}
                          </div>;
                        })}
                        {!matches.length && <span className="field-help">후보 없음</span>}
                      </td>;
                    })}
                  </tr></tbody></table>
                ) : (
                  <>
                    {item.unmatched && <p className="field-help">배정된 파일명 묶음이 없어 전체 이미지를 표시합니다. 직접 고르거나 위에서 묶음을 배정하세요.</p>}
                    <ul className="illust-auto-manual-candidates">{pickable.map(candidate => {
                      const chosen = candidate.filename === selectedName;
                      const manual = item.manualChoice === candidate.filename;
                      return <li key={candidate.filename}>{candidateImage(candidate, chosen)}<button type="button" className={`button ${manual ? "primary" : "secondary"}`} aria-pressed={manual} disabled={!canEdit} onClick={() => setManualProfileChoice(detailRow.character, cardId, manual ? "" : candidate.filename)}>{manual ? <><Check size={14} />직접 선택됨</> : "대표로 직접 선택"}</button></li>;
                    })}</ul>
                  </>
                )
              )}
            </section>;
          })}
        </div>
      </div>
    </Modal>}
    {deleteTarget && <Modal title="캐릭터 삭제" onClose={() => setDeleteTarget("")} closeDisabled={busy} backgroundable={false}>
      <div className="illust-form"><p><strong>{deleteTarget}</strong>의 캐릭터 정보와 모든 이미지를 삭제합니다.</p><IllustrationFeedback error={deleteError} />
        <div className="illust-actions"><button type="button" className="button" disabled={busy} onClick={() => setDeleteTarget("")}>취소</button><button type="button" className="button danger" disabled={busy || readOnly} onClick={() => void removeCharacter()}>{busy ? "삭제 중…" : "삭제 확인"}</button></div>
      </div>
    </Modal>}
    {modeModalOpen && (
      <AutoRepresentativeModeModal
        title="자동 대표 설정 방식 선택"
        description={`선택한 ${applicable.length}명(${applicableProfileTotal}개 프로필)의 대표 이미지를 어떤 모델로 선정할지 선택하세요.`}
        needsModel={applicableNeedsModel}
        decisionConfigured={decisionConfigured}
        decisionModel={decisionModel}
        decisionReason={decisionReason}
        legacyConfigured={legacyConfigured}
        legacySettingsPath="LLM API 관리 → 외부 LLM 분기 → 삽화 봇 만들기 → 자동 대표 설정"
        onCancel={() => setModeModalOpen(false)}
        onConfirm={mode => {
          setModeModalOpen(false);
          void run(mode);
        }}
      />
    )}
    {preview && <Modal title={preview.filename} onClose={() => setPreview(null)} backgroundable={false} className="illust-lightbox-modal"><img className="illust-asset-preview" src={api.media(preview.url)} alt={preview.filename} /></Modal>}
  </>;
}
