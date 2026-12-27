import { useCallback, useEffect, useRef, useState } from "react";
import {
  assetRequest,
  assetStyleValues,
  buildAssetRequest,
  copyAssetCharacterSettings,
  loadAssetCharacterSettings,
  newAssetSlot,
  requireAssetStylePreset,
  type AssetRecord,
} from "./asset";

export type StudioModelFamily = "anima" | "moss";
export type StudioMode = "reference" | "prompt";
export type StudioApproval = "pending" | "approved" | "rejected";
export type StudioStatus = "draft" | "drafting" | "generating" | "inspecting" | "refining" | "ready" | "error";

export interface StudioSessionSummary {
  id: string;
  name: string;
  group_name: string;
  character: string;
  model_family: StudioModelFamily;
  studio_mode?: StudioMode;
  item_count: number;
  approved_count: number;
  updated_at: string;
  running: boolean;
}

export interface StudioAiReview {
  verdict: "pass" | "refine";
  score: number;
  summary: string;
  issues: string[];
  round: number;
  user_instruction_satisfied?: boolean;
  verified_instruction?: string;
  anatomy_ok?: boolean;
  anatomy_check?: string;
}

export interface StudioHistoryEntry {
  id: string;
  created_at: string;
  round: number;
  kind: "initial" | "auto_refine" | "manual_regen";
  prompt_snapshot: { tags?: string[]; text?: string; framing?: string };
  ai_review: StudioAiReview | null;
  image_url: string;
}

export interface StudioItem {
  id: string;
  name: string;
  emotion_name: string;
  label: string;
  custom_label?: string;
  intent: string;
  source_kind: "image" | "text";
  original_image: { id: string; name: string; url: string } | null;
  tags: string[];
  text: string;
  framing: string;
  user_notes?: string[];
  drafted_user_prompt_hash?: string;
  tag_warnings: string[];
  prompt_dirty: boolean;
  status: StudioStatus;
  approval: StudioApproval;
  ai_review: StudioAiReview | null;
  history: StudioHistoryEntry[];
  active_history_id: string;
  error: string;
}

export interface StudioRunState {
  running: boolean;
  cancel_requested: boolean;
  stage: string;
  current_item_id: string;
  active_item_ids?: string[];
  completed: number;
  total: number;
  error: string;
}

export interface StudioPendingMessage {
  id: string;
  kind?: "edit" | "regenerate" | null;
  item_id: string;
  instruction: string;
  record_note: boolean;
  created_at: string;
  paused: boolean;
}

export interface StudioCommitOptions {
  groupName: string;
  namePrefix: string;
  targetMode: "approved" | "selected" | "all";
  itemIds?: string[];
  overwrite: boolean;
}

export interface StudioCommitPreview {
  example: string;
  same_group: Array<{ name: string; group: string }>;
  other_groups: Array<{ name: string; group: string }>;
}

export interface StudioSession {
  id: string;
  name: string;
  group_name: string;
  character: string;
  style_preset_id: string;
  model_family: StudioModelFamily;
  studio_mode: StudioMode;
  reference_image_names?: string[];
  user_prompt: string;
  user_prompt_hash?: string;
  auto_refine_rounds: number;
  created_at: string;
  updated_at: string;
  revision: number;
  last_assistant_message: string;
  run_state: StudioRunState;
  items: StudioItem[];
  common_name_prefix?: string;
  pending_messages?: StudioPendingMessage[];
}

const STUDIO_URL = "asset/emotion-preset-studio";
const SESSION_SCOPE = "session";
const UPLOAD_CHUNK_MAX_FILES = 20;
const UPLOAD_CHUNK_MAX_BYTES = 40 * 1024 * 1024;

async function uploadStudioImages(sessionId: string, files: File[]): Promise<{ session: StudioSession; created_ids: string[] }> {
  const chunks: File[][] = [];
  let currentChunk: File[] = [];
  let currentBytes = 0;
  for (const file of files) {
    if (
      currentChunk.length > 0
      && (currentChunk.length >= UPLOAD_CHUNK_MAX_FILES || currentBytes + file.size > UPLOAD_CHUNK_MAX_BYTES)
    ) {
      chunks.push(currentChunk);
      currentChunk = [];
      currentBytes = 0;
    }
    currentChunk.push(file);
    currentBytes += file.size;
  }
  if (currentChunk.length > 0) chunks.push(currentChunk);

  let latestSession: StudioSession | null = null;
  const createdIds: string[] = [];
  for (const chunk of chunks) {
    const form = new FormData();
    form.append("session_id", sessionId);
    for (const file of chunk) {
      form.append("image", file, file.name || "emotion.png");
    }
    const payload = await assetRequest(`${STUDIO_URL}/upload`, form) as { session: StudioSession; created_ids: string[] };
    latestSession = payload.session;
    createdIds.push(...(payload.created_ids || []));
  }
  if (!latestSession) throw new Error("업로드할 이미지 파일을 선택하세요.");
  return { session: latestSession, created_ids: createdIds };
}

function itemScope(itemId: string) {
  return `item:${itemId}`;
}

export function useAssetEmotionPresetStudio({
  active,
  onNotify,
  onFlushPendingPresets,
}: {
  active: boolean;
  onNotify: (message: string) => void;
  onFlushPendingPresets?: (stylePresetId: string, character: string) => Promise<void>;
}) {
  const [sessions, setSessions] = useState<StudioSessionSummary[]>([]);
  const [sessionId, setSessionId] = useState<string>(() => {
    try { return localStorage.getItem("comfy-emotion-studio-session") || ""; }
    catch { return ""; }
  });
  const [session, setSession] = useState<StudioSession | null>(null);
  const [loading, setLoading] = useState(false);
  const [pendingScopes, setPendingScopes] = useState<Record<string, number>>({});
  const [error, setError] = useState("");
  const mountedRef = useRef(true);
  useEffect(() => () => { mountedRef.current = false; }, []);
  const busy = !!pendingScopes[SESSION_SCOPE];
  const running = !!session?.run_state?.running;

  function isItemBusy(itemId: string) {
    return !!pendingScopes[itemScope(itemId)];
  }

  // Requests are counted per scope, so one finishing early cannot release another that is still open.
  async function withScopes<T>(scopes: string[], run: () => Promise<T>): Promise<T> {
    const shift = (delta: number) => setPendingScopes(prev => {
      const next = { ...prev };
      for (const scope of scopes) {
        const count = (next[scope] || 0) + delta;
        if (count > 0) next[scope] = count;
        else delete next[scope];
      }
      return next;
    });
    shift(1);
    try {
      return await run();
    } finally {
      if (mountedRef.current) shift(-1);
    }
  }

  // Overlapping responses can arrive out of order or after another session was opened.
  function applySession(next: StudioSession) {
    setSession(prev => prev && (prev.id !== next.id || next.revision < prev.revision) ? prev : next);
  }

  useEffect(() => {
    try {
      if (sessionId) localStorage.setItem("comfy-emotion-studio-session", sessionId);
      else localStorage.removeItem("comfy-emotion-studio-session");
    } catch { /* ignore storage errors */ }
  }, [sessionId]);

  const loadSessions = useCallback(async (preferredId?: string) => {
    setLoading(true);
    setError("");
    try {
      const result = await assetRequest(STUDIO_URL) as { sessions: StudioSessionSummary[] };
      if (!mountedRef.current) return;
      const list = result.sessions || [];
      setSessions(list);
      const nextId = preferredId && list.some(s => s.id === preferredId)
        ? preferredId
        : (sessionId && list.some(s => s.id === sessionId) ? sessionId : (list[0]?.id || ""));
      setSessionId(nextId);
      if (nextId) {
        const detail = await assetRequest(`${STUDIO_URL}?session_id=${encodeURIComponent(nextId)}`) as { session: StudioSession };
        if (mountedRef.current) setSession(detail.session);
      } else {
        setSession(null);
      }
    } catch (cause) {
      if (mountedRef.current) setError(cause instanceof Error ? cause.message : "작업실 목록을 불러오지 못했습니다.");
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }, [sessionId]);

  const selectSession = useCallback(async (id: string) => {
    setSessionId(id);
    if (!id) { setSession(null); return; }
    setLoading(true);
    setError("");
    try {
      const detail = await assetRequest(`${STUDIO_URL}?session_id=${encodeURIComponent(id)}`) as { session: StudioSession };
      if (mountedRef.current) setSession(detail.session);
    } catch (cause) {
      if (mountedRef.current) setError(cause instanceof Error ? cause.message : "작업실을 불러오지 못했습니다.");
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (active) void loadSessions();
  }, [active]);

  useEffect(() => {
    if (!active || !session?.id || !session.run_state?.running) return;
    const targetId = session.id;
    const timer = window.setInterval(() => {
      void assetRequest(`${STUDIO_URL}?session_id=${encodeURIComponent(targetId)}`)
        .then(result => {
          const next = (result as { session: StudioSession }).session;
          if (!mountedRef.current || next.id !== targetId) return;
          applySession(next);
          setSessions(prev => prev.map(entry => entry.id === next.id ? {
            ...entry,
            item_count: next.items.length,
            approved_count: next.items.filter(item => item.approval === "approved").length,
            running: !!next.run_state?.running,
            updated_at: next.updated_at,
          } : entry));
        })
        .catch(() => { /* retry on next tick */ });
    }, 1500);
    return () => window.clearInterval(timer);
  }, [active, session?.id, session?.run_state?.running]);

  async function postAction<T = Record<string, unknown>>(
    payload: Record<string, unknown>,
    scopes: string[] = [SESSION_SCOPE],
  ): Promise<T | null> {
    return withScopes(scopes, async () => {
      setError("");
      try {
        const result = await assetRequest(STUDIO_URL, payload) as T & { session?: StudioSession; sessions?: StudioSessionSummary[] };
        if (!mountedRef.current) return null;
        if (result.sessions) setSessions(result.sessions);
        if (result.session) applySession(result.session);
        return result;
      } catch (cause) {
        if (mountedRef.current) setError(cause instanceof Error ? cause.message : "요청을 처리하지 못했습니다.");
        return null;
      }
    });
  }

  async function buildTemplate(target: StudioSession): Promise<AssetRecord> {
    if (!target.character) throw new Error("테스트할 캐릭터를 먼저 선택하세요.");
    if (!target.style_preset_id) throw new Error("테스트할 그림체 프리셋을 먼저 선택하세요.");
    await onFlushPendingPresets?.(target.style_preset_id, target.character);
    const [tagsData, modelsData, stylesData] = await Promise.all([
      assetRequest("asset_mode/tags"),
      assetRequest("asset/presets"),
      assetRequest("asset/style-presets"),
    ]);
    const selectedStyle = requireAssetStylePreset({ asset_style_preset_id: target.style_preset_id }, stylesData);
    const loadedValues = loadAssetCharacterSettings(target.character, tagsData).values;
    const slotInput: AssetRecord = newAssetSlot({
      ...assetStyleValues(selectedStyle),
      ...copyAssetCharacterSettings({}, loadedValues).values,
      character: target.character,
      asset_style_preset_id: selectedStyle.id,
      asset_model_preset_id: modelsData.active_id || "",
      appearance: "",
      outfit: "",
      expression: "",
      raw_appearance_tags: [],
      raw_outfit_tags: [],
      raw_expression_tags: [],
      natural_language: "",
      natural_language_preset: "",
    });
    return await buildAssetRequest(slotInput, tagsData, modelsData, stylesData);
  }

  async function createSession(input: { name: string; groupName: string; character: string; stylePresetId: string; modelFamily: StudioModelFamily; studioMode: StudioMode; userPrompt: string; autoRefineRounds: number }) {
    const res = await postAction<{ session: StudioSession; sessions: StudioSessionSummary[] }>({
      action: "create_session",
      name: input.name,
      group_name: input.groupName,
      character: input.character,
      style_preset_id: input.stylePresetId,
      model_family: input.modelFamily,
      studio_mode: input.studioMode,
      user_prompt: input.userPrompt,
      auto_refine_rounds: input.autoRefineRounds,
    });
    if (res?.session) {
      setSession(res.session);
      setSessionId(res.session.id);
      onNotify(`새 작업실 ‘${res.session.name}’을(를) 만들었습니다.`);
    }
    return res?.session || null;
  }

  async function deleteSession(id: string) {
    const res = await postAction<{ deleted: boolean; sessions: StudioSessionSummary[] }>({
      action: "delete_session",
      session_id: id,
    });
    if (res?.deleted) {
      const nextList = res.sessions || [];
      setSessions(nextList);
      if (sessionId === id) {
        const nextId = nextList[0]?.id || "";
        setSessionId(nextId);
        if (nextId) await selectSession(nextId);
        else setSession(null);
      }
      onNotify("작업실을 삭제했습니다.");
    }
  }

  async function updateSession(patch: Record<string, unknown>, scopes?: string[]) {
    if (!session) return null;
    const res = await postAction<{ session: StudioSession }>({
      action: "update_session",
      session_id: session.id,
      ...patch,
    }, scopes);
    return res?.session || null;
  }

  // Saved when the field loses focus; must not disable the control the user is clicking next.
  function saveUserPrompt(userPrompt: string) {
    return updateSession({ user_prompt: userPrompt }, ["prompt"]);
  }

  async function uploadOriginals(files: File[]) {
    if (!session) throw new Error("작업실을 먼저 만드세요.");
    return withScopes([SESSION_SCOPE], async () => {
      setError("");
      try {
        const res = await uploadStudioImages(session.id, files);
        if (mountedRef.current) {
          applySession(res.session);
          onNotify(`원본 이미지 ${res.created_ids.length}장을 등록했습니다.`);
        }
        return res;
      } catch (cause) {
        if (mountedRef.current) setError(cause instanceof Error ? cause.message : "이미지 업로드 실패");
        return null;
      }
    });
  }

  async function addItem(input: { name: string; label?: string; intent?: string }) {
    if (!session) return null;
    return await postAction<{ session: StudioSession; item_id: string }>({
      action: "add_item",
      session_id: session.id,
      ...input,
    });
  }

  async function updateItem(itemId: string, patch: Record<string, unknown>) {
    if (!session) return null;
    return await postAction<{ session: StudioSession }>({
      action: "update_item",
      session_id: session.id,
      item_id: itemId,
      ...patch,
    }, [itemScope(itemId)]);
  }

  async function deleteItem(itemId: string) {
    if (!session) return null;
    return await postAction<{ session: StudioSession }>({
      action: "delete_item",
      session_id: session.id,
      item_id: itemId,
    }, [itemScope(itemId)]);
  }

  async function setApproval(itemIds: string[], approval: StudioApproval) {
    if (!session || !itemIds.length) return null;
    return await postAction<{ session: StudioSession }>({
      action: "set_approval",
      session_id: session.id,
      item_ids: itemIds,
      approval,
    }, itemIds.map(itemScope));
  }

  async function restoreHistory(itemId: string, historyId: string) {
    if (!session) return null;
    const res = await postAction<{ session: StudioSession }>({
      action: "restore_history",
      session_id: session.id,
      item_id: itemId,
      history_id: historyId,
    }, [itemScope(itemId)]);
    if (res) onNotify("선택한 테스트 생성본으로 복원했습니다.");
    return res;
  }

  async function runDraft(options?: { itemIds?: string[]; appendFromText?: boolean; userPrompt?: string; planRequest?: string }) {
    if (!session) return null;
    if (options?.userPrompt !== undefined && options.userPrompt !== session.user_prompt) {
      await updateSession({ user_prompt: options.userPrompt });
    }
    const cleanPlan = options?.planRequest?.trim();
    return await postAction<{ session: StudioSession }>({
      action: "draft",
      session_id: session.id,
      ...(options?.itemIds?.length ? { item_ids: options.itemIds } : {}),
      append_from_text: !!options?.appendFromText,
      ...(cleanPlan ? { plan_request: cleanPlan } : {}),
    });
  }

  async function syncPromptIfNeeded(current: StudioSession, overridePrompt?: string): Promise<StudioSession> {
    if (overridePrompt === undefined || overridePrompt === current.user_prompt) return current;
    const updated = await assetRequest(STUDIO_URL, {
      action: "update_session",
      session_id: current.id,
      user_prompt: overridePrompt,
    }) as { session: StudioSession };
    applySession(updated.session);
    return updated.session;
  }

  async function launch(
    scopes: string[],
    overridePrompt: string | undefined,
    needsTemplate: boolean,
    payload: Record<string, unknown>,
    failureMessage: string,
    beforeSend?: () => Promise<boolean>,
  ) {
    if (!session) return null;
    return withScopes(scopes, async () => {
      setError("");
      try {
        // Runs inside the same scopes, so the slot stays busy between the two requests.
        if (beforeSend && !await beforeSend()) return null;
        // A running job keeps using the saved common prompt, so leave it alone.
        const current = running ? session : await syncPromptIfNeeded(session, overridePrompt);
        const template = needsTemplate ? await buildTemplate(current) : undefined;
        const res = await assetRequest(STUDIO_URL, {
          session_id: current.id,
          ...payload,
          ...(template ? { generation_job: template } : {}),
        }) as { session: StudioSession };
        if (mountedRef.current) applySession(res.session);
        return res;
      } catch (cause) {
        if (mountedRef.current) setError(cause instanceof Error ? cause.message : failureMessage);
        return null;
      }
    });
  }

  async function runGenerationAction(
    action: "run_pipeline" | "generate" | "inspect",
    itemIds?: string[],
    overridePrompt?: string,
    options?: { planRequest?: string; appendFromText?: boolean },
  ) {
    const cleanPlan = options?.planRequest?.trim();
    return launch([SESSION_SCOPE], overridePrompt, action !== "inspect", {
      action,
      ...(itemIds?.length ? { item_ids: itemIds } : {}),
      ...(cleanPlan ? { plan_request: cleanPlan } : {}),
      ...(options?.appendFromText ? { append_from_text: true } : {}),
    }, "작업을 시작하지 못했습니다.");
  }

  // During a run the server queues the request instead of starting one, so only the affected cards wait.
  function editScopes(itemIds: string[]) {
    return [...(running ? [] : [SESSION_SCOPE]), ...itemIds.map(itemScope)];
  }

  // Render the current prompt once more with a new seed; the prompt itself is left alone.
  async function regenerateItem(itemId: string, overridePrompt?: string) {
    return launch(editScopes([itemId]), overridePrompt, true, {
      action: "generate",
      item_ids: [itemId],
      new_seed: true,
    }, "이미지 생성을 요청하지 못했습니다.");
  }

  async function aiEditItem(
    itemId: string,
    instruction: string,
    regenerate = true,
    overridePrompt?: string,
    options?: { recordNote?: boolean; beforeSend?: () => Promise<boolean> },
  ) {
    if (!instruction.trim()) return null;
    return launch(editScopes([itemId]), overridePrompt, regenerate, {
      action: "ai_edit_item",
      item_id: itemId,
      instruction: instruction.trim(),
      regenerate,
      record_note: options?.recordNote !== false,
    }, "개별 수정을 요청하지 못했습니다.", options?.beforeSend);
  }

  async function batchAiEdit(
    edits: Array<{ item_id: string; instruction: string }>,
    regenerate = true,
    overridePrompt?: string,
  ) {
    const cleaned = edits
      .map(entry => ({ item_id: entry.item_id, instruction: entry.instruction.trim() }))
      .filter(entry => entry.item_id && entry.instruction);
    if (!cleaned.length) return null;
    return launch(editScopes(cleaned.map(entry => entry.item_id)), overridePrompt, regenerate, {
      action: "batch_ai_edit",
      edits: cleaned,
      regenerate,
    }, "일괄 수정 요청을 처리하지 못했습니다.");
  }

  async function resumePending(overridePrompt?: string) {
    return launch([SESSION_SCOPE], overridePrompt, true, { action: "resume_pending" }, "대기 요청을 다시 시작하지 못했습니다.");
  }

  async function cancelPendingMessage(message: StudioPendingMessage) {
    if (!session) return null;
    return await postAction<{ session: StudioSession }>({
      action: "cancel_pending_message",
      session_id: session.id,
      message_id: message.id,
    }, [itemScope(message.item_id)]);
  }

  async function cancelRun() {
    if (!session) return null;
    return await postAction<{ session: StudioSession }>({
      action: "cancel",
      session_id: session.id,
    }, ["cancel"]);
  }

  async function resetItems(payload: {
    scope: "results_and_drafts" | "generated_only";
    itemIds?: string[];
    keepApproved?: boolean;
  }) {
    if (!session) return null;
    const res = await postAction<{ session: StudioSession; sessions: StudioSessionSummary[]; reset_count: number }>({
      action: "reset_items",
      session_id: session.id,
      scope: payload.scope,
      ...(payload.itemIds?.length ? { item_ids: payload.itemIds } : {}),
      keep_approved: !!payload.keepApproved,
    });
    if (res) {
      onNotify(
        payload.scope === "results_and_drafts"
          ? `슬롯 ${res.reset_count}개의 초안과 생성 결과를 초기화했습니다. (원본 이미지 유지)`
          : `슬롯 ${res.reset_count}개의 생성 이미지·검수 기록을 초기화했습니다. (프롬프트·원본 유지)`,
      );
    }
    return res;
  }

  // The server owns the naming rule, so names and overwrites are the ones a save would really produce.
  async function previewCommit(options: StudioCommitOptions): Promise<StudioCommitPreview> {
    return await assetRequest(STUDIO_URL, {
      action: "preview_commit",
      session_id: session?.id,
      group_name: options.groupName,
      name_prefix: options.namePrefix,
      target_mode: options.targetMode,
      item_ids: options.itemIds || [],
      overwrite: options.overwrite,
    }) as StudioCommitPreview;
  }

  async function commitPresets(payload: StudioCommitOptions & {
    createChainPreset: boolean;
    chainName: string;
  }) {
    if (!session) return null;
    return await postAction<{
      saved_count: number;
      saved_names: string[];
      group: string;
      asset_images?: {
        added: number;
        existing: number;
        failed: Array<{ name: string; error: string }>;
        representative_conflicts: string[];
      };
      chain_preset?: { success: boolean; error?: string } | null;
      session: StudioSession;
    }>({
      action: "commit",
      session_id: session.id,
      group_name: payload.groupName,
      name_prefix: payload.namePrefix,
      target_mode: payload.targetMode,
      item_ids: payload.itemIds || [],
      overwrite: payload.overwrite,
      create_chain_preset: payload.createChainPreset,
      chain_name: payload.chainName,
    });
  }

  return {
    sessions,
    session,
    loading,
    busy,
    isItemBusy,
    cancelling: !!pendingScopes.cancel,
    error,
    setError,
    loadSessions,
    selectSession,
    createSession,
    deleteSession,
    updateSession,
    saveUserPrompt,
    uploadOriginals,
    addItem,
    updateItem,
    deleteItem,
    setApproval,
    restoreHistory,
    runDraft,
    runGenerationAction,
    regenerateItem,
    aiEditItem,
    batchAiEdit,
    resumePending,
    cancelPendingMessage,
    cancelRun,
    resetItems,
    previewCommit,
    commitPresets,
  };
}
