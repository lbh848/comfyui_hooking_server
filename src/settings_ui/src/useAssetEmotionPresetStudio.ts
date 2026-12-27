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
  label: string;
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
  completed: number;
  total: number;
  error: string;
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
}

const STUDIO_URL = "asset/emotion-preset-studio";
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
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const mountedRef = useRef(true);
  useEffect(() => () => { mountedRef.current = false; }, []);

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
          setSession(next);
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

  async function postAction<T = Record<string, unknown>>(payload: Record<string, unknown>): Promise<T | null> {
    setBusy(true);
    setError("");
    try {
      const result = await assetRequest(STUDIO_URL, payload) as T & { session?: StudioSession; sessions?: StudioSessionSummary[] };
      if (!mountedRef.current) return null;
      if (result.sessions) setSessions(result.sessions);
      if (result.session) {
        setSession(result.session);
        setSessionId(result.session.id);
      }
      return result;
    } catch (cause) {
      if (mountedRef.current) setError(cause instanceof Error ? cause.message : "요청을 처리하지 못했습니다.");
      return null;
    } finally {
      if (mountedRef.current) setBusy(false);
    }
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
    if (res?.session) onNotify(`새 작업실 ‘${res.session.name}’을(를) 만들었습니다.`);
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

  async function updateSession(patch: Record<string, unknown>) {
    if (!session) return null;
    const res = await postAction<{ session: StudioSession }>({
      action: "update_session",
      session_id: session.id,
      ...patch,
    });
    return res?.session || null;
  }

  async function uploadOriginals(files: File[]) {
    if (!session) throw new Error("작업실을 먼저 만드세요.");
    setBusy(true);
    setError("");
    try {
      const res = await uploadStudioImages(session.id, files);
      if (mountedRef.current) {
        setSession(res.session);
        onNotify(`원본 이미지 ${res.created_ids.length}장을 등록했습니다.`);
      }
      return res;
    } catch (cause) {
      if (mountedRef.current) setError(cause instanceof Error ? cause.message : "이미지 업로드 실패");
      return null;
    } finally {
      if (mountedRef.current) setBusy(false);
    }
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
    });
  }

  async function deleteItem(itemId: string) {
    if (!session) return null;
    return await postAction<{ session: StudioSession }>({
      action: "delete_item",
      session_id: session.id,
      item_id: itemId,
    });
  }

  async function setApproval(itemIds: string[], approval: StudioApproval) {
    if (!session || !itemIds.length) return null;
    return await postAction<{ session: StudioSession }>({
      action: "set_approval",
      session_id: session.id,
      item_ids: itemIds,
      approval,
    });
  }

  async function restoreHistory(itemId: string, historyId: string) {
    if (!session) return null;
    const res = await postAction<{ session: StudioSession }>({
      action: "restore_history",
      session_id: session.id,
      item_id: itemId,
      history_id: historyId,
    });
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
    setSession(updated.session);
    return updated.session;
  }

  async function runGenerationAction(
    action: "run_pipeline" | "generate" | "inspect",
    itemIds?: string[],
    overridePrompt?: string,
    options?: { planRequest?: string; appendFromText?: boolean },
  ) {
    if (!session) return null;
    setBusy(true);
    setError("");
    try {
      const current = await syncPromptIfNeeded(session, overridePrompt);
      const template = action === "inspect" ? undefined : await buildTemplate(current);
      const cleanPlan = options?.planRequest?.trim();
      const res = await assetRequest(STUDIO_URL, {
        action,
        session_id: current.id,
        ...(itemIds?.length ? { item_ids: itemIds } : {}),
        ...(cleanPlan ? { plan_request: cleanPlan } : {}),
        ...(options?.appendFromText ? { append_from_text: true } : {}),
        ...(template ? { generation_job: template } : {}),
      }) as { session: StudioSession };
      if (mountedRef.current) setSession(res.session);
      return res;
    } catch (cause) {
      if (mountedRef.current) setError(cause instanceof Error ? cause.message : "작업을 시작하지 못했습니다.");
      return null;
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  }

  async function aiEditItem(itemId: string, instruction: string, regenerate = true, overridePrompt?: string) {
    if (!session || !instruction.trim()) return null;
    setBusy(true);
    setError("");
    try {
      const current = await syncPromptIfNeeded(session, overridePrompt);
      const template = regenerate ? await buildTemplate(current) : undefined;
      const res = await assetRequest(STUDIO_URL, {
        action: "ai_edit_item",
        session_id: current.id,
        item_id: itemId,
        instruction: instruction.trim(),
        regenerate,
        ...(template ? { generation_job: template } : {}),
      }) as { session: StudioSession };
      if (mountedRef.current) setSession(res.session);
      return res;
    } catch (cause) {
      if (mountedRef.current) setError(cause instanceof Error ? cause.message : "개별 수정을 요청하지 못했습니다.");
      return null;
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  }

  async function batchAiEdit(
    edits: Array<{ item_id: string; instruction: string }>,
    regenerate = true,
    overridePrompt?: string,
  ) {
    if (!session) return null;
    const cleaned = edits
      .map(entry => ({ item_id: entry.item_id, instruction: entry.instruction.trim() }))
      .filter(entry => entry.item_id && entry.instruction);
    if (!cleaned.length) return null;
    setBusy(true);
    setError("");
    try {
      const current = await syncPromptIfNeeded(session, overridePrompt);
      const template = regenerate ? await buildTemplate(current) : undefined;
      const res = await assetRequest(STUDIO_URL, {
        action: "batch_ai_edit",
        session_id: current.id,
        edits: cleaned,
        regenerate,
        ...(template ? { generation_job: template } : {}),
      }) as { session: StudioSession };
      if (mountedRef.current) setSession(res.session);
      return res;
    } catch (cause) {
      if (mountedRef.current) setError(cause instanceof Error ? cause.message : "일괄 수정 요청을 처리하지 못했습니다.");
      return null;
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  }

  async function cancelRun() {
    if (!session) return null;
    return await postAction<{ session: StudioSession }>({
      action: "cancel",
      session_id: session.id,
    });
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

  async function commitPresets(payload: {
    groupName: string;
    namePrefix: string;
    targetMode: "approved" | "selected" | "all";
    itemIds?: string[];
    overwrite: boolean;
    createChainPreset: boolean;
    chainName: string;
  }) {
    if (!session) return null;
    return await postAction<{
      saved_count: number;
      saved_names: string[];
      group: string;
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
    error,
    setError,
    loadSessions,
    selectSession,
    createSession,
    deleteSession,
    updateSession,
    uploadOriginals,
    addItem,
    updateItem,
    deleteItem,
    setApproval,
    restoreHistory,
    runDraft,
    runGenerationAction,
    aiEditItem,
    batchAiEdit,
    cancelRun,
    resetItems,
    commitPresets,
  };
}
