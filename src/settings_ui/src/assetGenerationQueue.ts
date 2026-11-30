export type AssetQueueWorkspace = "asset" | "bg_asset";
type AssetQueueItem = {
  id: string; type: string; status: string; label?: string; progress?: number;
  error?: string | null; completed_at?: number | null;
  batch_id?: string | null;
  params?: {
    asset_workspace?: string;
    body?: { asset_chain_slot_id?: string; asset_workspace?: string; character?: string };
    source?: string;
    image?: { character?: string; outfit?: string; expression?: string; filename?: string };
  };
  progress_detail?: { value?: number; max?: number; message?: string };
};
export type AssetQueueState = { items: AssetQueueItem[]; paused?: boolean };

export type AssetChainCharacterProgress = {
  state: "running" | "pending" | "completed";
  runningCount: number;
  pendingCount: number;
  completedCount: number;
  failedCount: number;
  totalCount: number;
  percent: number | null;
  label: string;
  detail: string;
  title: string;
};

export function matchesAssetQueueWorkspace(item: AssetQueueItem, workspace: AssetQueueWorkspace = "asset"): boolean {
  const itemWorkspace = item.params?.body?.asset_workspace || item.params?.asset_workspace || "asset";
  return workspace === "bg_asset" ? itemWorkspace === "bg_asset" : itemWorkspace !== "bg_asset";
}

export function assetQueueItemCharacter(item: AssetQueueItem): string {
  const fromBody = item.params?.body?.character?.trim();
  if (fromBody) return fromBody;
  const label = typeof item.label === "string" ? item.label.trim() : "";
  const slash = label.indexOf("/");
  if (slash > 0) return label.slice(0, slash).trim();
  return "";
}

export function assetChainGenerationStatus(state: AssetQueueState | null, workspace: AssetQueueWorkspace = "asset") {
  const slots = new Map<string, AssetQueueItem[]>();
  for (const item of state?.items || []) {
    const id = item.params?.body?.asset_chain_slot_id;
    if (item.type !== "asset_generation" || item.status !== "processing" || !id || !matchesAssetQueueWorkspace(item, workspace)) continue;
    const items = slots.get(id) || [];
    items.push(item);
    slots.set(id, items);
  }
  return new Map([...slots].map(([id, items]) => {
    const characters = [...new Set(items.map(assetQueueItemCharacter).filter(Boolean))];
    return [id, { ...assetGenerationStatus({ items }, workspace), characters }];
  }));
}

export function assetChainGeneratingCharacters(state: AssetQueueState | null, workspace: AssetQueueWorkspace = "asset") {
  const byCharacter = new Map<string, AssetQueueItem[]>();
  for (const item of state?.items || []) {
    const slotId = item.params?.body?.asset_chain_slot_id;
    const character = assetQueueItemCharacter(item);
    if (item.type !== "asset_generation" || item.status !== "processing" || !slotId || !character || !matchesAssetQueueWorkspace(item, workspace)) continue;
    const items = byCharacter.get(character) || [];
    items.push(item);
    byCharacter.set(character, items);
  }
  return new Map([...byCharacter].map(([character, items]) => [character, assetGenerationStatus({ items }, workspace)]));
}

export function assetChainCharacterProgress(
  state: AssetQueueState | null,
  slotIds: Iterable<string>,
  workspace: AssetQueueWorkspace = "asset",
): Map<string, AssetChainCharacterProgress> {
  const slotIdSet = new Set(slotIds);
  const matching = (state?.items || []).filter(item => {
    const slotId = item.params?.body?.asset_chain_slot_id;
    if (item.type !== "asset_generation" || !slotId || !matchesAssetQueueWorkspace(item, workspace)) return false;
    if (slotIdSet.size > 0 && !slotIdSet.has(slotId)) return false;
    return !!assetQueueItemCharacter(item);
  });
  const activeItems = matching.filter(item => item.status === "processing" || item.status === "pending" || item.status === "waiting");
  if (!activeItems.length) return new Map();

  const activeBatchIds = new Set(activeItems.map(item => item.batch_id).filter((id): id is string => typeof id === "string" && !!id));
  const scopedItems = activeBatchIds.size > 0
    ? matching.filter(item => (item.batch_id && activeBatchIds.has(item.batch_id)) || item.status === "processing" || item.status === "pending" || item.status === "waiting")
    : activeItems;

  const grouped = new Map<string, AssetQueueItem[]>();
  for (const item of scopedItems) {
    const character = assetQueueItemCharacter(item);
    if (!character) continue;
    const list = grouped.get(character) || [];
    list.push(item);
    grouped.set(character, list);
  }

  const result = new Map<string, AssetChainCharacterProgress>();
  for (const [character, items] of grouped) {
    const running = items.filter(item => item.status === "processing");
    const pending = items.filter(item => item.status === "pending" || item.status === "waiting");
    const completed = items.filter(item => item.status === "completed");
    const failed = items.filter(item => item.status === "failed");
    const status = running.length ? assetGenerationStatus({ items: running }, workspace) : null;
    const progressState: AssetChainCharacterProgress["state"] = running.length > 0
      ? "running"
      : pending.length > 0
        ? "pending"
        : "completed";
    result.set(character, {
      state: progressState,
      runningCount: running.length,
      pendingCount: pending.length,
      completedCount: completed.length,
      failedCount: failed.length,
      totalCount: running.length + pending.length + completed.length + failed.length,
      percent: status?.percent ?? null,
      label: status?.label || "",
      detail: status?.detail || "",
      title: status?.title || items.map(item => item.label || character).slice(0, 5).join("\n"),
    });
  }
  return result;
}

export function assetGenerationStatus(state: AssetQueueState, workspace: AssetQueueWorkspace = "asset") {
  const assets = state.items.filter(item => item.type === "asset_generation" && matchesAssetQueueWorkspace(item, workspace));
  const pending = assets.filter(item => item.status === "pending" || item.status === "waiting").length;
  const running = assets.filter(item => item.status === "processing");
  const current = running[0];
  const step = current?.progress_detail?.value;
  const total = current?.progress_detail?.max;
  const hasSteps = typeof step === "number" && Number.isFinite(step) && typeof total === "number" && Number.isFinite(total) && total > 0;
  const completed = hasSteps ? Math.max(0, Math.min(total, step)) : 0;
  const percent = hasSteps ? Math.floor(completed / total * 100)
    : current && Number.isFinite(current.progress) && current.progress! > 0 ? Math.min(100, Math.floor(current.progress!)) : null;
  const label = current ? `${running.length > 1 ? `${running.length}개 · ` : ""}${percent === null ? "준비 중" : `생성 ${percent}%`}` : "";
  const detail = current && hasSteps
    ? completed < total ? `${completed}/${total} · ${total - completed}단계 남음` : "후속 처리 중"
    : "";
  return { pending, running: running.length, percent, label, detail, paused: !!state.paused,
    title: running.map(item => item.label || "에셋 생성").join("\n") };
}
