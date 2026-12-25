import { assetModelPreset, assetPresetFields, copyAssetCharacterSettings, copyAssetStyleSettings, getAssetPresetValues, loadAssetCharacterSettings, newAssetSlot, type AssetRecord, type AssetSettingsSection } from "./asset";

export const assetBatchSkip = "__asset_batch_skip__";
export const ASSET_CHAIN_GROUP_OTHER = "__other__";

export type AssetChainBulkFieldKey = "expression" | "outfit" | "background_preset" | "natural_language_preset";

export const assetChainBulkFields: { key: AssetChainBulkFieldKey; label: string; category: string; rawKey?: string }[] = [
  { key: "expression", label: "표정·구도", category: "expressions", rawKey: "raw_expression_tags" },
  { key: "outfit", label: "복장", category: "outfits", rawKey: "raw_outfit_tags" },
  { key: "background_preset", label: "배경", category: "background_presets", rawKey: "raw_background_tags" },
  { key: "natural_language_preset", label: "자연어 프리셋", category: "natural_language_presets" },
];

export function isAssetChainSlotEnabled(slot: AssetRecord): boolean {
  return slot.disabled !== true;
}

export function setAssetChainSlotEnabled(slot: AssetRecord, enabled: boolean): AssetRecord {
  if (enabled) {
    if (!("disabled" in slot)) return slot;
    const next = { ...slot };
    delete next.disabled;
    return next;
  }
  return slot.disabled === true ? slot : { ...slot, disabled: true };
}

export function serializeAssetChainSlots(
  chains: AssetRecord[],
  options?: { activeOnly?: boolean; forceActive?: boolean },
): AssetRecord[] {
  const source = options?.activeOnly ? chains.filter(isAssetChainSlotEnabled) : chains;
  return source.map(slot => {
    const next = { ...slot };
    delete next._id;
    if (options?.activeOnly || options?.forceActive || next.disabled !== true) delete next.disabled;
    return next;
  });
}

export function extractAssetChainGroup(name: string): string {
  const trimmed = name.trim();
  if (!trimmed) return "";
  const underscoreIndex = trimmed.indexOf("_");
  const spaceIndex = trimmed.search(/\s/);
  const separators = [underscoreIndex, spaceIndex].filter(index => index > 0);
  if (separators.length) {
    return trimmed.slice(0, Math.min(...separators)).trim();
  }
  const lastDash = trimmed.lastIndexOf("-");
  if (lastDash > 0) {
    return trimmed.slice(0, lastDash).trim();
  }
  return "";
}

export type AssetChainGroupInfo = { key: string; label: string; count: number };

export function buildAssetChainGroups(names: string[], explicitGroups?: Record<string, string>): {
  groups: AssetChainGroupInfo[];
  resolveGroup: (name: string) => string;
} {
  const counts = new Map<string, number>();
  for (const name of names) {
    if (explicitGroups?.[name]) continue;
    const raw = extractAssetChainGroup(name);
    if (!raw) continue;
    counts.set(raw, (counts.get(raw) || 0) + 1);
  }
  const majorGroups = new Set(
    [...counts.entries()].filter(([, count]) => count >= 2).map(([key]) => key),
  );
  const resolveGroup = (name: string) => {
    const explicit = explicitGroups?.[name];
    if (explicit) return explicit;
    const raw = extractAssetChainGroup(name);
    return raw && majorGroups.has(raw) ? raw : ASSET_CHAIN_GROUP_OTHER;
  };
  const totals = new Map<string, number>();
  for (const name of names) {
    const group = resolveGroup(name);
    totals.set(group, (totals.get(group) || 0) + 1);
  }
  const namedGroups: AssetChainGroupInfo[] = [...totals.entries()]
    .filter(([key]) => key !== ASSET_CHAIN_GROUP_OTHER)
    .sort(([a], [b]) => a.localeCompare(b, "ko", { numeric: true }))
    .map(([key, count]) => ({ key, label: key, count }));
  const otherCount = totals.get(ASSET_CHAIN_GROUP_OTHER) || 0;
  if (otherCount > 0 && namedGroups.length > 0) {
    namedGroups.push({ key: ASSET_CHAIN_GROUP_OTHER, label: "기타", count: otherCount });
  }
  return { groups: namedGroups, resolveGroup };
}

export function parseAssetChainRange(input: string, maxNumber: number): { numbers: number[]; error: string } {
  if (maxNumber < 1) return { numbers: [], error: "선택할 항목이 없습니다." };
  const normalized = input
    .trim()
    .replace(/\s*(?:\.\.|[~-])\s*/g, "-")
    .replace(/[,\s]+/g, " ")
    .trim();
  if (!normalized) {
    return { numbers: [], error: "선택할 번호나 범위를 입력하세요. (예: 1-30, 45)" };
  }
  const result = new Set<number>();
  for (const token of normalized.split(" ")) {
    const match = /^(\d+)(?:-(\d+))?$/.exec(token);
    if (!match) {
      return { numbers: [], error: "형식을 확인하세요. 예: 1-30 또는 1~10, 15, 20-25" };
    }
    const rawStart = Number(match[1]);
    const rawEnd = match[2] ? Number(match[2]) : rawStart;
    if (rawStart < 1 || rawEnd < 1 || rawStart > maxNumber || rawEnd > maxNumber) {
      return { numbers: [], error: `번호는 1부터 ${maxNumber} 사이로 입력하세요.` };
    }
    const start = Math.min(rawStart, rawEnd);
    const end = Math.max(rawStart, rawEnd);
    for (let value = start; value <= end; value++) result.add(value);
  }
  return { numbers: [...result].sort((a, b) => a - b), error: "" };
}

export function applyAssetChainRangeSelection(
  current: Set<string>,
  visibleIds: string[],
  clickedId: string,
  anchorId: string | null,
  nextChecked: boolean,
  shiftKey: boolean,
): { selected: Set<string>; anchor: string } {
  const next = new Set(current);
  if (shiftKey && anchorId) {
    const start = visibleIds.indexOf(anchorId);
    const end = visibleIds.indexOf(clickedId);
    if (start >= 0 && end >= 0) {
      const from = Math.min(start, end);
      const to = Math.max(start, end);
      for (let index = from; index <= to; index++) {
        if (nextChecked) next.add(visibleIds[index]);
        else next.delete(visibleIds[index]);
      }
      return { selected: next, anchor: anchorId };
    }
  }
  if (nextChecked) next.add(clickedId);
  else next.delete(clickedId);
  return { selected: next, anchor: clickedId };
}

export function buildAssetChainSlotsFromPresets(
  baseSlot: AssetRecord,
  fieldKey: AssetChainBulkFieldKey,
  presetNames: string[],
  tags: AssetRecord,
): AssetRecord[] {
  const base = structuredClone(baseSlot);
  delete base._id;
  delete base.disabled;
  const field = assetChainBulkFields.find(item => item.key === fieldKey) || assetChainBulkFields[0];
  const values = field.key === "natural_language_preset"
    ? (tags.natural_language_presets || {})
    : getAssetPresetValues(tags, field.category);
  return presetNames.map(name => {
    const slotPatch: AssetRecord = field.key === "natural_language_preset"
      ? { natural_language_preset: name, natural_language: typeof values[name] === "string" ? values[name] : "" }
      : { [field.key]: name, ...(field.rawKey ? { [field.rawKey]: structuredClone(values[name] || []) } : {}) };
    return newAssetSlot({ ...structuredClone(base), ...slotPatch });
  });
}

export function assetBatchSlot(slot: AssetRecord, selection: AssetRecord | null): AssetRecord {
  // Saved chains and styles may contain an old model ID. All batch slots follow
  // the active model, including when a different model is selected after loading.
  return { ...slot, asset_model_preset_id: "",
    asset_workflow_type: assetModelPreset({}, selection)?.config.asset_workflow_type || slot.asset_workflow_type };
}

export function assetBatchSelectValue(patch: AssetRecord | undefined, keys: string[], value: string): string {
  return patch && !keys.some(key => patch[key] !== undefined) ? assetBatchSkip : value;
}

export function updateAssetBatchPatch(previous: AssetRecord, changes: AssetRecord): AssetRecord {
  // Undefined removes an override; empty strings, false and zero are actual changes.
  return Object.fromEntries(Object.entries({ ...previous, ...changes }).filter(([, value]) => value !== undefined));
}

const ASSET_BATCH_BOOLEAN_KEYS = [
  "snapref_enabled", "hrf_anima", "hrf_sdxl", "hrf_moss", "hrf_restore_size", "mask_area_limit_enabled",
  "anima_fd_enabled", "anima_hd_enabled", "anima_ed_enabled", "sdxl_fd_enabled", "sdxl_hd_enabled", "sdxl_ed_enabled",
  "lora_enabled", "face_lora_enabled",
] as const;

const ASSET_BATCH_BOOLEAN_KEY_SET = new Set<string>(ASSET_BATCH_BOOLEAN_KEYS);
const ASSET_BATCH_EXCLUDED_SLOT_KEYS = new Set<string>(["_id", "disabled", "asset_model_preset_id", "asset_workflow_type"]);

export function assetBatchSettingsValues(patch: AssetRecord): AssetRecord {
  const values = { ...newAssetSlot(), ...patch };
  // Display values for the bulk editor form; applying to slots uses buildAssetBatchSlotPatch
  // so untouched defaults never overwrite existing slot settings.
  for (const key of ASSET_BATCH_BOOLEAN_KEYS) values[key] = !!values[key];
  delete values._id;
  delete values.disabled;
  // Preset selectors retain their explicit skip behavior and slot identities.
  for (const key of ["character", "asset_workflow_type", ...assetPresetFields.map(([key]) => key)]) {
    if (patch[key] === undefined) delete values[key];
  }
  return values;
}

export function normalizeAssetBatchLoadedSection(section: AssetSettingsSection, loaded: AssetRecord): AssetRecord {
  const sectionKeys = section === "character"
    ? Object.keys(copyAssetCharacterSettings({}, {}).values)
    : Object.keys(copyAssetStyleSettings({}, {}).values);
  const defaults = assetBatchSettingsValues(loaded);
  const result: AssetRecord = {};
  for (const key of sectionKeys) {
    if (loaded[key] !== undefined) {
      result[key] = ASSET_BATCH_BOOLEAN_KEY_SET.has(key) ? !!loaded[key] : structuredClone(loaded[key]);
    } else if (defaults[key] !== undefined) {
      result[key] = structuredClone(defaults[key]);
    } else if (key.startsWith("raw_")) {
      result[key] = [];
    } else {
      result[key] = "";
    }
  }
  const identityKey = section === "character" ? "character" : "asset_style_preset_id";
  if (typeof loaded[identityKey] === "string" && loaded[identityKey].trim()) {
    result[identityKey] = loaded[identityKey];
  }
  return result;
}

export function assetBatchPatchFromCurrentSlot(currentSlot: AssetRecord): AssetRecord {
  return {
    ...normalizeAssetBatchLoadedSection("style", currentSlot),
    ...normalizeAssetBatchLoadedSection("character", currentSlot),
  };
}

export function buildAssetBatchSlotPatch(
  patch: AssetRecord,
  options?: { keepExpression?: boolean; section?: AssetSettingsSection },
): AssetRecord {
  const allowedKeys = options?.section === "style"
    ? new Set([...Object.keys(copyAssetStyleSettings({}, {}).values), "asset_style_preset_id"])
    : options?.section === "character"
      ? new Set([...Object.keys(copyAssetCharacterSettings({}, {}).values), "character"])
      : null;
  const result: AssetRecord = {};
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined || ASSET_BATCH_EXCLUDED_SLOT_KEYS.has(key)) continue;
    if (allowedKeys && !allowedKeys.has(key)) continue;
    result[key] = ASSET_BATCH_BOOLEAN_KEY_SET.has(key) ? !!value : structuredClone(value);
  }
  if (options?.keepExpression) {
    delete result.expression;
    delete result.raw_expression_tags;
  }
  return result;
}

export function excludeAssetBatchSection(patch: AssetRecord, section: AssetSettingsSection): AssetRecord {
  const values = section === "character" ? copyAssetCharacterSettings({}, patch).values : copyAssetStyleSettings({}, patch).values;
  const keys = new Set([...Object.keys(values), section === "character" ? "character" : "asset_style_preset_id"]);
  return Object.fromEntries(Object.entries(patch).filter(([key]) => !keys.has(key)));
}

export function normalizeAssetBatchCharacters(characters: unknown): string[] {
  if (!Array.isArray(characters)) return [];
  const result: string[] = [];
  const seen = new Set<string>();
  for (const item of characters) {
    if (typeof item !== "string") continue;
    const trimmed = item.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    result.push(trimmed);
  }
  return result;
}

export function isAssetBatchCharacterMode(characters: unknown): boolean {
  return normalizeAssetBatchCharacters(characters).length >= 2;
}

// Single source of truth for resolving a template chain slot for a character during
// sequential multi-character mode (used by card display, preview, missing-slot check, and submission).
export function resolveAssetBatchCharacterSlot(
  slot: AssetRecord,
  characterName: string,
  tags: AssetRecord,
  keepOutfit: boolean,
  keepExpression = true,
): AssetRecord {
  const characterValues = loadAssetCharacterSettings(characterName, tags).values;
  if (keepExpression) {
    delete characterValues.expression;
    delete characterValues.raw_expression_tags;
  }
  if (keepOutfit) {
    delete characterValues.outfit;
    delete characterValues.raw_outfit_tags;
  }
  return { ...slot, ...structuredClone(characterValues), character: characterName };
}
