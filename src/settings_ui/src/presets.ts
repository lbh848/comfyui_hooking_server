export const presetCategories: Record<string, string> = {
  appearances: "외모", outfits: "복장", expressions: "표정·구도",
  artist_presets: "아티스트 프리셋", background_presets: "배경 프리셋",
  quality_presets: "품질 프리셋", natural_language_presets: "자연어 프리셋",
  character_negative_presets: "캐릭터 네거티브", negative_presets: "네거티브 프리셋",
};
export const visibilityCategories = { ...presetCategories, characters: "캐릭터", chain_presets: "체인 프리셋" };
export type PresetValue = string | string[] | Record<string, unknown>;
export type PresetState = "active" | "hidden";
export interface PresetEntry { category: string; name: string; value: PresetValue; state: PresetState; scope: "builtin" | "local"; group: string }
export interface PresetGroupsCatalog { groups: string[]; assignments: Record<string, Record<string, string>> }
export interface PresetCatalog {
  active: Record<string, Record<string, PresetValue>>;
  hidden: Record<string, Record<string, PresetValue>>;
  builtin: Record<string, Record<string, PresetValue>>;
  builtin_hidden?: Record<string, Record<string, PresetValue>>;
  chains: Record<PresetState, { name: string; slot_count: number; repeat: number }[]> & { builtin?: { name: string; slot_count: number; repeat: number }[]; builtin_hidden?: { name: string; slot_count: number; repeat: number }[] };
  preset_groups?: PresetGroupsCatalog;
  revision: string;
  capabilities?: { delete_presets?: boolean; replace_scope_conflicts?: boolean; preset_groups?: boolean; delete_group_presets?: boolean };
}
export const PRESET_DEFAULT_LOCAL_FILTER = "local:__default__";
export const PRESET_CUSTOM_GROUP_PREFIX = "group:";
export function matchesPresetScopeFilter(entry: PresetEntry, filter: string): boolean {
  if (filter === "all") return true;
  if (filter === "builtin") return entry.scope === "builtin";
  if (filter === "local") return entry.scope === "local";
  if (filter === PRESET_DEFAULT_LOCAL_FILTER) return entry.scope === "local" && !entry.group;
  if (filter.startsWith(PRESET_CUSTOM_GROUP_PREFIX)) {
    return entry.scope === "local" && entry.group === filter.slice(PRESET_CUSTOM_GROUP_PREFIX.length);
  }
  return true;
}
export function listCustomPresetGroups(catalog: PresetCatalog | null): string[] {
  if (!catalog?.preset_groups) return [];
  const names = new Set<string>(catalog.preset_groups.groups || []);
  for (const mapping of Object.values(catalog.preset_groups.assignments || {})) {
    for (const group of Object.values(mapping || {})) {
      if (group) names.add(group);
    }
  }
  return [...names].sort((a, b) => a.localeCompare(b, "ko", { numeric: true }));
}
export const presetKey = (entry: PresetEntry) => JSON.stringify([entry.scope, entry.category, entry.state, entry.name]);
export function presetCategoryFromSearch(search: string) {
  const category = new URLSearchParams(search).get("category") || "";
  return Object.hasOwn(presetCategories, category) ? category : "";
}
export function presetManagementSearch(category?: string) {
  return category && Object.hasOwn(presetCategories, category)
    ? `category=${encodeURIComponent(category)}`
    : "";
}
export function presetManagementPath(category?: string) {
  const search = presetManagementSearch(category);
  return `/setting/${search ? `?${search}` : ""}#presets`;
}
// Match preset_catalog.normalize_preset_name before checking for a save conflict.
export const normalizePresetName = (name: string) => name.trim()
  .replace(/^SDstudio-80종\s*공유용2[/\\_-]/, "SD-80_")
  .replace(/^SD-80종/, "SD-80")
  .replace(/[/\\]/g, "_");
export const valueText = (value: PresetValue) => Array.isArray(value) ? value.join(", ") : typeof value === "string" ? value : JSON.stringify(value, null, 2);
export function presetEntries(catalog: PresetCatalog): PresetEntry[] {
  const result: PresetEntry[] = [];
  const assignments = catalog.preset_groups?.assignments || {};
  for (const [scope, state, categories] of [["builtin", "active", catalog.builtin], ["builtin", "hidden", catalog.builtin_hidden || {}], ["local", "active", catalog.active], ["local", "hidden", catalog.hidden]] as const)
    for (const [category, entries] of Object.entries(categories))
      for (const [name, value] of Object.entries(entries)) {
        const group = scope === "local" ? (assignments[category]?.[name] || "") : "";
        result.push({ category, name, value, state, scope, group });
      }
  for (const state of ["active", "hidden"] as const)
    for (const chain of catalog.chains[state]) result.push({ category: "chain_presets", name: chain.name, value: chain, state, scope: "local", group: assignments.chain_presets?.[chain.name] || "" });
  for (const chain of catalog.chains.builtin || []) result.push({ category: "chain_presets", name: chain.name, value: chain, state: "active", scope: "builtin", group: "" });
  for (const chain of catalog.chains.builtin_hidden || []) result.push({ category: "chain_presets", name: chain.name, value: chain, state: "hidden", scope: "builtin", group: "" });
  return result.sort((a, b) => a.name.localeCompare(b.name, "ko", { numeric: true }));
}
export class PresetRequestError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}
export async function presetRequest<T>(action = "", body?: unknown, revision?: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api/setting/presets${action ? `/${action}` : ""}`, {
    method: body === undefined ? "GET" : "POST", cache: "no-store", signal,
    headers: { "X-Comfy-Settings": "1", "X-Comfy-Settings-Schema": "2", "Content-Type": "application/json", ...(revision ? { "If-Match": revision } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (response.status === 404) throw new Error("프리셋 기능을 사용하려면 설정 서버를 다시 시작하세요.");
  const result = await response.json().catch(() => null);
  if (!result) throw new Error("프리셋 서버 응답을 확인할 수 없습니다. 서버 상태를 확인하세요.");
  if (!response.ok || result.success === false && action !== "validate") throw new PresetRequestError(result.error || "프리셋 요청을 처리하지 못했습니다.", response.status);
  return result as T;
}
export async function readPresetFile(file: File) {
  if (file.size > 10 * 1024 * 1024) throw new Error("10MB 이하 JSON 파일을 선택하세요.");
  return JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
}
