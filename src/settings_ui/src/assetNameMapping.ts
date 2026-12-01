import { assetResponse, type AssetRecord } from "./asset";

export const assetNamingLabels = { character: "캐릭터 이름", outfit: "복장", expression: "표정" };
export type AssetNamingBlock = keyof typeof assetNamingLabels;
export const assetExportFormats: Record<string, string> = { webp: "WebP", png: "PNG", jpeg: "JPEG", avif: "AVIF" };
export type AssetNameMapping = {
  export_name: string;
  outfit_mapping: Record<string, string>;
  expression_mapping: Record<string, string>;
  export_format: string;
  export_quality: number;
  naming_order: AssetNamingBlock[];
  naming_enabled: Record<AssetNamingBlock, boolean>;
};
export type AssetExportIssue = { code: string; message: string; details?: string[]; resolution?: string };
export type AssetExportPlan = {
  success: boolean; errors: AssetExportIssue[]; warnings: AssetExportIssue[]; file_count: number;
  files: { outfit: string; expression: string; filename: string; is_video_animation: boolean }[];
};
export type AssetExportCharacter = { character: string; mapping: AssetNameMapping; outfits: string[]; expressions: string[] };
export type AssetExportBatchPlan = {
  success: boolean; character_count: number; file_count: number;
  characters: (AssetExportPlan & { character: string })[];
};
export type AssetTokenMappingSummary = {
  filled: number;
  total: number;
  extraFilled: number;
  totalFilled: number;
  samples: [string, string][];
};
export type AssetExpressionMappingSummary = AssetTokenMappingSummary;
export type AssetTokenMappingBatchTarget = {
  mapping: Record<string, string>;
  changedCount: number;
  beforeFilled: number;
  afterFilled: number;
  total: number;
};
export type AssetExpressionBatchTarget = {
  expressionMapping: Record<string, string>;
  changedCount: number;
  beforeFilled: number;
  afterFilled: number;
  total: number;
};
export type AssetOutfitDirectBatchTarget = {
  outfitMapping: Record<string, string>;
  selectedOutfit: string;
  previousValue: string;
  changed: boolean;
  collisionOutfits: string[];
};
export type AssetExpressionMappingFile = {
  expression_mapping: Record<string, string>;
};
export type AssetExpressionMappingExportResult = {
  payload: AssetExpressionMappingFile;
  count: number;
  extraCount: number;
};
export type AssetExpressionMappingImportResult = AssetExpressionBatchTarget & {
  totalEntries: number;
  matchedCount: number;
  ignoredCount: number;
};
export type AssetSelectionSummary = {
  selectedCount: number;
  total: number;
  samples: string[];
};
export type AssetSelectionBatchTarget = {
  selected: string[];
  changed: boolean;
  addedCount: number;
  removedCount: number;
  beforeCount: number;
  afterCount: number;
  total: number;
  missingCount: number;
};
const isRecord = (value: unknown): value is AssetRecord => !!value && typeof value === "object" && !Array.isArray(value);
const invalidExportTokenPattern = /[<>:"/\\|?*\x00-\x1f]/;
const windowsReservedNames = new Set([
  "CON", "PRN", "AUX", "NUL",
  ...Array.from({ length: 9 }, (_, index) => `COM${index + 1}`),
  ...Array.from({ length: 9 }, (_, index) => `LPT${index + 1}`),
]);

export function validateExportToken(value: string, label: string): string {
  if (value !== value.trim()) return `${label} 치환값 '${value}'의 앞뒤 공백을 제거하세요.`;
  if (/[. ]$/.test(value)) return `${label} 치환값 '${value}'은(는) 점이나 공백으로 끝날 수 없습니다.`;
  if (value === "." || value === ".." || invalidExportTokenPattern.test(value)) {
    return `${label} 치환값 '${value}'에 파일명으로 사용할 수 없는 문자가 있습니다. 금지 문자: < > : " / \\ | ? *`;
  }
  const stem = value.split(".", 1)[0].toUpperCase();
  if (windowsReservedNames.has(stem)) return `${label} 치환값 '${value}'은(는) Windows 예약 이름이라 사용할 수 없습니다.`;
  return "";
}

export function validateNameMappingForSave(
  namingEnabled: Record<string, boolean>,
  exportName: string,
  groups: readonly [string, Record<string, string>][],
  labels: { blocks: string; root: string },
): string {
  if (!Object.values(namingEnabled).some(Boolean)) {
    return `${labels.blocks} 파일명 블록을 하나 이상 켜야 합니다.`;
  }
  if (exportName) {
    const error = validateExportToken(exportName, labels.root);
    if (error) return error;
  }
  for (const [label, entries] of groups) {
    for (const [original, mapped] of Object.entries(entries)) {
      if (!mapped) continue;
      const error = validateExportToken(mapped, `${label} '${original}'`);
      if (error) return error;
    }
  }
  return "";
}

export function getNameMappingSaveError(mapping: AssetNameMapping): string {
  return validateNameMappingForSave(
    mapping.naming_enabled,
    mapping.export_name,
    [["복장", mapping.outfit_mapping], ["표정", mapping.expression_mapping]],
    { blocks: "캐릭터·복장·표정", root: "캐릭터 이름" },
  );
}

// The portable rule file uses the same fields as the original name-mapping dialog.
export function assetNameMapping(value: unknown, previous?: AssetNameMapping): AssetNameMapping {
  if (!isRecord(value)) throw new Error("이름 치환 규칙 JSON 객체를 선택하세요.");
  const blocks = Object.keys(assetNamingLabels) as AssetNamingBlock[];
  const mapping: AssetNameMapping = {
    export_name: "", outfit_mapping: {}, expression_mapping: {}, export_format: "webp", export_quality: 90,
    naming_order: blocks, naming_enabled: { character: true, outfit: true, expression: true }, ...previous,
  };
  for (const key of Object.keys(mapping) as (keyof AssetNameMapping)[]) {
    if (value[key] !== undefined) Object.assign(mapping, { [key]: value[key] });
  }
  if (typeof mapping.export_name !== "string") throw new Error("캐릭터 치환 이름은 문자열이어야 합니다.");
  for (const key of ["outfit_mapping", "expression_mapping"] as const) {
    if (!isRecord(mapping[key]) || Object.values(mapping[key]).some(name => typeof name !== "string")) throw new Error("복장·표정 치환 이름을 확인하세요.");
    mapping[key] = { ...previous?.[key], ...mapping[key] };
  }
  if (mapping.export_format === "jpg") mapping.export_format = "jpeg";
  if (!Object.hasOwn(assetExportFormats, mapping.export_format)) throw new Error("이미지 출력 형식을 확인하세요.");
  if (!Number.isInteger(mapping.export_quality) || mapping.export_quality < 1 || mapping.export_quality > 90) throw new Error("이미지 품질은 1~90 사이 정수여야 합니다.");
  if (!Array.isArray(mapping.naming_order) || mapping.naming_order.length !== 3 || blocks.some(block => !mapping.naming_order.includes(block))) throw new Error("파일명 순서는 캐릭터·복장·표정을 각각 한 번씩 포함해야 합니다.");
  if (!isRecord(mapping.naming_enabled) || Object.values(mapping.naming_enabled).some(enabled => typeof enabled !== "boolean")) throw new Error("파일명 블록 설정을 확인하세요.");
  mapping.naming_enabled = Object.assign({ character: true, outfit: true, expression: true }, mapping.naming_enabled);
  return mapping;
}

export async function validateAssetExport(character: string, mapping: AssetNameMapping, outfits: string[], expressions: string[], signal?: AbortSignal): Promise<AssetExportPlan> {
  // A 409 contains the original export planner's detailed validation result.
  const response = await assetResponse("asset_mode/name_mapping/validate", { character, mapping, outfits, expressions }, signal, "POST", [409]);
  return response.json();
}

export async function validateAssetExportBatch(characters: AssetExportCharacter[]): Promise<AssetExportBatchPlan> {
  const response = await assetResponse("asset/export/validate", { characters }, undefined, "POST", [409]);
  return response.json();
}

export function summarizeTokenMapping(
  items: string[],
  mapping: Record<string, string>,
): AssetTokenMappingSummary {
  const selected = new Set(items);
  const selectedSamples: [string, string][] = [];
  for (const item of items) {
    const mapped = mapping[item];
    if (typeof mapped === "string" && mapped.trim()) selectedSamples.push([item, mapped.trim()]);
  }
  const extraSamples: [string, string][] = [];
  for (const [item, mapped] of Object.entries(mapping)) {
    if (!selected.has(item) && typeof mapped === "string" && mapped.trim()) {
      extraSamples.push([item, mapped.trim()]);
    }
  }
  const filled = selectedSamples.length;
  const extraFilled = extraSamples.length;
  return {
    filled,
    total: items.length,
    extraFilled,
    totalFilled: filled + extraFilled,
    samples: (selectedSamples.length ? selectedSamples : extraSamples).slice(0, 3),
  };
}

export function summarizeExpressionMapping(
  expressions: string[],
  expressionMapping: Record<string, string>,
): AssetExpressionMappingSummary {
  return summarizeTokenMapping(expressions, expressionMapping);
}

export function applyTokenMappingBatch(
  sourceMapping: Record<string, string>,
  targetItems: string[],
  targetMapping: Record<string, string>,
): AssetTokenMappingBatchTarget {
  const mapping = { ...targetMapping };
  let changedCount = 0;
  let beforeFilled = 0;
  let afterFilled = 0;
  for (const item of targetItems) {
    const previous = typeof targetMapping[item] === "string" ? targetMapping[item] : "";
    if (previous.trim()) beforeFilled += 1;
    const candidate = sourceMapping[item];
    if (typeof candidate === "string" && candidate.trim()) {
      if (previous !== candidate) {
        mapping[item] = candidate;
        changedCount += 1;
      }
    }
    const next = typeof mapping[item] === "string" ? mapping[item] : "";
    if (next.trim()) afterFilled += 1;
  }
  return {
    mapping,
    changedCount,
    beforeFilled,
    afterFilled,
    total: targetItems.length,
  };
}

export function applyExpressionMappingBatch(
  sourceMapping: Record<string, string>,
  targetExpressions: string[],
  targetMapping: Record<string, string>,
): AssetExpressionBatchTarget {
  const { mapping, changedCount, beforeFilled, afterFilled, total } = applyTokenMappingBatch(
    sourceMapping,
    targetExpressions,
    targetMapping,
  );
  return {
    expressionMapping: mapping,
    changedCount,
    beforeFilled,
    afterFilled,
    total,
  };
}

export function applyOutfitDirectBatch(
  mappedName: string,
  targetOutfits: string[],
  selectedOutfit: string,
  currentMapping: Record<string, string>,
): AssetOutfitDirectBatchTarget {
  const trimmed = mappedName.trim();
  const outfitMapping = { ...currentMapping };
  if (!selectedOutfit || !targetOutfits.includes(selectedOutfit) || !trimmed) {
    return { outfitMapping, selectedOutfit: "", previousValue: "", changed: false, collisionOutfits: [] };
  }
  const previousValue = typeof currentMapping[selectedOutfit] === "string" ? currentMapping[selectedOutfit] : "";
  const changed = previousValue !== trimmed;
  if (changed) outfitMapping[selectedOutfit] = trimmed;
  const normalizedTarget = trimmed.toLocaleLowerCase();
  const collisionOutfits = targetOutfits.filter(outfit => {
    if (outfit === selectedOutfit) return false;
    const other = typeof outfitMapping[outfit] === "string" ? outfitMapping[outfit].trim() : "";
    return !!other && other.toLocaleLowerCase() === normalizedTarget;
  });
  return { outfitMapping, selectedOutfit, previousValue, changed, collisionOutfits };
}

export function buildExpressionMappingExport(
  expressions: string[],
  expressionMapping: Record<string, string>,
): AssetExpressionMappingExportResult {
  const exported: Record<string, string> = {};
  const selected = new Set(expressions);
  let selectedCount = 0;
  for (const expression of expressions) {
    const mapped = expressionMapping[expression];
    if (typeof mapped === "string" && mapped.trim()) {
      exported[expression] = mapped.trim();
      selectedCount += 1;
    }
  }
  let extraCount = 0;
  for (const [expression, mapped] of Object.entries(expressionMapping)) {
    if (!selected.has(expression) && typeof mapped === "string" && mapped.trim()) {
      exported[expression] = mapped.trim();
      extraCount += 1;
    }
  }
  return {
    payload: { expression_mapping: exported },
    count: selectedCount + extraCount,
    extraCount,
  };
}

export function expressionMappingExportFilename(character: string): string {
  const sanitized = character.trim().replace(/[<>:"/\\|?*\x00-\x1f]/g, "_").replace(/[. ]+$/, "");
  return `${sanitized || "에셋"}_표정_매핑.json`;
}

export function parseExpressionMappingImport(value: unknown): Record<string, string> {
  if (!isRecord(value)) throw new Error("표정 매핑 JSON 객체 파일을 선택하세요.");
  let source: Record<string, unknown>;
  if (Object.hasOwn(value, "expression_mapping") && typeof value.expression_mapping !== "string") {
    if (!isRecord(value.expression_mapping)) throw new Error("JSON의 expression_mapping 항목은 객체여야 합니다.");
    source = value.expression_mapping;
  } else if (Object.hasOwn(value, "expressions") && typeof value.expressions !== "string") {
    if (!isRecord(value.expressions)) throw new Error("JSON의 expressions 항목은 객체여야 합니다.");
    source = value.expressions;
  } else {
    source = value;
  }
  const parsed: Record<string, string> = {};
  for (const [expression, mapped] of Object.entries(source)) {
    if (typeof mapped !== "string") {
      throw new Error("표정 매핑 JSON 형식이 올바르지 않습니다. 표정 이름과 치환 이름(문자열)으로 구성되어야 합니다.");
    }
    const trimmed = mapped.trim();
    if (!expression || !trimmed) continue;
    parsed[expression] = trimmed;
  }
  return parsed;
}

export function importExpressionMapping(
  value: unknown,
  targetExpressions: string[],
  targetMapping: Record<string, string>,
): AssetExpressionMappingImportResult {
  const imported = parseExpressionMappingImport(value);
  const importedEntries = Object.entries(imported);
  const importedByNfc = new Map<string, [string, string]>();
  for (const [key, mapped] of importedEntries) {
    const normalized = key.normalize("NFC");
    if (!importedByNfc.has(normalized)) importedByNfc.set(normalized, [key, mapped]);
  }
  const uniqueTargets = [...new Set(targetExpressions)];
  const matchedSource: Record<string, string> = {};
  const matchedKeys = new Set<string>();
  for (const expression of uniqueTargets) {
    if (Object.hasOwn(imported, expression)) {
      matchedSource[expression] = imported[expression];
      matchedKeys.add(expression);
      continue;
    }
    const fallback = importedByNfc.get(expression.normalize("NFC"));
    if (fallback) {
      matchedSource[expression] = fallback[1];
      matchedKeys.add(fallback[0]);
    }
  }
  const applied = applyExpressionMappingBatch(matchedSource, uniqueTargets, targetMapping);
  const totalEntries = importedEntries.length;
  const matchedCount = matchedKeys.size;
  return {
    ...applied,
    totalEntries,
    matchedCount,
    ignoredCount: totalEntries - matchedCount,
  };
}

export function summarizeAssetSelection(
  availableItems: string[],
  selectedItems: string[],
): AssetSelectionSummary {
  const uniqueAvailable = [...new Set(availableItems)];
  const selectedSet = new Set(selectedItems);
  const selected = uniqueAvailable.filter(item => selectedSet.has(item));
  return {
    selectedCount: selected.length,
    total: uniqueAvailable.length,
    samples: selected.slice(0, 4),
  };
}

export function applyAssetSelectionBatch(
  sourceSelected: string[],
  targetAvailable: string[],
  targetSelected: string[],
): AssetSelectionBatchTarget {
  const uniqueTargetAvailable = [...new Set(targetAvailable)];
  const sourceSet = new Set(sourceSelected);
  const targetAvailableSet = new Set(uniqueTargetAvailable);
  const targetSelectedSet = new Set(targetSelected.filter(item => targetAvailableSet.has(item)));
  const selected = uniqueTargetAvailable.filter(item => sourceSet.has(item));
  const nextSet = new Set(selected);
  let addedCount = 0;
  let removedCount = 0;
  for (const item of nextSet) {
    if (!targetSelectedSet.has(item)) addedCount += 1;
  }
  for (const item of targetSelectedSet) {
    if (!nextSet.has(item)) removedCount += 1;
  }
  let missingCount = 0;
  for (const item of sourceSet) {
    if (!targetAvailableSet.has(item)) missingCount += 1;
  }
  return {
    selected,
    changed: addedCount > 0 || removedCount > 0,
    addedCount,
    removedCount,
    beforeCount: targetSelectedSet.size,
    afterCount: selected.length,
    total: uniqueTargetAvailable.length,
    missingCount,
  };
}

export function downloadAssetExport(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = filename; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
