import type { AssetRecord } from "./asset";

export const referencePreprocessOptions = [
  ["none", "전처리 없음"], ["lineart", "선만 따기(흑백)"],
  ["lineart_color", "선만 따기(원본 색상)"], ["grayscale", "흑백화"],
] as const;
export const referenceDeliveryOptions = [
  ["none", "대표 이미지만"], ["face_only", "얼굴 이미지만"], ["face", "대표 + 얼굴 이미지"],
  ["representative", "대표 + 두 번째 대표 이미지"], ["stage", "1st·HD·HF에는 대표 / FD·ED에는 얼굴 이미지"],
] as const;
export const referenceStageDeliveryOptions = [
  ...referenceDeliveryOptions.filter(([value]) => value !== "stage"),
  ["llm", "LLM이 결정"],
] as const;
const mossReferenceDeliveryValues = new Set(["none", "face_only", "face", "representative", "llm"]);
export const mossReferenceDeliveryOptions = referenceStageDeliveryOptions.filter(
  ([value]) => mossReferenceDeliveryValues.has(value),
);
const assetMossReferenceDeliveryValues = new Set(["none", "face_only", "face", "representative"]);
export const assetMossReferenceDeliveryOptions = referenceDeliveryOptions.filter(
  ([value]) => assetMossReferenceDeliveryValues.has(value),
);
export const MOSS_REF_DEFAULT_MEGAPIXELS = 0.5;
export const MOSS_REF_MIN_MEGAPIXELS = 0.2;
export const MOSS_REF_MAX_MEGAPIXELS = 1.0;
export const SNAPREF_DEFAULT_CACHE_MAX = 40;
export const SNAPREF_MIN_CACHE_MAX = 0;
export const SNAPREF_MAX_CACHE_MAX = 128;

export function referenceStageDelivery(settings: AssetRecord, stage: "primary" | "detailer"): string {
  const legacy = settings.snapref_secondary_reference || "none";
  return settings[`snapref_${stage}_reference`] || (legacy === "stage" ? stage === "detailer" ? "face_only" : "none" : legacy);
}

export function mossReferenceDelivery(settings: AssetRecord): string {
  const value = settings.moss_ref_primary_reference;
  return typeof value === "string" && mossReferenceDeliveryValues.has(value) ? value : "none";
}

export function assetMossReferenceDelivery(settings: AssetRecord): string {
  const value = settings.snapref_secondary_reference || "none";
  return assetMossReferenceDeliveryValues.has(value) ? value : "none";
}

export function assetReferenceSettings(slot: AssetRecord): AssetRecord {
  // Match the illustration migration from the old logarithmic strength slider.
  const strength = slot.snapref_strength ?? (slot.snapref_strength_scale === "linear" ? 1 : 0);
  const rawMossMp = slot.moss_ref_megapixels;
  const mossMp = typeof rawMossMp === "number" && Number.isFinite(rawMossMp) ? rawMossMp : MOSS_REF_DEFAULT_MEGAPIXELS;
  return {
    snapref_strength: slot.snapref_strength_scale === "linear" ? strength : Math.min(2, Math.exp(strength)),
    snapref_strength_scale: "linear", snapref_fidelity: slot.snapref_fidelity ?? 1,
    snapref_mode: slot.snapref_mode || "char", snapref_megapixels: slot.snapref_megapixels ?? 1,
    moss_ref_megapixels: mossMp,
    snapref_preprocess: slot.snapref_preprocess || "none", snapref_secondary_reference: slot.snapref_secondary_reference || "none",
  };
}
