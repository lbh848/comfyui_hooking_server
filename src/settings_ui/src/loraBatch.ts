import type { IllustrationData } from "./illustration";
import { selectedLoraPath, type PickerLora } from "./loraPicker";

export type LoraBatchMode = "add" | "replace" | "clear";
export type LoraAllocationMatchType = "exact" | "single" | "llm" | "unmatched" | "manual";
export type LoraAllocationEntry = { path: string | null; reason: string; matchType: LoraAllocationMatchType };

export type AllocationProfilePayload = {
  label: string;
  aliases: string[];
  selection_guide: string;
  visual_context: string;
  image_match_hints: string[];
  gender_tag: string;
  outfit_tags: string[];
  appearance_tags: string[];
};

export type AllocationCandidatePayload = AllocationProfilePayload & {
  number: number;
  character: string;
  name: string;
  visual_card_id: string;
  visual_card_label: string;
  trigger: string;
};

export function matchProjectLora(projectLoras: PickerLora[], characterName: string, visualCardId: string): PickerLora | undefined {
  const foldedName = characterName.toLocaleLowerCase();
  const matching = projectLoras.filter(item => item.characterName?.toLocaleLowerCase() === foldedName);
  return matching.find(item => item.visualCardId === visualCardId)
    || matching.find(item => !item.visualCardId)
    || (matching.length === 1 ? matching[0] : undefined);
}

export function extractTagNames(values: unknown, limit = 16): string[] {
  if (!Array.isArray(values)) return [];
  const result: string[] = [];
  const seen = new Set<string>();
  for (const raw of values) {
    const text = typeof raw === "string" ? raw.trim()
      : raw && typeof raw === "object" && typeof (raw as IllustrationData).tag === "string" ? String((raw as IllustrationData).tag).trim() : "";
    if (!text) continue;
    const folded = text.toLocaleLowerCase();
    if (seen.has(folded)) continue;
    seen.add(folded);
    result.push(text);
    if (result.length >= limit) break;
  }
  return result;
}

function uniqueStrings(values: unknown[], limit: number): string[] {
  const result: string[] = [];
  const seen = new Set<string>();
  for (const value of values) {
    if (typeof value !== "string") continue;
    const text = value.trim();
    if (!text) continue;
    const folded = text.toLocaleLowerCase();
    if (seen.has(folded)) continue;
    seen.add(folded);
    result.push(text);
    if (result.length >= limit) break;
  }
  return result;
}

export function buildAllocationProfile(card: IllustrationData | undefined, fallbackLabel: string): AllocationProfilePayload {
  const render = card?.render_overrides || {};
  return {
    label: typeof card?.label === "string" && card.label.trim() ? card.label : fallbackLabel,
    aliases: uniqueStrings(Array.isArray(card?.aliases) ? card.aliases : [], 16),
    selection_guide: typeof card?.selection_guide === "string" ? card.selection_guide : "",
    visual_context: typeof card?.visual_context === "string" ? card.visual_context : "",
    image_match_hints: uniqueStrings(Array.isArray(card?.image_match_hints) ? card.image_match_hints : [], 12),
    gender_tag: typeof render.gender_tag === "string" ? render.gender_tag : "",
    outfit_tags: extractTagNames(card?.default_outfit),
    appearance_tags: extractTagNames(card?.appearance),
  };
}

export function buildCandidatePool(projectLoras: PickerLora[], sourceCharacters: IllustrationData[]): AllocationCandidatePayload[] {
  return projectLoras.map((item, index) => {
    const charKey = item.characterName?.toLocaleLowerCase() || "";
    const sourceChar = sourceCharacters.find(character => String(character.name || "").toLocaleLowerCase() === charKey);
    const profiles: IllustrationData[] = sourceChar?.card_data?.character?.profiles || [];
    const matchedProfile = item.visualCardId
      ? profiles.find(card => card.id === item.visualCardId)
      : profiles[0];
    const baseProfile = matchedProfile
      ? buildAllocationProfile(matchedProfile, item.visualCardLabel || item.name)
      : {
          label: item.visualCardLabel || item.name,
          aliases: uniqueStrings(profiles.flatMap(card => Array.isArray(card.aliases) ? card.aliases : []), 16),
          selection_guide: "",
          visual_context: "",
          image_match_hints: [],
          gender_tag: uniqueStrings(profiles.map(card => card.render_overrides?.gender_tag), 1)[0] || "",
          outfit_tags: [],
          appearance_tags: [],
        };
    return {
      number: index + 1,
      character: item.characterName || "",
      name: item.name,
      visual_card_id: item.visualCardId || "",
      visual_card_label: item.visualCardLabel || "",
      trigger: item.trigger || "",
      ...baseProfile,
    };
  });
}

export function batchLoras(current: IllustrationData[], next: IllustrationData[], mode: LoraBatchMode): IllustrationData[] {
  if (mode === "clear") return [];
  const after = mode === "replace" && next.length ? [] : [...current];
  for (const item of next) {
    const path = selectedLoraPath(item);
    const index = after.findIndex(existing => selectedLoraPath(existing) === path);
    if (index < 0) after.push(structuredClone(item));
    else {
      const strength = item.strength ?? item.str ?? 0.5;
      // Keep the card's other settings when updating an existing LoRA's strength.
      if (Number(after[index].strength ?? after[index].str ?? 0.5) !== strength) {
        after[index] = { ...after[index], strength };
      }
    }
  }
  return after;
}
