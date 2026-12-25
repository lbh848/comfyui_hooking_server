// RisuAI's RISUM RPack byte-substitution decode table (matches src/modes/archive_asset_scripts.py).
// Table: https://github.com/kwaroran/RisuAI/blob/main/src/ts/rpack/rpack_map.bin (decode half)
export const rpackDecodeMap = new Uint8Array([
  44,247,132,139,201,101,251,182,159,174,179,3,45,1,105,116,
  31,228,163,236,238,92,52,33,147,74,15,106,226,98,2,158,
  34,156,253,60,252,113,199,198,173,89,103,5,112,109,138,68,
  18,250,36,134,95,175,209,122,71,206,254,80,99,221,81,6,
  111,24,224,82,168,9,157,86,115,76,184,83,108,195,160,14,
  25,207,62,13,126,7,50,104,70,234,72,249,153,46,171,164,
  73,32,94,85,53,56,12,188,211,177,88,22,121,40,10,26,
  225,242,205,196,57,219,162,186,96,114,118,125,149,239,127,200,
  192,222,55,148,191,181,20,129,146,37,69,172,231,245,102,167,
  43,54,90,193,19,227,75,58,232,141,131,27,124,39,176,154,
  66,235,135,170,220,84,142,120,38,210,87,41,212,183,248,47,
  143,137,117,240,65,119,194,30,255,216,21,17,229,4,151,23,
  243,49,208,155,0,215,202,180,79,42,59,217,178,107,218,93,
  161,63,48,97,189,145,61,78,230,223,190,77,130,140,29,35,
  16,152,100,244,133,51,123,144,67,187,169,136,241,214,165,28,
  246,204,110,185,91,11,150,237,213,233,197,203,8,166,128,64,
]);

export type ImportedAssetRegex = {
  comment: string;
  type: string;
  in: string;
  out: string;
};

export type ImportedAssetLua = {
  comment: string;
  type: string;
  code: string;
};

export type ImportedAssetScriptSource = {
  source: string;
  regexes: ImportedAssetRegex[];
  lua_scripts: ImportedAssetLua[];
};

const MAX_METADATA_BYTES = 32 * 1024 * 1024;
const MAX_REGEXES_PER_SOURCE = 200;
const MAX_LUA_PER_SOURCE = 32;
const MAX_REGEX_FIELD_CHARS = 4000;
const MAX_LUA_CHARS = 200_000;
const STYLE_BLOCK_RE = /<style\b[^>]*>[\s\S]*?<\/style>/gi;
const CSS_LINE_PROP_RE = /\{[^{}]*:[^;{}]+;[^{}]*:[^;{}]+[;}]/;
const LUA_KEEP_MARKERS_RE = /\b(?:setChatVar|setState|setVar|getText|getVar|getChatVar|assetId)\b/;

function stripLargeStyleBlocks(text: string): string {
  return text.replace(STYLE_BLOCK_RE, match => (match.length > 200 ? "" : match));
}

function isCssOrHtmlHeavyLine(line: string): boolean {
  if (line.length <= 400) return false;
  const lowered = line.toLowerCase();
  if (lowered.includes("<style") || lowered.includes("</style>") || lowered.includes("@keyframes") || lowered.includes("@font-face")) {
    return true;
  }
  const propHits = Number(lowered.includes("background:")) + Number(lowered.includes("position:")) + Number(lowered.includes("border-radius:")) + Number(lowered.includes("transform:"));
  if (propHits >= 2) return true;
  return CSS_LINE_PROP_RE.test(line) && !LUA_KEEP_MARKERS_RE.test(line);
}

function filterLuaCode(code: string): string {
  let result = code;
  if (result.length > 150_000) {
    result = result.split(/\r?\n/).filter(line => !isCssOrHtmlHeavyLine(line)).join("\n");
  }
  return result.length > MAX_LUA_CHARS ? result.slice(0, MAX_LUA_CHARS) : result;
}

function extractRegexes(rawList: unknown): ImportedAssetRegex[] {
  if (!Array.isArray(rawList)) return [];
  const regexes: ImportedAssetRegex[] = [];
  for (const item of rawList) {
    if (!item || typeof item !== "object") continue;
    const entry = item as Record<string, unknown>;
    const type = String(entry.type ?? "").trim().toLowerCase();
    if (type === "disabled") continue;
    const patternIn = typeof entry.in === "string" ? entry.in : "";
    const replaceOut = stripLargeStyleBlocks(typeof entry.out === "string" ? entry.out : "");
    if (!patternIn && !replaceOut) continue;
    regexes.push({
      comment: String(entry.comment ?? "").trim().slice(0, 160),
      type,
      in: patternIn.slice(0, MAX_REGEX_FIELD_CHARS),
      out: replaceOut.slice(0, MAX_REGEX_FIELD_CHARS),
    });
    if (regexes.length >= MAX_REGEXES_PER_SOURCE) break;
  }
  return regexes;
}

function extractLuaFromTriggers(rawTriggers: unknown): ImportedAssetLua[] {
  if (!Array.isArray(rawTriggers)) return [];
  const scripts: ImportedAssetLua[] = [];
  for (const trigger of rawTriggers) {
    if (!trigger || typeof trigger !== "object") continue;
    const trig = trigger as Record<string, unknown>;
    const comment = String(trig.comment ?? "").trim().slice(0, 160);
    const triggerType = String(trig.type ?? "").trim().slice(0, 40);
    const effects = trig.effect;
    if (!Array.isArray(effects)) continue;
    for (const effect of effects) {
      if (!effect || typeof effect !== "object") continue;
      const eff = effect as Record<string, unknown>;
      const effectType = String(eff.type ?? "").trim().toLowerCase();
      if (effectType && effectType !== "triggerlua") continue;
      if (typeof eff.code !== "string" || !eff.code.trim()) continue;
      const code = filterLuaCode(eff.code);
      if (!code.trim()) continue;
      scripts.push({ comment, type: triggerType, code });
      if (scripts.length >= MAX_LUA_PER_SOURCE) return scripts;
    }
  }
  return scripts;
}

export function decodeRisumMetadataBytes(bytes: Uint8Array): Record<string, unknown> | null {
  try {
    if (bytes.length < 6 || bytes[0] !== 111 || bytes[1] !== 0) return null;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const metadataLength = view.getUint32(2, true);
    if (metadataLength <= 0 || metadataLength > MAX_METADATA_BYTES || 6 + metadataLength > bytes.length) return null;
    const decoded = new Uint8Array(metadataLength);
    for (let i = 0; i < metadataLength; i++) decoded[i] = rpackDecodeMap[bytes[6 + i]];
    const parsed = JSON.parse(new TextDecoder().decode(decoded));
    if (!parsed || typeof parsed !== "object" || parsed.type !== "risuModule" || !parsed.module || typeof parsed.module !== "object") {
      return null;
    }
    return parsed.module as Record<string, unknown>;
  } catch {
    return null;
  }
}

export function extractCardAssetScripts(cardData: unknown, source: string): ImportedAssetScriptSource | null {
  if (!cardData || typeof cardData !== "object") return null;
  const data = cardData as Record<string, unknown>;
  const extensions = data.extensions && typeof data.extensions === "object" ? data.extensions as Record<string, unknown> : null;
  const risuai = extensions?.risuai && typeof extensions.risuai === "object" ? extensions.risuai as Record<string, unknown> : null;
  if (!risuai) return null;
  const regexes = extractRegexes(risuai.customScripts);
  const lua_scripts = extractLuaFromTriggers(risuai.triggerscript);
  return regexes.length || lua_scripts.length ? { source, regexes, lua_scripts } : null;
}

export function extractModuleAssetScripts(moduleObj: unknown, source: string): ImportedAssetScriptSource | null {
  if (!moduleObj || typeof moduleObj !== "object") return null;
  const mod = moduleObj as Record<string, unknown>;
  const regexes = extractRegexes(mod.regex);
  const lua_scripts = extractLuaFromTriggers(mod.trigger);
  return regexes.length || lua_scripts.length ? { source, regexes, lua_scripts } : null;
}
