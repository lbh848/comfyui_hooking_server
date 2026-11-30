export const ASSET_FOLDER_NAME_MAX_LENGTH = 80;

const WINDOWS_RESERVED_STEMS = new Set([
  "CON", "PRN", "AUX", "NUL",
  ...Array.from({ length: 9 }, (_, i) => `COM${i + 1}`),
  ...Array.from({ length: 9 }, (_, i) => `LPT${i + 1}`),
]);

// Reserved by the asset runtime for its hidden uploaded-reference gallery.
export const ASSET_CHARACTER_RESERVED_NAMES = new Set(["업로드이미지"]);

export const ASSET_FOLDER_NAME_HELP =
  "한글·영문·숫자와 공백, _, -, .만 사용할 수 있습니다. 최대 80자이며 마침표로 끝나는 이름과 Windows 예약 이름은 사용할 수 없습니다.";

export function validateAssetFolderName(
  value: string,
  label: string,
  reservedNames?: ReadonlySet<string>,
): string {
  const clean = value.trim();
  if (!clean) return `${label}을(를) 입력하세요.`;
  if (clean.length > ASSET_FOLDER_NAME_MAX_LENGTH) {
    return `${label}은(는) ${ASSET_FOLDER_NAME_MAX_LENGTH}자 이하로 입력하세요.`;
  }
  const invalid = Array.from(new Set(Array.from(clean).filter(ch => !/[\p{L}\p{N} _.-]/u.test(ch))));
  if (invalid.length) {
    return `${label}에 사용할 수 없는 문자가 있습니다: ${invalid.join(", ")}. 한글·영문·숫자와 공백, _, -, .만 사용할 수 있습니다.`;
  }
  if (clean === "." || clean === ".." || clean.endsWith(".")) {
    return `${label}은(는) 마침표로만 구성하거나 마침표로 끝낼 수 없습니다.`;
  }
  if (WINDOWS_RESERVED_STEMS.has(clean.split(".")[0].toUpperCase())) {
    return `${label}에 Windows 예약 이름 '${clean}'을(를) 사용할 수 없습니다.`;
  }
  if (reservedNames) {
    const folded = clean.toLocaleLowerCase();
    for (const reserved of reservedNames) {
      if (reserved.toLocaleLowerCase() === folded) {
        return `${label}에 내부 예약 이름 '${clean}'을(를) 사용할 수 없습니다.`;
      }
    }
  }
  return "";
}

export function validateAssetCharacterName(value: string, label = "캐릭터 이름"): string {
  return validateAssetFolderName(value, label, ASSET_CHARACTER_RESERVED_NAMES);
}

export function sanitizeAssetFolderName(value: string): string {
  const cleaned = value
    .replace(/[^\p{L}\p{N} _.-]+/gu, " ")
    .replace(/\s+/g, " ")
    .replace(/^[. ]+|[. ]+$/g, "")
    .slice(0, ASSET_FOLDER_NAME_MAX_LENGTH)
    .replace(/[. ]+$/g, "");
  if (!cleaned || validateAssetFolderName(cleaned, "이름")) return "";
  return cleaned;
}
