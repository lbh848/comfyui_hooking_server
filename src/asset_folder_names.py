"""Shared folder-segment validation for asset characters and background themes."""
from __future__ import annotations

from typing import Iterable

ASSET_FOLDER_NAME_MAX_LENGTH = 80
WINDOWS_RESERVED_FOLDER_STEMS = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
# Reserved by the asset runtime for its hidden uploaded-reference gallery.
ASSET_CHARACTER_RESERVED_NAMES = frozenset({"업로드이미지"})


def validate_asset_folder_name(
    name: object,
    label: str = "이름",
    *,
    reserved_names: Iterable[str] = (),
) -> str:
    """Validate and return a trimmed folder name compatible with AssetMode._safe_dirname."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label}을(를) 입력하세요.")
    clean = name.strip()
    if len(clean) > ASSET_FOLDER_NAME_MAX_LENGTH:
        raise ValueError(f"{label}은(는) {ASSET_FOLDER_NAME_MAX_LENGTH}자 이하로 입력하세요.")
    invalid = list(dict.fromkeys(
        ch for ch in clean if not (ch.isalnum() or ch in (" ", "_", "-", "."))
    ))
    if invalid:
        bad = ", ".join(repr(ch) for ch in invalid)
        raise ValueError(
            f"{label}에 사용할 수 없는 문자가 있습니다: {bad}. "
            "한글·영문·숫자와 공백, _, -, .만 사용할 수 있습니다."
        )
    if clean in {".", ".."} or clean.endswith("."):
        raise ValueError(f"{label}은(는) 마침표로만 구성하거나 마침표로 끝낼 수 없습니다.")
    if clean.split(".", 1)[0].upper() in WINDOWS_RESERVED_FOLDER_STEMS:
        raise ValueError(f"{label}에 Windows 예약 이름 {clean!r}을(를) 사용할 수 없습니다.")
    reserved_folded = {item.casefold() for item in reserved_names}
    if clean.casefold() in reserved_folded:
        raise ValueError(f"{label}에 내부 예약 이름 {clean!r}을(를) 사용할 수 없습니다.")
    return clean


def validate_asset_character_name(name: object, label: str = "캐릭터 이름") -> str:
    """Validate an asset character folder name while protecting internal reserved folders."""
    return validate_asset_folder_name(
        name,
        label,
        reserved_names=ASSET_CHARACTER_RESERVED_NAMES,
    )
