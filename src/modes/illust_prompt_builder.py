"""
IllustPromptBuilder - 삽화 모드 프롬프트 빌더

8188(ComfyUI)로부터 들어온 raw 프롬프트를 파싱하여,
봇 설정(LoRA, 캐릭터 정보)과 tags.json(아티스트/품질)을 조합해
최종 프롬프트를 빌드한다.

처리 순서:
1. RAW 선처리: 섹션 범위에 맞춰 단어 기반 규칙 적용 (server.py에서 수행)
2. 파싱: 선처리된 RAW → [NAME], [SPEAK], [SETUP], [CHAR], [SUPPLEMENT] 분리
3. 캐릭터 감지: 선처리된 NAME/장면 섹션에서 bot.json 캐릭터 이름과 매칭
4. 프롬프트 빌드: 감지된 캐릭터 정보 + 봇 설정 + tags.json → 최종 프롬프트 조립
"""

import json
import re
import traceback
from collections import deque
import time

from modes.word_rules import apply_insert_rules_to_quality_parts
from illustration_reference_assets import build_snapref_payload
from preset_catalog import resolve_preset_tags
from lora_paths import ASSET_LORA_FOLDER


# ─── 로깅 ──────────────────────────────────────────────────
_illust_build_logs: deque = deque(maxlen=20)


def get_illust_logs() -> list:
    """삽화 프롬프트 생성 로그 목록 반환."""
    return list(_illust_build_logs)


def sync_multi_char_shared_tags(positive: str) -> str:
    """최종 ANIMA artist/quality 줄을 MULTI_CHAR 공통 조립 자료와 동기화한다."""
    if not positive or "[MULTI_CHAR]" not in positive:
        return positive
    try:
        multi_match = re.search(r"(?m)(^\[MULTI_CHAR\]\r?\n)([^\r\n]*)", positive)
        if not multi_match:
            raise ValueError("MULTI_CHAR 블록을 찾지 못했습니다")
        payload = json.loads(multi_match.group(2))
        if not isinstance(payload, dict) or not payload.get("enable"):
            return positive

        def section_line(name: str) -> str:
            match = re.search(
                rf"(?m)^\[{re.escape(name)}\]\r?\n([^\r\n]*)",
                positive,
            )
            return match.group(1).strip() if match else ""

        background_prompt = str(payload.get("background_prompt") or "").strip()
        if not background_prompt:
            print("[MULTI_CHAR:PROMPT] 경고: 빈 배경 프롬프트; 제공된 공통/인물 태그로 진행")
        shared_before = [
            value
            for value in (
                section_line("ANIMA_ARTIST"),
                section_line("ANIMA_QUALITY"),
                background_prompt,
            )
            if value
        ]
        payload["shared_tag"] = {
            "before_char": shared_before,
            "after_char": [],
        }
        replacement = multi_match.group(1) + json.dumps(payload, ensure_ascii=False)
        return positive[:multi_match.start()] + replacement + positive[multi_match.end():]
    except Exception as exc:
        print(f"[MULTI_CHAR:PROMPT] 최종 artist/quality 동기화 실패: error={exc}")
        traceback.print_exc()
        raise


def log_illust_build(raw_positive: str, word_replaced_raw: str,
                     sections: dict, detected: list,
                     word_replaced: dict, final_positive: str, final_negative: str,
                     context: str = "", submitted_prompt: dict | None = None):
    """삽화 프롬프트 생성 로그 기록."""
    log_entry = {
        "timestamp": time.time(),
        "context": context,
        "raw_positive": raw_positive,
        "word_replaced_raw": word_replaced_raw,
        "parsed_setup": sections.get("setup", ""),
        "parsed_char": sections.get("char", ""),
        "parsed_supplement": sections.get("supplement", ""),
        "word_replaced_setup": word_replaced.get("setup", ""),
        "word_replaced_char": word_replaced.get("char", ""),
        "word_replaced_supplement": word_replaced.get("supplement", ""),
        "detected_characters": detected,
        "final_positive": final_positive,
        "final_negative": final_negative,
        "submitted_prompt": submitted_prompt,
    }
    _illust_build_logs.append(log_entry)
    print(f"[ILLUST_LOG] 생성 로그 기록: detected={detected}, "
          f"positive_len={len(final_positive)}, negative_len={len(final_negative)}")


class IllustPromptBuilder:
    """삽화 모드 프롬프트 빌더"""

    @staticmethod
    def parse_sections(
        positive: str,
        lb_extra: list = None,
        characters: list = None,
        character_aliases: dict[str, str] | None = None,
    ) -> dict:
        """긍정 프롬프트를 [Name], [SETUP], [CHAR], [SUPPLEMENT] 섹션으로 파싱.

        [SETUP] 앞의 텍스트는 무시한다.
        대소문자 무관하게 매칭한다.
        섹션 태그는 항상 줄의 시작에 위치해야 한다.
        섹션이 없으면 빈 문자열로 반환한다.

        lb_extra가 전달되면 파싱 직후 Name을 이용해 CHAR의 각 | 세그먼트에
        캐릭터 이름을 삽입한다 (_insert_character_names 참고).

        Returns:
            {"name": str, "speak": str, "setup": str, "char": str, "supplement": str}
        """
        if not positive:
            return {"name": "", "speak": "", "setup": "", "char": "", "supplement": ""}

        sections = {"name": "", "speak": "", "setup": "", "char": "", "supplement": ""}

        # 섹션 태그 위치 찾기 (대소문자 무관, 줄 시작 위치)
        section_names = ["SPEAK", "NAME", "SETUP", "CHAR", "SUPPLEMENT"]
        markers = []
        for name in section_names:
            for m in re.finditer(rf'^\[{name}\]', positive, re.IGNORECASE | re.MULTILINE):
                markers.append((m.start(), name, m.end()))
            # 문자열 시작 위치 (줄바꿈 없이 시작하는 경우)
            for m in re.finditer(rf'\n\[{name}\]', positive, re.IGNORECASE):
                start = m.start() + 1  # \n 이후 위치
                markers.append((start, name, start + len(f'[{name}]')))

        # 중복 제거 후 시작 위치 기준 정렬
        seen = set()
        unique_markers = []
        for pos, name, end in markers:
            if pos not in seen:
                seen.add(pos)
                unique_markers.append((pos, name, end))
        unique_markers.sort(key=lambda x: x[0])

        # 각 섹션의 내용 추출 (다음 섹션 시작 전까지)
        for i, (pos, name, tag_end) in enumerate(unique_markers):
            next_pos = unique_markers[i + 1][0] if i + 1 < len(unique_markers) else len(positive)
            content = positive[tag_end:next_pos].strip()
            key = name.lower()
            if key == "name":
                sections["name"] = content
            elif key == "speak":
                sections["speak"] = content
            elif key == "setup":
                sections["setup"] = content
            elif key == "char":
                sections["char"] = content
            elif key == "supplement":
                sections["supplement"] = content

        # CHAR 섹션에 캐릭터 이름 삽입 (lb_extra 전달 시)
        if lb_extra is not None:
            try:
                sections["char"] = IllustPromptBuilder._insert_character_names(
                    sections["char"],
                    sections["name"],
                    lb_extra,
                    characters,
                    character_aliases,
                )
            except Exception as e:
                print(f"[ILLUST_NAME_INSERT] 이름 삽입 실패 (스킵): {e}")
                import traceback
                traceback.print_exc()

        return sections

    @staticmethod
    def _insert_character_names(char_section: str, name_section: str,
                                 lb_extra: list, characters: list = None,
                                 character_aliases: dict[str, str] | None = None) -> str:
        """CHAR 섹션의 각 | 세그먼트에 캐릭터 이름 삽입.

        1. name_section을 쉼표로 분할 → 후보 이름
        2. lb_extra/캐릭터 카드/캐릭터 찾기 규칙으로 이름을 카드에 연결
        3. char_section을 | 또는 빈 줄로 분할 → 세그먼트
        4. NAME 수와 세그먼트 수가 같으면 상류의 확정 순서를 그대로 결속
        5. 구형/수동 입력처럼 수가 다를 때만 각 (세그먼트, 후보) 쌍의 교집합 산출:
           - char_tag의 모든 단어가 세그먼트 단어 집합에 있으면 매칭
           - 다중 단어 태그("long hair")가 세그먼트의 "long red hair"에도 걸리도록
        6. 점수 내림차순 그리디 1:1 배정
        7. 이미지 이름 태그 옵션이 켜져 있고 태그가 비어 있지 않을 때만 카드 이름 대신 해당 태그 삽입
        8. (absolute_tags) 매칭된 캐릭터의 절대 태그 중 세그먼트에 없는 것만 삽입
        9. 후속 캐릭터별 처리기가 읽을 수 있도록 " | " 로 재조립
        """
        if not char_section or not name_section:
            return char_section
        if not lb_extra and not character_aliases and not characters:
            return char_section

        # 1. Name에서 후보 이름 추출 (쉼표 분리)
        raw_names = [n.strip().strip('\"“”').strip() for n in name_section.split(",") if n.strip()]
        if not raw_names:
            return char_section

        # 2. lb_extra 정규 이름, 캐릭터 카드 이름 또는 캐릭터 찾기 규칙으로
        # 카드에 연결한다.
        # 별칭으로 연결된 경우 CHAR에 삽입할 프롬프트 이름은 원래 [NAME] 값을
        # 유지하고, 외형/absolute_tags 조회에만 카드 이름을 사용한다.
        lb_names = [e.get("name", "") for e in (lb_extra or []) if e.get("name")]
        lb_name_by_key = {str(name).casefold(): str(name) for name in lb_names}
        card_name_by_key = dict(lb_name_by_key)
        for character in characters or []:
            card_name = str(character.get("name") or "").strip()
            if card_name:
                card_name_by_key.setdefault(card_name.casefold(), card_name)
        alias_targets = {
            str(alias).strip().casefold(): card_name_by_key.get(
                str(target).strip().casefold(),
                "",
            )
            for alias, target in (character_aliases or {}).items()
            if str(alias).strip() and str(target).strip()
        }
        candidates = []
        card_name_by_candidate: dict[str, str] = {}
        used_card_keys = set()
        for raw in raw_names:
            raw_key = raw.casefold()
            lb_direct_match = lb_name_by_key.get(raw_key)
            card_name = card_name_by_key.get(raw_key) or alias_targets.get(raw_key)
            if not card_name or card_name.casefold() in used_card_keys:
                continue
            prompt_name = lb_direct_match or raw
            candidates.append(prompt_name)
            card_name_by_candidate[prompt_name] = card_name
            used_card_keys.add(card_name.casefold())
            if raw_key in alias_targets:
                print(
                    f"[WORD_RULE:CHARACTER_ALIAS] CHAR 삽입 이름을 카드에 연결: "
                    f"source={raw!r}, card={card_name!r}"
                )
        if not candidates:
            print(f"[ILLUST_NAME_INSERT] lb_extra에 등록된 이름 없음: {raw_names}")
            return char_section

        # 3. lb_extra 캐릭터별 태그 집합 구축
        char_tag_map: dict[str, set] = {}
        for name in candidates:
            card_name = card_name_by_candidate[name]
            char_data = next((e for e in (lb_extra or [])
                              if e.get("name", "").casefold() == card_name.casefold()), None)
            if not char_data:
                char_tag_map[name] = set()
                continue
            tags = set()
            for cat in ("appearance", "outfit"):
                for item in char_data.get(cat, []):
                    tag = (item.get("tag", "") or "").strip().lower()
                    if tag:
                        tags.add(tag)
            char_tag_map[name] = tags

        # 4. 파이프와 호환용 빈 줄 구분을 모두 실제 캐릭터 블록으로 읽는다.
        # build_raw_prompt는 NAME과 CHAR를 같은 descriptor 순서로 직렬화하므로
        # 개수가 맞는 정상 경로에서는 외형 태그로 이름을 다시 추측하면 안 된다.
        if "|" in char_section:
            segments = [s.strip() for s in char_section.split("|")]
        else:
            segments = [
                s.strip()
                for s in re.split(r"(?:\r?\n)[ \t]*(?:\r?\n)+", char_section)
            ]
        if not segments:
            return char_section

        assignment: dict[int, str] = {}
        if len(segments) == len(candidates) and all(segments):
            assignment = {
                index: name for index, name in enumerate(candidates)
            }
            print(
                "[ILLUST_NAME_INSERT] 상류 NAME/CHAR 순서로 직접 결속: "
                f"candidates={candidates}, blocks={len(segments)}"
            )
        else:
            print(
                "[ILLUST_NAME_INSERT] NAME/CHAR 수 불일치로 구형 태그 매칭 폴백: "
                f"candidates={candidates}, blocks={len(segments)}"
            )
            # 5. 구형/수동 RAW 호환: 수가 다를 때만 외형 태그 점수를 사용한다.
            scored = []
            for seg_idx, seg in enumerate(segments):
                seg_words = set(t for t in re.split(r'[\s,]+', seg.lower()) if t)
                for name in candidates:
                    tags = char_tag_map.get(name, set())
                    score = 0
                    for ct in tags:
                        ct_words = set(ct.split())
                        if ct_words and ct_words.issubset(seg_words):
                            score += 1
                    scored.append((score, seg_idx, name))
            scored.sort(key=lambda x: (-x[0], x[1], x[2]))

            used_names: set = set()
            for score, seg_idx, name in scored:
                if seg_idx in assignment or name in used_names:
                    continue
                assignment[seg_idx] = name
                used_names.add(name)
                if len(assignment) >= min(len(segments), len(candidates)):
                    break

            remaining = [n for n in candidates if n not in used_names]
            for seg_idx in range(len(segments)):
                if seg_idx in assignment:
                    continue
                if remaining:
                    assignment[seg_idx] = remaining.pop(0)
                    used_names.add(assignment[seg_idx])
                else:
                    assignment[seg_idx] = candidates[0]

        segments = IllustPromptBuilder._apply_assigned_character_identity_tags(
            segments,
            assignment,
            card_name_by_candidate,
            characters,
        )

        result = " | ".join(segments)
        print(f"[ILLUST_NAME_INSERT] 삽입 완료: candidates={candidates}, "
              f"assignment={assignment}")
        return result

    @staticmethod
    def _apply_assigned_character_identity_tags(
        segments: list[str],
        assignment: dict[int, str],
        card_name_by_candidate: dict[str, str],
        characters: list | None,
    ) -> list[str]:
        """배정된 CHAR 세그먼트에 카드의 이미지 이름/절대 태그를 적용한다."""
        updated_segments = list(segments)

        # 캐릭터별 이미지 이름 태그 옵션이 켜져 있고 태그 값이 비어 있지 않은 경우에만
        # CHAR 세그먼트에 이미지 이름 태그를 적용한다. 카드 저장명/NAME 값을 자동으로
        # 삽입하지 않아 이름표/텍스트 노이즈를 방지한다. NAME/SPEAK와 카드 식별자는
        # 수정하지 않는다.
        for seg_idx, name in assignment.items():
            seg = updated_segments[seg_idx]
            card_name = card_name_by_candidate[name]
            char_data = next((c for c in (characters or [])
                              if str(c.get("name") or "").casefold() == card_name.casefold()), None)
            use_image_name_tag = bool(
                char_data and char_data.get("use_image_name_tag") is True
            )
            image_name_tag = str(
                (char_data or {}).get("image_name_tag") or ""
            ).strip()
            if not (use_image_name_tag and image_name_tag):
                continue

            top_level_tags = IllustPromptBuilder._split_top_level_tags(seg)
            image_identity = (
                IllustPromptBuilder._tag_identity_key(image_name_tag)
                or image_name_tag.casefold()
            )
            existing_identities = {
                IllustPromptBuilder._tag_identity_key(tag)
                or IllustPromptBuilder._top_level_tag_core(tag)
                for tag in top_level_tags
            }
            replace_keys = {name.casefold(), card_name.casefold()}
            replaced_tags = []
            inserted = False
            for tag in top_level_tags:
                tag_core = IllustPromptBuilder._top_level_tag_core(tag)
                tag_identity = IllustPromptBuilder._tag_identity_key(tag) or tag_core
                if tag_identity == image_identity:
                    if not inserted:
                        replaced_tags.append(
                            IllustPromptBuilder._prefer_tag_variant(tag, image_name_tag)
                        )
                        inserted = True
                    continue
                if tag_core in replace_keys:
                    if image_identity not in existing_identities and not inserted:
                        replaced_tags.append(image_name_tag)
                        inserted = True
                    continue
                replaced_tags.append(tag)
            if not inserted:
                replaced_tags.insert(0, image_name_tag)
            updated_segments[seg_idx] = ", ".join(replaced_tags)
            print(
                f"[ILLUST_NAME_INSERT] 이미지 이름 태그 적용: "
                f"char={card_name!r}, tag={image_name_tag!r}"
            )

        # 매칭된 캐릭터의 absolute_tags 주입 (이미 있으면 스킵, 가중치 변형은 중복 대신 승격)
        if characters:
            for seg_idx, name in assignment.items():
                card_name = card_name_by_candidate[name]
                char_data = next((c for c in characters
                                  if c.get("name", "").casefold() == card_name.casefold()), None)
                if not char_data:
                    continue
                abs_raw = char_data.get("absolute_tags", "") or ""
                abs_tags = IllustPromptBuilder.deduplicate_tag_list(
                    IllustPromptBuilder._split_top_level_tags(abs_raw)
                )
                if not abs_tags:
                    continue
                seg = updated_segments[seg_idx]
                seg_tags = IllustPromptBuilder.deduplicate_tag_list(
                    IllustPromptBuilder._split_top_level_tags(seg)
                )
                key_to_index = {
                    IllustPromptBuilder._tag_identity_key(tag): idx
                    for idx, tag in enumerate(seg_tags)
                    if IllustPromptBuilder._tag_identity_key(tag)
                }
                seg_lower = re.sub(r"\\([()])", r"\1", seg).lower()
                to_insert = []
                for tag in abs_tags:
                    tag_key = IllustPromptBuilder._tag_identity_key(tag)
                    if tag_key and tag_key in key_to_index:
                        existing_idx = key_to_index[tag_key]
                        seg_tags[existing_idx] = IllustPromptBuilder._prefer_tag_variant(
                            seg_tags[existing_idx], tag
                        )
                        continue
                    unescaped_tag = re.sub(r"\\([()])", r"\1", tag).lower()
                    pattern = r'(?<![a-zA-Z0-9_])' + re.escape(unescaped_tag) + r'(?![a-zA-Z0-9_])'
                    if re.search(pattern, seg_lower):
                        continue
                    to_insert.append(tag)
                if to_insert:
                    seg_tags = to_insert + seg_tags
                    print(f"[ILLUST_NAME_INSERT] absolute_tags 삽입: "
                          f"char={name}, tags={to_insert}")
                updated_segments[seg_idx] = ", ".join(
                    IllustPromptBuilder.deduplicate_tag_list(seg_tags)
                )

        return updated_segments

    @staticmethod
    def apply_bound_character_identity_tags(
        char_section: str,
        character_names: list[str],
        characters: list | None,
    ) -> str:
        """이미 슬롯 순서가 확정된 CHAR에 정상 삽화와 같은 카드 태그를 적용한다.

        편하게 수정은 LLM 결과를 슬롯 이름에 먼저 결속하므로 외형 점수로 다시
        캐릭터를 추정하지 않고, 전달된 순서를 그대로 사용한다.
        """
        names = [str(name or "").strip() for name in (character_names or [])]
        segments = [segment.strip() for segment in str(char_section or "").split("|")]
        if not names or any(not name for name in names):
            print(
                f"[ILLUST_NAME_INSERT] 결속 CHAR 이름이 비어 있음: "
                f"character_names={character_names!r}"
            )
            raise ValueError("결속 CHAR에 적용할 캐릭터 이름이 비어 있습니다")
        if len(segments) != len(names) or any(not segment for segment in segments):
            print(
                f"[ILLUST_NAME_INSERT] 결속 CHAR 슬롯 수 불일치: "
                f"characters={names}, segments={segments}"
            )
            raise ValueError(
                "결속 CHAR의 캐릭터 수와 장면 블록 수가 다릅니다: "
                f"characters={len(names)}, blocks={len(segments)}"
            )

        character_by_key = {
            str(character.get("name") or "").strip().casefold(): character
            for character in (characters or [])
            if isinstance(character, dict)
            and str(character.get("name") or "").strip()
        }
        missing = [name for name in names if name.casefold() not in character_by_key]
        if missing:
            print(
                f"[ILLUST_NAME_INSERT] 결속 CHAR 카드 조회 실패: "
                f"missing={missing}, available={sorted(character_by_key)}"
            )
            raise ValueError(
                "결속 CHAR의 캐릭터 카드를 찾을 수 없습니다: " + ", ".join(missing)
            )

        canonical_names = [
            str(character_by_key[name.casefold()].get("name") or "").strip()
            for name in names
        ]
        assignment = {index: name for index, name in enumerate(canonical_names)}
        card_name_by_candidate = {name: name for name in canonical_names}
        updated = IllustPromptBuilder._apply_assigned_character_identity_tags(
            segments,
            assignment,
            card_name_by_candidate,
            list(character_by_key.values()),
        )
        result = " | ".join(updated)
        print(
            f"[ILLUST_NAME_INSERT] 결속 CHAR 카드 태그 적용 완료: "
            f"characters={canonical_names}"
        )
        return result

    @staticmethod
    def _split_top_level_tags(text: str) -> list[str]:
        """괄호 내부와 이스케이프된 쉼표를 보존해 최상위 태그만 나눈다."""
        tags = []
        current = []
        stack = []
        closing_for = {"(": ")", "[": "]", "{": "}"}
        escaped = False
        for char in text or "":
            if escaped:
                current.append(char)
                escaped = False
                continue
            if char == "\\":
                current.append(char)
                escaped = True
                continue
            if char in closing_for:
                stack.append(closing_for[char])
                current.append(char)
                continue
            if stack and char == stack[-1]:
                stack.pop()
                current.append(char)
                continue
            if char == "," and not stack:
                tag = "".join(current).strip()
                if tag:
                    tags.append(tag)
                current = []
                continue
            current.append(char)
        tag = "".join(current).strip()
        if tag:
            tags.append(tag)
        return tags

    @staticmethod
    def _has_matching_outer_parens(text: str) -> bool:
        """Return True when ``text`` is wrapped in a single balanced ``(...)`` pair."""
        if len(text) < 2 or not text.startswith("(") or not text.endswith(")"):
            return False
        depth = 0
        escaped = False
        for index, char in enumerate(text):
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and index < len(text) - 1:
                    return False
                if depth < 0:
                    return False
        return depth == 0

    @staticmethod
    def _top_level_tag_core(tag: str) -> str:
        """단일 최상위 태그의 단순 괄호/가중치를 벗긴 비교용 이름."""
        core = str(tag or "").strip()
        weighted = re.fullmatch(
            r"\(\s*(?P<tag>.+?)\s*:\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*\)",
            core,
        )
        if weighted and IllustPromptBuilder._has_matching_outer_parens(core):
            return weighted.group("tag").strip().casefold()
        if IllustPromptBuilder._has_matching_outer_parens(core):
            return core[1:-1].strip().casefold()
        return core.casefold()

    @staticmethod
    def _is_weighted_tag(tag: str) -> bool:
        """Return True when a top-level tag has explicit emphasis syntax such as ``(tag:1.2)``."""
        core = str(tag or "").strip()
        if (
            re.fullmatch(
                r"\(\s*.+?\s*:\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*\)",
                core,
            )
            and IllustPromptBuilder._has_matching_outer_parens(core)
        ):
            return True
        if IllustPromptBuilder._has_matching_outer_parens(core):
            return True
        return core.startswith("[") and core.endswith("]") and not core.endswith("\\]")

    @staticmethod
    def _tag_identity_key(tag: str) -> str:
        """Canonical tag identity ignoring outer emphasis weights/parens, escaped parens, underscores, and extra whitespace."""
        core = str(tag or "").strip()
        while core:
            weighted = re.fullmatch(
                r"\(\s*(?P<tag>.+?)\s*:\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*\)",
                core,
            )
            if weighted and IllustPromptBuilder._has_matching_outer_parens(core):
                core = weighted.group("tag").strip()
                continue
            if IllustPromptBuilder._has_matching_outer_parens(core):
                core = core[1:-1].strip()
                continue
            if core.startswith("[") and core.endswith("]") and not core.endswith("\\]"):
                core = core[1:-1].strip()
                continue
            break
        core = re.sub(r"\\([()])", r"\1", core)
        core = core.replace("_", " ")
        core = re.sub(r"\s+", " ", core).strip()
        return core.casefold()

    @staticmethod
    def _prefer_tag_variant(existing: str, candidate: str) -> str:
        """When two tags share the same canonical identity, prefer weighted or escaped-paren syntax."""
        existing_weighted = IllustPromptBuilder._is_weighted_tag(existing)
        candidate_weighted = IllustPromptBuilder._is_weighted_tag(candidate)
        if candidate_weighted and not existing_weighted:
            return candidate
        if existing_weighted and not candidate_weighted:
            return existing
        existing_escaped = ("\\(" in existing or "\\)" in existing)
        candidate_escaped = ("\\(" in candidate or "\\)" in candidate)
        if candidate_escaped and not existing_escaped:
            return candidate
        return existing

    @staticmethod
    def deduplicate_tag_list(tags: list[str] | tuple[str, ...]) -> list[str]:
        """Deduplicate tags in order, preserving explicit weights and Comfy-escaped parens."""
        result: list[str] = []
        index_by_key: dict[str, int] = {}
        for raw in tags or []:
            tag = str(raw or "").strip()
            if not tag:
                continue
            key = IllustPromptBuilder._tag_identity_key(tag)
            if not key:
                continue
            existing_index = index_by_key.get(key)
            if existing_index is None:
                index_by_key[key] = len(result)
                result.append(tag)
            else:
                result[existing_index] = IllustPromptBuilder._prefer_tag_variant(
                    result[existing_index], tag
                )
        return result

    @staticmethod
    def deduplicate_tag_string(text: str, *, per_segment: bool = False) -> str:
        """Deduplicate comma-separated tags (optionally per ``|``-separated character segment)."""
        source = str(text or "")
        if not source.strip():
            return source.strip()
        if per_segment and "|" in source:
            segments = [
                ", ".join(
                    IllustPromptBuilder.deduplicate_tag_list(
                        IllustPromptBuilder._split_top_level_tags(segment)
                    )
                )
                for segment in source.split("|")
            ]
            return " | ".join(segments)
        return ", ".join(
            IllustPromptBuilder.deduplicate_tag_list(
                IllustPromptBuilder._split_top_level_tags(source)
            )
        )

    @staticmethod
    def deduplicate_character_profile_fields(
        *,
        gender_tag: str = "",
        appearance: list | str = (),
        face_tags: list | str = "",
        eye_tags: list | str = "",
        absolute_tags: list | str = "",
    ) -> dict:
        """Deduplicate overlapping identity tags across character card fields for LLM input.

        The card editor syncs face/eye/absolute tags into ``appearance`` so single-field
        consumers see the complete character appearance. Sending every field verbatim to an
        LLM repeats those same tags two or three times and causes duplicated prompt output.

        Each unique tag is kept once in its most specific semantic field:
        ``gender_tag`` > ``absolute_tags`` > ``eye_tags`` > ``appearance`` > ``face_tags``.
        When ``appearance`` is supplied and non-empty, any residual ``face_tags`` entries are
        folded onto the end of ``appearance`` (and ``face_tags`` is cleared) so multi-color hair
        and identity tags stay together in original card order for LLM consumers, while
        ``face_tags``-only callers (such as Face Detailer) remain unchanged.
        Weighted or escaped-paren variants from lower-priority fields are promoted to the
        owning field (except ``gender_tag``) so user weights are preserved without duplication.
        """
        def parse_field(value) -> tuple[bool, list[tuple[str, object]]]:
            if isinstance(value, list):
                items: list[tuple[str, object]] = []
                for entry in value:
                    if isinstance(entry, dict):
                        tag = str(entry.get("tag") or "").strip()
                        if tag:
                            items.append((tag, dict(entry)))
                    else:
                        tag = str(entry or "").strip()
                        if tag:
                            items.append((tag, tag))
                return True, items
            text = str(value or "").strip()
            tags = IllustPromptBuilder._split_top_level_tags(text) if text else []
            return False, [(tag, tag) for tag in tags]

        def update_entry(entry: object, new_tag: str) -> object:
            if isinstance(entry, dict):
                return {**entry, "tag": new_tag}
            return new_tag

        gender_str = str(gender_tag or "").strip()
        owned_keys: set[str] = set()
        if gender_str:
            whole_gender_key = IllustPromptBuilder._tag_identity_key(gender_str)
            if whole_gender_key:
                owned_keys.add(whole_gender_key)
            for part in IllustPromptBuilder._split_top_level_tags(gender_str):
                part_key = IllustPromptBuilder._tag_identity_key(part)
                if part_key:
                    owned_keys.add(part_key)

        field_order = (
            ("absolute_tags", absolute_tags),
            ("eye_tags", eye_tags),
            ("appearance", appearance),
            ("face_tags", face_tags),
        )
        parsed = {name: parse_field(raw) for name, raw in field_order}
        kept_entries: dict[str, list[tuple[str, object]]] = {name: [] for name, _ in field_order}
        owner_slot: dict[str, tuple[str, int]] = {}

        for name, _ in field_order:
            _, items = parsed[name]
            for tag, entry in items:
                tag_key = IllustPromptBuilder._tag_identity_key(tag)
                if not tag_key:
                    continue
                if tag_key in owned_keys:
                    continue
                # Also skip compound entries whose comma-separated parts are all already owned.
                sub_parts = IllustPromptBuilder._split_top_level_tags(tag)
                if len(sub_parts) > 1:
                    sub_keys = [IllustPromptBuilder._tag_identity_key(part) for part in sub_parts]
                    if sub_keys and all(sk in owned_keys or sk in owner_slot for sk in sub_keys):
                        continue
                existing = owner_slot.get(tag_key)
                if existing is not None:
                    owner_field, owner_index = existing
                    prev_tag, prev_entry = kept_entries[owner_field][owner_index]
                    preferred = IllustPromptBuilder._prefer_tag_variant(prev_tag, tag)
                    if preferred != prev_tag:
                        kept_entries[owner_field][owner_index] = (
                            preferred,
                            update_entry(prev_entry, preferred),
                        )
                    continue
                owner_slot[tag_key] = (name, len(kept_entries[name]))
                kept_entries[name].append((tag, entry))

        if parsed["appearance"][1] and kept_entries["face_tags"]:
            appearance_uses_dicts = parsed["appearance"][0] and any(
                isinstance(entry, dict) for _, entry in parsed["appearance"][1]
            )
            for tag, entry in kept_entries["face_tags"]:
                if appearance_uses_dicts:
                    folded_entry = dict(entry) if isinstance(entry, dict) else {"tag": tag}
                else:
                    folded_entry = tag
                kept_entries["appearance"].append((tag, folded_entry))
            kept_entries["face_tags"] = []

        result: dict[str, object] = {"gender_tag": gender_str}
        for name, _ in field_order:
            is_list, _ = parsed[name]
            entries = kept_entries[name]
            if is_list:
                result[name] = [entry for _, entry in entries]
            else:
                result[name] = ", ".join(tag for tag, _ in entries)
        return result

    @staticmethod
    def remove_active_trigger_tags(
        text: str,
        triggers: list[str] | tuple[str, ...] | set[str] | str | None,
        *,
        context: str = "",
    ) -> str:
        """렌더링 본문에서 별도로 선행 배치되는 LoRA 트리거만 제거한다.

        NAME 기반 CHAR 식별 태그는 내부 캐릭터 매핑에 필요하지만, 같은 값이
        활성 LoRA 트리거이면 최종 프롬프트에서는 이미 맨 앞에 배치된다. 이
        함수는 쉼표로 분리된 *독립 최상위 태그*만 정확히 비교하므로
        ``Shiho walks ...`` 같은 서술문이나 부분 문자열은 건드리지 않는다.
        """
        source = str(text or "")
        if not source.strip() or not triggers:
            return source

        trigger_values = [triggers] if isinstance(triggers, str) else list(triggers)
        trigger_keys = {
            IllustPromptBuilder._top_level_tag_core(tag)
            for value in trigger_values
            for tag in IllustPromptBuilder._split_top_level_tags(str(value or ""))
            if IllustPromptBuilder._top_level_tag_core(tag)
        }
        if not trigger_keys:
            return source

        cleaned_segments = []
        removed = []
        for segment in source.split("|"):
            kept_tags = []
            for tag in IllustPromptBuilder._split_top_level_tags(segment):
                if IllustPromptBuilder._top_level_tag_core(tag) in trigger_keys:
                    removed.append(tag)
                    continue
                kept_tags.append(tag)
            cleaned_segments.append(", ".join(kept_tags))

        cleaned = " | ".join(cleaned_segments)
        if removed:
            print(
                f"[ILLUST_TRIGGER_DEDUP] 렌더링 본문의 중복 트리거 제거: "
                f"context={context or 'unspecified'}, removed={removed}"
            )
        return cleaned

    @staticmethod
    def detect_characters_from_name(
        name_section: str,
        char_names: list,
        character_aliases: dict[str, str] | None = None,
    ) -> list:
        """[Name] 섹션만 보고 대소문자 무관 완전일치로 감지.

        삽화 프롬프트의 [Name]은 발화자/등장인 지정 필드이므로, 여기에 적힌
        이름과 bot.json 캐릭터 이름을 "정확히" 일치시킨다. setup/char/supplement
        산문에 캐릭터 이름이 언급되는 것으로 인한 오감지를 원천 차단한다.
        예: supplement에 "version of Angel-in-us," 가 적혀 [Angel-in-us]가
        잘못 걸리는 것을 방지. [Name]="Angel-in-us_reallife"인 경우
        [Angel-in-us]는 일치하지 않으므로 감지되지 않는다.

        Args:
            name_section: [Name] 섹션 원문 (쉼표로 다중 지정 가능)
            char_names: bot.json의 캐릭터 이름 리스트
            character_aliases: 인식 이름(casefold) -> 캐릭터 카드 이름 매핑

        Returns:
            감지된 캐릭터 이름 리스트 (bot.json 원래 대소문자, 중복 제거)
        """
        if not name_section:
            return []
        raw_names = [n.strip() for n in name_section.split(",") if n.strip()]
        canonical_by_key = {
            str(name).strip().casefold(): str(name).strip()
            for name in (char_names or [])
            if str(name).strip()
        }
        alias_map = {
            str(alias).strip().casefold(): canonical_by_key.get(
                str(target).strip().casefold(),
                "",
            )
            for alias, target in (character_aliases or {}).items()
            if str(alias).strip() and str(target).strip()
        }
        detected = []
        for raw in raw_names:
            raw_key = raw.strip('\"“”').strip().casefold()
            match = canonical_by_key.get(raw_key) or alias_map.get(raw_key)
            if match and match not in detected:
                detected.append(match)
                if raw_key in alias_map:
                    print(
                        f"[WORD_RULE:CHARACTER_ALIAS] NAME 인식 이름으로 카드 감지: "
                        f"source={raw!r}, card={match!r}"
                    )
        return detected

    @staticmethod
    def resolve_multi_char_character_order(
        ordered_names: list,
        char_names: list,
        character_aliases: dict[str, str] | None = None,
    ) -> tuple[list[str], list[str | None]]:
        """Resolve registered mask names while preserving arbitrary prompt-only names.

        The first result is the canonical left-to-right order used by prompt and mask
        metadata.  The parallel second result contains the matched card name or None
        when the character exists only in CALL2/mask prompts.
        """
        resolved_order: list[str] = []
        matched_card_order: list[str | None] = []
        for index, value in enumerate(ordered_names or [], start=1):
            raw_name = str(value or "").strip()
            if not raw_name:
                error = f"마스크 캐릭터 이름이 비어 있습니다: index={index}"
                print(f"[MULTI_CHAR:PROMPT] {error}, ordered={ordered_names!r}")
                raise ValueError(error)
            matched_cards = IllustPromptBuilder.detect_characters_from_name(
                raw_name,
                char_names,
                character_aliases,
            )
            if len(matched_cards) > 1:
                error = (
                    f"마스크 캐릭터 이름이 여러 카드에 연결되었습니다: "
                    f"name={raw_name!r}, matched={matched_cards}"
                )
                print(f"[MULTI_CHAR:PROMPT] {error}")
                raise ValueError(error)
            if matched_cards:
                resolved_order.append(matched_cards[0])
                matched_card_order.append(matched_cards[0])
                continue
            resolved_order.append(raw_name)
            matched_card_order.append(None)
            print(
                f"[MULTI_CHAR:PROMPT] 미등록 캐릭터를 프롬프트 전용으로 유지: "
                f"name={raw_name!r}, card_metadata=disabled"
            )

        folded = [name.casefold() for name in resolved_order]
        if len(set(folded)) != len(folded):
            error = (
                f"카드 연결 후 마스크 캐릭터 이름이 중복되었습니다: "
                f"source={ordered_names}, resolved={resolved_order}"
            )
            print(f"[MULTI_CHAR:PROMPT] {error}")
            raise ValueError(error)
        return resolved_order, matched_card_order

    @staticmethod
    def detect_characters(
        text_sections: list,
        char_names: list,
        character_aliases: dict[str, str] | None = None,
    ) -> list:
        """모든 텍스트 섹션에서 캐릭터 이름 포함 여부로 감지 (폴백용).

        [Name] 섹션이 비어있는 엣지케이스용 폴백. 정상적으로 [Name]이 채워지는
        삽화 프롬프트에서는 detect_characters_from_name()을 우선 사용한다.
        산문(supplement)에 캐릭터 이름이 언급되면 오감지될 수 있으므로
        폴백로만 사용할 것.

        대소문자 무관하게 검색하되, 결과는 bot.json의 원래 대소문자로 반환한다.
        감지된 순서를 유지하고 중복을 제거한다.

        Args:
            text_sections: 검색할 텍스트 리스트 ([setup, char, supplement])
            char_names: bot.json의 캐릭터 이름 리스트
            character_aliases: 인식 이름(casefold) -> 캐릭터 카드 이름 매핑

        Returns:
            감지된 캐릭터 이름 리스트 (원래 대소문자)
        """
        detected = []
        combined = " ".join(s for s in text_sections if s)
        combined_casefold = combined.casefold()
        tokens = set(t.casefold() for t in re.split(r'[\s,]+', combined) if t)
        aliases_by_card: dict[str, list[str]] = {}
        canonical_by_key = {
            str(name).strip().casefold(): str(name).strip()
            for name in (char_names or [])
            if str(name).strip()
        }
        for alias, target in (character_aliases or {}).items():
            alias_text = str(alias).strip()
            canonical_target = canonical_by_key.get(str(target).strip().casefold())
            if alias_text and canonical_target:
                aliases_by_card.setdefault(canonical_target.casefold(), []).append(alias_text)

        for name in char_names:
            candidates = [str(name)] + aliases_by_card.get(str(name).casefold(), [])
            matched_candidate = ""
            for candidate in candidates:
                candidate_key = candidate.casefold()
                if " " in candidate:
                    # 공백 포함 이름: 전체 구문이 단어 경계 안에 있는지 확인
                    pattern = r'(?<![a-zA-Z0-9])' + re.escape(candidate_key) + r'(?![a-zA-Z0-9])'
                    if re.search(pattern, combined_casefold):
                        matched_candidate = candidate
                        break
                elif candidate_key in tokens:
                    # 단일 단어 이름: 기존 토큰 정확일치
                    matched_candidate = candidate
                    break
            if matched_candidate and name not in detected:
                detected.append(name)
                if matched_candidate.casefold() != str(name).casefold():
                    print(
                        f"[WORD_RULE:CHARACTER_ALIAS] 폴백 인식 이름으로 카드 감지: "
                        f"source={matched_candidate!r}, card={name!r}"
                    )

        return detected

    @staticmethod
    def _resolve_lora_path(lora: dict) -> str:
        """source에 따라 lora_path에 올바른 접두사를 적용한다.

        - asset: SOYA_CHAR_LORA\\SOYA_ASSET_LORA\\<lora_path>
        - bot:    SOYA_CHAR_LORA\\SOYA_BOT_LORA\\<lora_path>
        - instance: SOYA_CHAR_LORA\\SOYA_INSTANCE_LORA\\<lora_path>
        - style:  SOYA_CHAR_LORA\\SOYA_STYLE_LORA\\<lora_path>

        기존 bot.json에 파일명만 저장된 봇 LoRA의 경우,
        bot_name/project_name/character/preview_url 메타데이터로
        전체 상대경로를 복원한다.
        """
        source = lora.get("source", "asset")
        raw = lora.get("lora_path", "")

        # The V6 resource library already returns a path relative to models/loras.
        if source == "library":
            return raw

        # 봇 LoRA: 파일명만 저장된 구버전 호환
        if source == "bot":
            # 이미 디렉토리 구분자가 있으면 전체 경로로 간주
            if "\\" in raw or "/" in raw:
                resolved = raw
            else:
                # 파일명만 있으므로 메타데이터로 복원
                bot_name = lora.get("bot_name", "")
                project_name = lora.get("project_name", "")
                character = lora.get("character", "")
                session = ""
                preview_url = lora.get("preview_url", "")
                # preview_url: /api/bot_lora/trained/preview/<bot>/<proj>/<char>/<session>/<file>
                parts = preview_url.strip("/").split("/")
                # 인덱스: api / bot_lora / trained / preview / bot / proj / char / session / file
                if len(parts) >= 9 and parts[0] == "api":
                    session = parts[7]
                if bot_name and project_name and character and session and raw:
                    resolved = f"{bot_name}\\Lora\\{project_name}\\{character}\\{session}\\{raw}"
                    print(f"[ILLUST_LORA_PATH] 봇 LoRA 경로 복원: {raw} -> {resolved}")
                else:
                    print(f"[ILLUST_LORA_PATH] 봇 LoRA 경로 복원 실패 (메타데이터 부족): bot={bot_name}, proj={project_name}, char={character}, session={session}, file={raw}")
                    resolved = raw
            return f"SOYA_CHAR_LORA\\SOYA_BOT_LORA\\{resolved}"

        if source == "instance":
            return f"SOYA_CHAR_LORA\\SOYA_INSTANCE_LORA\\{raw}"

        if source == "style":
            return f"SOYA_CHAR_LORA\\SOYA_STYLE_LORA\\{raw}"

        # asset
        return f"SOYA_CHAR_LORA\\{ASSET_LORA_FOLDER}\\{raw}"

    def build_positive_prompt(
        self,
        setup: str,
        char: str,
        supplement: str,
        detected_chars: list,
        bot: dict,
        tags: dict,
        settings: dict,
        bot_name: str,
        multi_char_context: dict | None = None,
        insert_rules: list[dict] | None = None,
        reference_regions: list[dict] | None = None,
    ) -> str:
        """최종 긍정 프롬프트 빌드.

        ANIMA 섹션: 트리거워드 + 아티스트 + 품질 + setup + char + supplement
        SDXL 섹션: 트리거워드 + 아티스트 + 품질 + setup + char
        메타데이터: CHAR_LIST, CACHE_PATH, FACE_ID, LORA, HRF, IMG, FD/HD/ED, END
        """
        characters = bot.get("characters", [])
        registered_character_names = {
            str(character.get("name") or "").strip().casefold()
            for character in characters
            if isinstance(character, dict) and str(character.get("name") or "").strip()
        }
        registered_detected_chars = [
            name for name in detected_chars
            if str(name or "").strip().casefold() in registered_character_names
        ]
        prompt_only_chars = [
            name for name in detected_chars
            if str(name or "").strip().casefold() not in registered_character_names
        ]
        if prompt_only_chars:
            print(
                f"[MULTI_CHAR:PROMPT] 미등록 캐릭터 카드 메타데이터 제외: "
                f"names={prompt_only_chars}, excluded=[cache, face_id, lora, face_lora]"
            )

        # ─── 캐릭터 수에 따른 구도/생성 설정 선택 ───
        is_multi = len(detected_chars) >= 2

        # ─── 감지된 캐릭터의 LoRA/트리거워드 정보 수집 ───
        anima_triggers = []
        anima_triggers_by_char = {name: [] for name in detected_chars}
        anima_shared_triggers = []
        sdxl_triggers = []
        anima_loras = []
        sdxl_loras = []
        all_face_loras = []

        for char_name in detected_chars:
            char_data = next((c for c in characters if c["name"] == char_name), None)
            if not char_data:
                continue
            # Apply the old solo setting to every scene, including an explicitly
            # empty list. Newly edited cards store only the shared loras field.
            for lora in char_data.get("loras_solo", char_data.get("loras", [])) or []:
                trigger = lora.get("trigger", char_name)
                base = lora.get("BASE", "anima")
                if base == "moss" and lora.get("enabled") is False:
                    continue
                lora_path = self._resolve_lora_path(lora)
                strength = lora.get("strength", 0.8)

                if base in {"anima", "moss"}:
                    if trigger not in anima_triggers:
                        anima_triggers.append(trigger)
                    if trigger not in anima_triggers_by_char[char_name]:
                        anima_triggers_by_char[char_name].append(trigger)
                    anima_loras.append({
                        "lora_path": lora_path,
                        "str": strength,
                        "BASE": base,
                        "CHAR": char_name,
                        **({"trigger": trigger} if base == "moss" else {}),
                    })
                elif base == "sdxl":
                    if trigger not in sdxl_triggers:
                        sdxl_triggers.append(trigger)
                    sdxl_loras.append({
                        "lora_path": lora_path,
                        "str": strength,
                        "BASE": "sdxl",
                        "CHAR": char_name,
                    })

            # face_loras 수집
            for flora in char_data.get("face_loras", []):
                flora_path = self._resolve_lora_path(flora)
                item = {
                    "lora_path": flora_path,
                    "str": flora.get("strength", 0.8),
                    "BASE": flora.get("BASE", "anima"),
                    "CHAR": char_name
                }
                upscale_size = str(settings.get("face_lora_upscale_size", "") or "").strip()
                if upscale_size:
                    item["UPSCALE_SIZE"] = upscale_size
                all_face_loras.append(item)

            # 그림체(스타일) LoRA는 캐릭터 카드에서 수집하지 않는다.
            # 모델 프리셋의 공통 LoRA(STYLE_LORA_DATA)로만 적용한다.

        # ─── 아티스트 프리셋 태그 ───
        anima_artist_preset_name = settings.get("anima_artist_preset", "")
        sdxl_artist_preset_name = settings.get("sdxl_artist_preset", "")

        anima_artist_tags = resolve_preset_tags(tags, "artist_presets", anima_artist_preset_name)
        sdxl_artist_tags = resolve_preset_tags(tags, "artist_presets", sdxl_artist_preset_name)

        # Only the selected quality presets contribute tags.
        anima_quality_preset_name = settings.get("anima_quality_preset", "")
        sdxl_quality_preset_name = settings.get("sdxl_quality_preset", "")

        anima_quality_tags = resolve_preset_tags(tags, "quality_presets", anima_quality_preset_name)
        quality_tags = resolve_preset_tags(tags, "quality_presets", sdxl_quality_preset_name)
        anima_background_tags = resolve_preset_tags(tags, "background_presets", settings.get("anima_background_preset", ""))
        sdxl_background_tags = resolve_preset_tags(tags, "background_presets", settings.get("sdxl_background_preset", ""))

        # ─── ANIMA 품질 파트 (품질 태그만) ───
        anima_quality_parts = []
        for t in anima_quality_tags:
            if t.strip():
                anima_quality_parts.append(t.strip())

        # ─── ANIMA 트리거 (맨 앞 보장) ───
        anima_trigger_clean = [t.strip() for t in anima_triggers if t.strip()]
        sdxl_trigger_clean = [t.strip() for t in sdxl_triggers if t.strip()]
        global_render_char = char
        if (isinstance(multi_char_context, dict) and multi_char_context.get("enable")
                and len(detected_chars) >= 2):
            # DETAIL's unweighted regional solo stays in char_inform and face
            # prompts; whole-image ANIMA/SDXL conditioning must keep the cast.
            global_segments = []
            for segment in char.split("|"):
                region_tags = self._split_top_level_tags(segment)
                global_tags = [tag for tag in region_tags if tag.strip().casefold() != "solo"]
                if len(global_tags) != len(region_tags):
                    print(f"[MULTI_CHAR:PROMPT] 영역 solo는 전체 이미지 본문에서 제외: "
                          f"characters={detected_chars!r}, segment={segment!r}")
                global_segments.append(", ".join(global_tags))
            global_render_char = " | ".join(global_segments)
        # NAME 기반 CHAR 식별 태그는 캐릭터/얼굴 매핑용 원본 ``char``에는
        # 유지하되, 모델별 렌더링 본문에서는 이미 맨 앞에 놓인 활성 트리거와
        # 정확히 같은 독립 태그만 제거한다.
        anima_render_char = self.deduplicate_tag_string(
            self.remove_active_trigger_tags(
                global_render_char,
                anima_trigger_clean,
                context="ANIMA CHAR",
            ),
            per_segment=True,
        )
        sdxl_render_char = self.deduplicate_tag_string(
            self.remove_active_trigger_tags(
                global_render_char,
                sdxl_trigger_clean,
                context="SDXL CHAR",
            ),
            per_segment=True,
        )

        # Count the selected cast, never the anonymous fragment or narrative.
        # Card person types are authoritative; prompt-only people use their own
        # already-bound image tags. This is tag syntax, not scene inference.
        count_tag_pattern = re.compile(r"\d+(?:girls?|boys?|others?)")
        person_types = {}
        char_segments = char.split("|")
        person_sources = dict(zip(detected_chars, char_segments)) if len(char_segments) == len(detected_chars) else {}
        if isinstance(multi_char_context, dict) and multi_char_context.get("enable"):
            person_sources.update(zip(multi_char_context.get("char_name_list") or [],
                                      multi_char_context.get("char_inform") or []))
        for char_name in detected_chars:
            char_data = next((c for c in characters if c["name"] == char_name), {})
            person_type = next((
                match for tag in self._split_top_level_tags(char_data.get("gender_tag", ""))
                if (match := re.fullmatch(r"(?:1)?(girl|boy|other)", self._top_level_tag_core(tag)))
            ), None)
            if person_type:
                person_types[char_name] = person_type.group(1)
                continue
            supplied_types = {
                match.group(1)
                for tag in self._split_top_level_tags(person_sources.get(char_name, ""))
                if (match := re.fullmatch(r"(?:1)?(girl|boy|other)", self._top_level_tag_core(tag)))
            }
            if len(supplied_types) == 1:
                person_types[char_name] = supplied_types.pop()
            else:
                print(f"[ILLUST_COUNT] 인물 유형을 확정할 태그 없음, 기존 전체 인원수 유지: "
                      f"name={char_name!r}, gender_tag={char_data.get('gender_tag')!r}, "
                      f"positive={person_sources.get(char_name)!r}")
        person_totals = {}
        for kind in person_types.values():
            person_totals[kind] = person_totals.get(kind, 0) + 1
        whole_count_tags = [f"{count}{kind}{'s' if count > 1 else ''}"
                            for kind, count in person_totals.items()]

        # ─── ANIMA 아티스트 파트 ───
        anima_artist_parts = [t.strip() for t in anima_artist_tags if t.strip()]

        # ─── ANIMA 콘텐츠 파트 (품질/트리거/성별/아티스트 제외) ───
        anima_content_core = []
        # 1. setup
        if setup.strip():
            anima_content_core.append(setup.strip())
        # 2. char
        if anima_render_char.strip():
            anima_content_core.append(anima_render_char.strip())
        # 3. supplement
        if supplement.strip():
            anima_content_core.append(supplement.strip())

        # ─── SDXL 섹션 조립 ───
        sdxl_quality_parts = [t.strip() for t in quality_tags if t.strip()]
        sdxl_artist_parts = [t.strip() for t in sdxl_artist_tags if t.strip()]

        sdxl_content_core = []
        # 1. setup
        if setup.strip():
            sdxl_content_core.append(setup.strip())
        # 2. char (supplement 없음)
        if sdxl_render_char.strip():
            sdxl_content_core.append(sdxl_render_char.strip())

        # ─── 품질 뒤 강제 삽입 규칙 ───
        # 조립 전에 품질 배열에 반영해야 개별 품질 블록뿐 아니라 실제 생성에
        # 쓰이는 ANIMA_ALL/SDXL 합본에도 같은 위치와 내용으로 포함된다.
        anima_quality_parts, sdxl_quality_parts, applied_insert_rules = (
            apply_insert_rules_to_quality_parts(
                anima_quality_parts,
                anima_trigger_clean + anima_artist_parts + anima_background_tags + anima_content_core,
                sdxl_quality_parts,
                sdxl_trigger_clean + sdxl_artist_parts + sdxl_background_tags + sdxl_content_core,
                insert_rules or [],
            )
        )
        if applied_insert_rules > 0:
            print(
                f"[WORD_RULE] 조립 전 삽입 규칙 적용: "
                f"bot={bot_name}, {applied_insert_rules}개 규칙"
            )

        # Prepare a complete whole-image prompt before any later mask skip.
        # Normalize only generated scene counts. Selected presets and LoRA
        # triggers are user inputs and must never be rewritten here.
        if whole_count_tags and len(person_types) == len(detected_chars):
            removed_counts = []
            for parts in (anima_content_core, sdxl_content_core):
                for index, value in enumerate(parts):
                    cleaned_segments = []
                    for segment in value.split("|"):
                        kept_tags = []
                        for tag in self._split_top_level_tags(segment):
                            tag_core = self._top_level_tag_core(tag)
                            if count_tag_pattern.fullmatch(tag_core) or tag_core in person_totals:
                                removed_counts.append(tag)
                            else:
                                kept_tags.append(tag)
                        cleaned_segments.append(", ".join(kept_tags))
                    parts[index] = " | ".join(cleaned_segments)
                parts[:] = [part for part in parts if part.strip()]
            anima_content_core.insert(0, ", ".join(whole_count_tags))
            sdxl_content_core.insert(0, ", ".join(whole_count_tags))
            print(f"[ILLUST_COUNT] 전체용 인원수 조립: characters={detected_chars!r}, "
                  f"counts={whole_count_tags!r}, replaced={removed_counts!r}")

        anima_content_core[:0] = [t.strip() for t in anima_background_tags if t.strip()]
        sdxl_content_core[:0] = [t.strip() for t in sdxl_background_tags if t.strip()]

        # ANIMA_CONTENT: 트리거 + 아티스트 + setup + char + supplement
        anima_content_parts = anima_trigger_clean + anima_artist_parts + anima_content_core

        # ANIMA_ALL: 트리거 → 아티스트 → 품질 → 콘텐츠
        anima_all_parts = (
            anima_trigger_clean
            + anima_artist_parts
            + anima_quality_parts
            + anima_content_core
        )

        # SDXL: 트리거 → 아티스트 → 품질 → 콘텐츠
        sdxl_parts = sdxl_trigger_clean + sdxl_artist_parts + sdxl_quality_parts + sdxl_content_core

        # ─── 긍정 프롬프트 조합 ───
        # Keep every existing section boundary intact for regex-based workflows.
        positive = "[ANIMA_QUALITY]\n" + ", ".join(anima_quality_parts)
        # ANIMA_ARTIST: 아티스트 프리셋 태그만 별도 블럭으로 출력
        positive += "\n[ANIMA_ARTIST]\n" + ", ".join(anima_artist_parts)
        positive += "\n[ANIMA_CONTENT]\n" + ", ".join(anima_content_parts)
        positive += "\n[ANIMA_ALL]\n" + ", ".join(anima_all_parts)
        positive += "\n[SDXL_QUALITY]\n" + ", ".join(sdxl_quality_parts)
        positive += "\n[SDXL_ARTIST]\n" + ", ".join(sdxl_artist_parts)
        positive += "\n[SDXL]"
        positive += "\n" + ", ".join(sdxl_parts)

        # ─── 메타데이터 섹션 ───
        # CHAR_LIST
        positive += f"\n[CHAR_LIST]"
        positive += "\n" + ",".join(detected_chars)

        # CACHE_PATH
        cache_data = self.build_cache_path(
            registered_detected_chars,
            bot_name,
            characters,
        )
        positive += "\n[CACHE_PATH]"
        positive += "\n" + json.dumps(cache_data, ensure_ascii=False)

        # FACE_ID
        face_id_activate = settings.get("face_id_activate", False)
        face_id_str = settings.get("face_id_str", 0.55)
        positive += f"\n[FACE_ID_ACTIVATE]"
        positive += f"\n{'true' if face_id_activate else 'false'}"
        positive += f"\n[FACE_ID_STR]"
        positive += f"\n{face_id_str}"

        face_id_data = self.build_face_id_dir(
            registered_detected_chars,
            bot_name,
            settings,
            characters,
        )
        from illustration_reference_assets import AGGREGATED_REFERENCE_REFS
        reference_by_name = {
            str(region.get("name") or "").strip().casefold(): region["ref"]
            for region in (reference_regions or [])
            if isinstance(region, dict) and region.get("ref") in AGGREGATED_REFERENCE_REFS
        }
        for entry in face_id_data["list"]:
            ref = reference_by_name.get(entry["CHAR"].casefold())
            if ref:
                entry["ref"] = ref
        positive += "\n[FACE_ID_DIR]"
        positive += "\n" + json.dumps(face_id_data, ensure_ascii=False)

        face_crop_top = settings.get("face_crop_top", 1.0)
        face_crop_bottom = settings.get("face_crop_bottom", 1.0)
        positive += f"\n[FACE_CROP_TOP]"
        positive += f"\n{face_crop_top}"
        positive += f"\n[FACE_CROP_BOTTOM]"
        positive += f"\n{face_crop_bottom}"

        # LORA
        has_lora = len(anima_loras) > 0 or len(sdxl_loras) > 0
        positive += f"\n[LORA_ACTIVATE]"
        positive += f"\n{'true' if has_lora else 'false'}"

        all_loras = anima_loras + sdxl_loras
        lora_data = {"list": all_loras}
        positive += "\n[LORA_DATA]"
        positive += "\n" + json.dumps(lora_data, ensure_ascii=False)

        # FACE LORA
        has_face_lora = len(all_face_loras) > 0
        positive += f"\n[FACE_LORA_ACTIVATE]"
        positive += f"\n{'true' if has_face_lora else 'false'}"

        face_lora_data = {"list": all_face_loras}
        positive += "\n[FACE_LORA_DATA]"
        positive += "\n" + json.dumps(face_lora_data, ensure_ascii=False)

        # STYLE LORA (그림체) — 모델 프리셋의 공통 LoRA만 생성 JSON 병합 단계에서
        # 적용한다. 카메라 LoRA 병합 등 후속 단계가 이 제어 블록을 읽으므로 빈 목록으로
        # 유지한다.
        positive += "\n[STYLE_LORA_ACTIVATE]"
        positive += "\nfalse"
        positive += "\n[STYLE_LORA_DATA]"
        positive += "\n" + json.dumps({"list": []}, ensure_ascii=False)

        # CHAR FACE TAG INFORM
        whitelist = settings.get("positive_whitelist", [])
        blacklist = settings.get("positive_blacklist", [])
        face_tag_data = self.build_char_face_tag_inform(detected_chars, characters, char,
                                                         whitelist=whitelist, blacklist=blacklist)
        positive += "\n[CHAR_FACE_TAG_INFORM]"
        positive += "\n" + json.dumps(face_tag_data, ensure_ascii=False)

        # MULTI_CHAR: Regional Conditioning이 캐릭터별 프롬프트를 동일한 조립
        # 순서(트리거→아티스트→품질→setup→캐릭터→supplement)로 재현할 자료.
        multi_payload = {
            "enable": False,
            "char_num": len(detected_chars),
            "char_inform": [],
            "char_name_list": list(detected_chars),
            "char_trigger_list": [],
            "background_trigger_list": [],
            "background_prompt": "",
            "composition_prompt": "",
            "mask_fingerprint": "",
            "shared_tag": {"before_char": [], "after_char": []},
        }
        if isinstance(multi_char_context, dict) and multi_char_context.get("enable"):
            ordered_names = [
                str(name or "").strip()
                for name in (multi_char_context.get("char_name_list") or [])
            ]
            char_inform = [
                str(value or "").strip()
                for value in (multi_char_context.get("char_inform") or [])
            ]
            background_prompt = str(
                multi_char_context.get("background_prompt") or ""
            ).strip()
            composition_prompt = str(
                multi_char_context.get("composition_prompt") or ""
            ).strip()
            mask_fingerprint = str(
                multi_char_context.get("mask_fingerprint") or ""
            ).strip()
            if (
                len(ordered_names) >= 1
                and ordered_names == list(detected_chars)
                and len(char_inform) == len(ordered_names)
            ):
                # Shared text reaches every region. It must never carry the
                # whole-image count, including archived LLM count mistakes.
                shared_prompts = [background_prompt, composition_prompt]
                for index, value in enumerate(shared_prompts):
                    tags_in_part = self._split_top_level_tags(value)
                    removed = [tag for tag in tags_in_part
                               if count_tag_pattern.fullmatch(self._top_level_tag_core(tag))]
                    if removed:
                        shared_prompts[index] = ", ".join(tag for tag in tags_in_part if tag not in removed)
                        print(f"[ILLUST_COUNT] 영역 공통 인원수 제외: field={index}, removed={removed!r}")
                background_prompt, composition_prompt = shared_prompts
                shared_before = list(anima_artist_parts) + list(anima_quality_parts)
                # CALL2의 setup/char/supplement가 서로 섞여 있어도 마스크 LLM이
                # 의미 기준으로 분리한 배경만 setup 위치에 넣는다. 원문을 다시
                # 더하면 캐릭터 복장/자세가 전역으로 새므로 사용하지 않는다.
                background_prompt = ", ".join([*anima_background_tags, background_prompt])
                shared_before.append(background_prompt)
                shared_after = []
                char_trigger_list = [
                    list(dict.fromkeys(
                        str(trigger).strip()
                        for trigger in (
                            anima_triggers_by_char.get(name, [])
                            + anima_shared_triggers
                        )
                        if str(trigger).strip()
                        and not count_tag_pattern.fullmatch(self._top_level_tag_core(trigger))
                    ))
                    for name in ordered_names
                ]
                render_char_inform = [
                    self.remove_active_trigger_tags(
                        info,
                        char_trigger_list[index],
                        context=f"MULTI_CHAR[{name}]",
                    ).strip()
                    for index, (name, info) in enumerate(zip(ordered_names, char_inform))
                ]
                for index, name in enumerate(ordered_names):
                    if name in person_types:
                        local_tags = [tag for tag in self._split_top_level_tags(render_char_inform[index])
                                      if not count_tag_pattern.fullmatch(self._top_level_tag_core(tag))
                                      and self._top_level_tag_core(tag) not in {"girl", "boy", "other"}]
                        render_char_inform[index] = ", ".join(
                            self.deduplicate_tag_list([f"1{person_types[name]}", *local_tags])
                        )
                    else:
                        render_char_inform[index] = self.deduplicate_tag_string(
                            render_char_inform[index]
                        )
                print(f"[ILLUST_COUNT] 영역용 인원수 조립: "
                      f"counts={[(name, person_types.get(name)) for name in ordered_names]!r}")
                if any(not info for info in render_char_inform):
                    print(
                        f"[MULTI_CHAR:PROMPT] 트리거 중복 제거 후 캐릭터 태그가 비었습니다: "
                        f"names={ordered_names}, char_inform={char_inform}, "
                        f"triggers={char_trigger_list}"
                    )
                    import illustration_flow
                    illustration_flow.llm_metadata(validation_warnings=[{
                        "stage": "MASK", "reason": "일부 캐릭터 태그가 비어 있음; 제공된 공통 프롬프트로 진행",
                        "input": multi_char_context}])
                multi_payload = {
                    "enable": True,
                    "char_num": len(ordered_names),
                    "char_inform": render_char_inform,
                    "char_name_list": ordered_names,
                    "char_trigger_list": char_trigger_list,
                    "background_trigger_list": list(anima_shared_triggers),
                    "background_prompt": background_prompt,
                    "composition_prompt": composition_prompt,
                    "mask_fingerprint": mask_fingerprint,
                    "mask_render_version": int(
                        multi_char_context.get("mask_render_version")
                        or (multi_char_context.get("layout") or {}).get("mask_render_version") or 1
                    ),
                    **({"panels": multi_char_context.get("panels") or multi_char_context["layout"]["panels"]}
                       if multi_char_context.get("panels") or (multi_char_context.get("layout") or {}).get("panels") else {}),
                    "shared_tag": {
                        "before_char": shared_before,
                        "after_char": shared_after,
                    },
                }
            else:
                print(
                    f"[MULTI_CHAR:PROMPT] 컨텍스트 불일치로 비활성화: "
                    f"detected={detected_chars}, ordered={ordered_names}, "
                    f"char_inform={len(char_inform)}, "
                    f"background_len={len(background_prompt)}, "
                    f"composition_len={len(composition_prompt)}, "
                    f"mask_fingerprint={bool(mask_fingerprint)}"
                )
        positive += "\n[MULTI_CHAR]"
        positive += "\n" + json.dumps(multi_payload, ensure_ascii=False)
        positive += "\n[SNAPREF]\n" + json.dumps(build_snapref_payload(settings), ensure_ascii=False)

        # HRF
        hrf_activate = settings.get("hrf_activate", False)
        hrf_size = settings.get("hrf_size", 1.5)
        hrf_restore_size = settings.get("hrf_restore_size", False)
        anima_hrf_activate = settings.get("anima_hrf_activate", False)
        moss_hrf_activate = settings.get("moss_hrf_activate", False)
        positive += f"\n[HRF_ACTIVATE]"
        positive += f"\n{'true' if hrf_activate else 'false'}"
        positive += f"\n[ANIMA_HRF_ACTIVATE]"
        positive += f"\n{'true' if anima_hrf_activate else 'false'}"
        positive += f"\n[MOSS_HRF_ACTIVATE]"
        positive += f"\n{'true' if moss_hrf_activate else 'false'}"
        positive += f"\n[HRF_SIZE]"
        positive += f"\n{hrf_size}"
        positive += f"\n[HRF_RESTORE_SIZE]"
        positive += f"\n{'true' if hrf_restore_size else 'false'}"

        # IMG size
        img_w = settings.get("img_w", 756)
        img_h = settings.get("img_h", 756)
        positive += f"\n[IMG_W]"
        positive += f"\n{img_w}"
        positive += f"\n[IMG_H]"
        positive += f"\n{img_h}"

        # Detailers (ANIMA)
        anima_fd_activate = settings.get("anima_fd_activate", False)
        anima_hd_activate = settings.get("anima_hd_activate", False)
        anima_ed_activate = settings.get("anima_ed_activate", False)
        positive += f"\n[ANIMA_FD_ACTIVATE]"
        positive += f"\n{'true' if anima_fd_activate else 'false'}"
        positive += f"\n[ANIMA_HD_ACTIVATE]"
        positive += f"\n{'true' if anima_hd_activate else 'false'}"
        positive += f"\n[ANIMA_ED_ACTIVATE]"
        positive += f"\n{'true' if anima_ed_activate else 'false'}"

        # Detailers (SDXL)
        fd_activate = settings.get("fd_activate", False)
        hd_activate = settings.get("hd_activate", False)
        ed_activate = settings.get("ed_activate", False)
        positive += f"\n[FD_ACTIVATE]"
        positive += f"\n{'true' if fd_activate else 'false'}"
        positive += f"\n[HD_ACTIVATE]"
        positive += f"\n{'true' if hd_activate else 'false'}"
        positive += f"\n[ED_ACTIVATE]"
        positive += f"\n{'true' if ed_activate else 'false'}"

        # Seed
        seed = settings.get("seed", -1)
        if seed == -1:
            import random
            seed = random.randint(0, 2**32 - 1)
        positive += f"\n[SEED]"
        positive += f"\n{seed}"

        positive += "\n[END]"

        return positive

    @staticmethod
    def build_negative_prompt(tags: dict, settings: dict = None,
                              detected_chars: list = None, bot: dict = None) -> str:
        """최종 부정 프롬프트 빌드.

        ANIMA/SDXL의 이미지 부정 프리셋만 조립한다.
        카드의 character_negative는 DETAIL의 묘사 제외 조건이며 여기에 추가하지 않는다.
        detected_chars와 bot 인자는 기존 호출부 호환을 위해 유지한다.
        """
        if settings is None:
            settings = {}
        # ANIMA 부정: ANIMA 부정 프리셋
        anima_neg_preset_name = settings.get("anima_negative_preset", "")
        anima_n_tags = resolve_preset_tags(tags, "negative_presets", anima_neg_preset_name)

        # SDXL 부정: SDXL 부정 프리셋
        sdxl_neg_preset_name = settings.get("sdxl_negative_preset", "")
        sdxl_n_tags = resolve_preset_tags(tags, "negative_presets", sdxl_neg_preset_name)

        negative = ", ".join(anima_n_tags)
        negative += "\n[SDXL]"
        negative += "\n" + ", ".join(sdxl_n_tags)

        return negative

    @staticmethod
    def build_cache_path(
        detected_chars: list,
        bot_name: str,
        characters: list[dict] | None = None,
    ) -> dict:
        """감지된 캐릭터의 캐시 경로 JSON 빌드.

        soya_bot/{bot_name}/{char_name}/cache.pt 형식
        """
        items = []
        for char_name in detected_chars:
            char_data = next((
                character for character in (characters or [])
                if str(character.get("name") or "") == str(char_name)
            ), {})
            if (char_data.get("_npc_pending")
                    or char_data.get("npc_face_source") == "representative_mask_tracking"):
                continue
            profile_id = str(char_data.get("_visual_profile_id") or "").strip()
            use_profile_embedding = bool(
                char_data.get("_use_profile_embedding")
                and profile_id
            )
            if use_profile_embedding:
                emb_path = (
                    f"soya_bot/{bot_name}/{char_name}/"
                    f"_visual_profiles/{profile_id}/cache.pt"
                )
            else:
                emb_path = f"soya_bot/{bot_name}/{char_name}/cache.pt"
            items.append({
                "emb_path": emb_path,
                "CHAR": char_name
            })
        return {"list": items}

    @staticmethod
    def _match_tag_pattern(tag: str, patterns: list) -> bool:
        """태그가 패턴 리스트 중 하나와 매칭되는지 확인.

        와일드카드 지원: '* expressions' (접미사), 'expressions *' (접두사), 정확매칭.
        """
        if not patterns or not tag:
            return False
        t = tag.strip().lower()
        for pattern in patterns:
            if not isinstance(pattern, str):
                continue
            p = pattern.strip().lower()
            if p.startswith("* "):
                if t.endswith(p[2:]):
                    return True
            elif p.endswith(" *"):
                if t.startswith(p[:-2]):
                    return True
            else:
                if t == p:
                    return True
        return False

    @staticmethod
    def build_char_face_tag_inform(detected_chars: list, characters: list,
                                    char_section: str = "",
                                    whitelist: list = None,
                                    blacklist: list = None) -> dict:
        """감지된 캐릭터의 얼굴/눈 태그 JSON 빌드 + CHAR 섹션에서 캐릭터별 POSITIVE 추출.

        CHAR 섹션은 | 로 구분되며, 각 세그먼트에 캐릭터 이름이 포함되어 있어
        어느 캐릭터의 프롬프트인지 식별할 수 있다.
        POSITIVE 추출 시 화이트리스트/블랙리스트 필터링을 적용한다.
        """
        if whitelist is None:
            whitelist = []
        if blacklist is None:
            blacklist = []

        # CHAR 섹션을 | 로 분리하여 캐릭터 이름으로 매핑
        char_positive_map: dict[str, str] = {}
        if char_section:
            segments = [s.strip() for s in char_section.split("|")]
            for segment in segments:
                if not segment:
                    continue
                for char_name in detected_chars:
                    if char_name.lower() in segment.lower():
                        if char_name not in char_positive_map:
                            # 캐릭터 매핑은 원문(세그먼트 전체) 보존
                            char_positive_map[char_name] = segment
                        break

        items = []
        for char_name in detected_chars:
            char_data = next((c for c in characters if c["name"] == char_name), None)
            if not char_data:
                items.append({
                    "FACE_TAGS": "",
                    "EYE_TAGS": "",
                    "POSITIVE": "",
                    "TRIGGER_ANIMA": "",
                    "TRIGGER_SDXL": "",
                    "CHAR": char_name
                })
                continue
            raw_face_tags = char_data.get("face_tags", "")
            raw_eye_tags = char_data.get("eye_tags", "")
            gender_tag = str(char_data.get("gender_tag", "") or "").strip()

            # Face Detailer concatenates FACE_TAGS + EYE_TAGS + POSITIVE.
            # Deduplicate overlapping tags between gender/face/eye first so the
            # same eye or gender tag is never emitted twice while Eye Detailer
            # keeps every EYE_TAGS entry.
            deduped_face_eye = IllustPromptBuilder.deduplicate_character_profile_fields(
                gender_tag=gender_tag,
                face_tags=raw_face_tags,
                eye_tags=raw_eye_tags,
            )
            eye_tags = str(deduped_face_eye["eye_tags"] or "")
            face_body = str(deduped_face_eye["face_tags"] or "")
            if gender_tag:
                face_tags = f"{gender_tag}, {face_body}" if face_body else gender_tag
            else:
                face_tags = face_body

            # 트리거 워드 수집 (face_loras에서 BASE별)
            anima_triggers = []
            sdxl_triggers = []
            for lora in char_data.get("face_loras", []):
                trigger = lora.get("trigger", char_name)
                base = lora.get("BASE", "anima")
                if base == "anima" and trigger not in anima_triggers:
                    anima_triggers.append(trigger)
                elif base == "sdxl" and trigger not in sdxl_triggers:
                    sdxl_triggers.append(trigger)

            # POSITIVE: 화이트리스트/블랙리스트 필터링 적용
            raw_segment = char_positive_map.get(char_name, "")
            filtered_positive = ""
            if raw_segment:
                # 세그먼트를 개별 태그로 분리
                raw_tags = IllustPromptBuilder.deduplicate_tag_list(
                    IllustPromptBuilder._split_top_level_tags(raw_segment)
                )
                # 화이트리스트가 비어있으면 전체 태그 사용, 있으면 매칭된 태그만 사용
                if whitelist:
                    whitelisted = [t for t in raw_tags
                                   if IllustPromptBuilder._match_tag_pattern(t, whitelist)]
                else:
                    whitelisted = raw_tags

                # 블랙리스트: 사용자 설정 + FACE_TAGS(gender 포함) + EYE_TAGS
                face_tag_list = IllustPromptBuilder._split_top_level_tags(face_tags)
                eye_tag_list = IllustPromptBuilder._split_top_level_tags(eye_tags)
                auto_blacklist = blacklist + face_tag_list + eye_tag_list
                covered_keys = {
                    IllustPromptBuilder._tag_identity_key(t)
                    for t in (*face_tag_list, *eye_tag_list)
                    if IllustPromptBuilder._tag_identity_key(t)
                }

                filtered_tags = [
                    t for t in whitelisted
                    if not IllustPromptBuilder._match_tag_pattern(t, auto_blacklist)
                    and IllustPromptBuilder._tag_identity_key(t) not in covered_keys
                ]
                filtered_positive = IllustPromptBuilder.deduplicate_tag_string(
                    IllustPromptBuilder.remove_active_trigger_tags(
                        ", ".join(filtered_tags),
                        anima_triggers + sdxl_triggers,
                        context=f"CHAR_FACE_TAG_INFORM[{char_name}]",
                    )
                )

            items.append({
                "FACE_TAGS": face_tags,
                "EYE_TAGS": eye_tags,
                "POSITIVE": filtered_positive,
                "TRIGGER_ANIMA": ", ".join(anima_triggers),
                "TRIGGER_SDXL": ", ".join(sdxl_triggers),
                "CHAR": char_name
            })
        return {"list": items}

    @staticmethod
    def build_face_id_dir(
        detected_chars: list,
        bot_name: str,
        settings: dict,
        characters: list[dict] | None = None,
    ) -> dict:
        """감지된 캐릭터의 Face ID 디렉토리 JSON 빌드.

        soya_bot/{bot_name}/{char_name}/cache.ipadpt 형식
        """
        face_id_str = settings.get("face_id_str", 0.55)
        items = []
        for char_name in detected_chars:
            char_data = next((
                character for character in (characters or [])
                if str(character.get("name") or "") == str(char_name)
            ), {})
            if char_data.get("_npc_pending"):
                continue
            profile_id = str(char_data.get("_visual_profile_id") or "").strip()
            use_profile_embedding = bool(
                char_data.get("_use_profile_embedding")
                and profile_id
            )
            if use_profile_embedding:
                ipa_path = (
                    f"soya_bot/{bot_name}/{char_name}/"
                    f"_visual_profiles/{profile_id}/cache.ipadpt"
                )
            else:
                ipa_path = f"soya_bot/{bot_name}/{char_name}/cache.ipadpt"
            items.append({
                "ipa_path": ipa_path,
                "snapref_path": (f"soya_bot/{bot_name}/{char_name}/_visual_profiles/{profile_id}"
                                 if profile_id and not char_data.get("_visual_profile_is_primary", False)
                                 else f"soya_bot/{bot_name}/{char_name}"),
                # The bot project owns these files; SnapRef reads them directly and
                # never needs the data-patched input folder.
                "snapref_images": [
                    str(image).strip() for image in (char_data.get("rep_images") or [])
                    if isinstance(image, str) and image.strip()
                ],
                "str": face_id_str,
                "CHAR": char_name
            })
        return {"list": items}
