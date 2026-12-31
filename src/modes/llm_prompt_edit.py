"""삽화백업 "편하게 수정" 지원 모듈.

빌드된 긍정 프롬프트(illust_prompt_builder.build_positive_prompt 출력)에서
주제 3개 블럭(ANIMA_CONTENT/ANIMA_ALL/SDXL)의 장면(setup/char/supplement)만
LLM이 편집하고, 트리거/아티스트/품질/제어 블럭은 백엔드가 보존·재조립한다.

핵심 불변량:
- 일반 장면 편집은 제어 블럭([LORA_DATA]/[SEED]/[CACHE_PATH] 등)을 수정하지 않는다.
- 사용자가 V3 Comfy 캐릭터를 명시적으로 선택한 경우에만 CHAR_LIST/CACHE/FACE/LoRA
  제어 블럭을 활성 봇 데이터로 재구성한다. 시드·해상도·디테일러 등은 그대로 보존한다.
- 활성 [MULTI_CHAR]의 장면 조건은 마스크와 동기화한다. 마스크 편집이 명시적으로
  허용된 요청만 영역 좌표를 전달·수정하며, 지문은 최종 이름과 좌표로 계산한다.
- 트리거/아티스트/품질 토큰은 LLM에 전달하지 않고 백엔드에서 접두부로 보존한다.
- 3개 주제 블럭은 동일 장면을 공유(supplement는 SDXL 제외) — LLM이 한 번 서술한
  scene_setup/char/supplement 를 백엔드가 3블럭에 일관 주입한다.
"""

from app_paths import data_root

import json
import os
import re
import shutil
import traceback
import datetime
from copy import deepcopy

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET_DATA_DIR = os.path.join(data_root(BASE_DIR), "asset_data")
BOT_JSON_PATH = os.path.join(ASSET_DATA_DIR, "bot.json")

# ─── LLM 보조(시스템) 프롬프트 — 배포용 builtin + 사용자 custom ───
# lb_extra_refine 패턴과 동일: builtin(배포용·읽기전용) / custom(이PC 전용·편집가능) /
# meta(use_custom 토글). effective = (use_custom && custom) ? custom : builtin.
LLM_EDIT_PROMPT_DIR = os.path.join(BASE_DIR, "prompts", "llm_prompt_edit")

# builtin(배포용·읽기전용) 템플릿 — system 역할 / user 지시 V3 / V1 / 챈섭 / MOSS
LLM_EDIT_BUILTIN_FILE = os.path.join(LLM_EDIT_PROMPT_DIR, "system.txt")
LLM_EDIT_BUILTIN_SYSTEM_CHANSUB_FILE = os.path.join(LLM_EDIT_PROMPT_DIR, "system_chansub.txt")
LLM_EDIT_BUILTIN_SYSTEM_MOSS_FILE = os.path.join(LLM_EDIT_PROMPT_DIR, "system_moss.txt")
LLM_EDIT_BUILTIN_USER_V3_FILE = os.path.join(LLM_EDIT_PROMPT_DIR, "user_template.txt")
LLM_EDIT_BUILTIN_USER_V1_FILE = os.path.join(LLM_EDIT_PROMPT_DIR, "user_template_v1.txt")
LLM_EDIT_BUILTIN_USER_CHANSUB_FILE = os.path.join(LLM_EDIT_PROMPT_DIR, "user_template_chansub.txt")
LLM_EDIT_BUILTIN_USER_MOSS_FILE = os.path.join(LLM_EDIT_PROMPT_DIR, "user_template_moss.txt")

# custom(이 PC 전용·편집가능) 템플릿 — 슬롯별 파일. 빈 칸이면 해당 슬롯은 builtin 폴백.
LLM_EDIT_CUSTOM_FILE = os.path.join(ASSET_DATA_DIR, "llm_prompt_edit_custom.txt")  # system
LLM_EDIT_CUSTOM_SYSTEM_CHANSUB_FILE = os.path.join(ASSET_DATA_DIR, "llm_prompt_edit_custom_system_chansub.txt")
LLM_EDIT_CUSTOM_SYSTEM_MOSS_FILE = os.path.join(ASSET_DATA_DIR, "llm_prompt_edit_custom_system_moss.txt")
LLM_EDIT_CUSTOM_USER_V3_FILE = os.path.join(ASSET_DATA_DIR, "llm_prompt_edit_custom_user_v3.txt")
LLM_EDIT_CUSTOM_USER_V1_FILE = os.path.join(ASSET_DATA_DIR, "llm_prompt_edit_custom_user_v1.txt")
LLM_EDIT_CUSTOM_USER_CHANSUB_FILE = os.path.join(ASSET_DATA_DIR, "llm_prompt_edit_custom_user_chansub.txt")
LLM_EDIT_CUSTOM_USER_MOSS_FILE = os.path.join(ASSET_DATA_DIR, "llm_prompt_edit_custom_user_moss.txt")

LLM_EDIT_META_FILE = os.path.join(ASSET_DATA_DIR, "llm_prompt_edit_meta.json")

# builtin 파일이 없을 때의 폴백 기본값(배포 전/파일 누락 대비). builtin 파일이 항상 존재하므로
# 정상 동작에서는 거의 쓰이지 않는다.
DEFAULT_SYSTEM_PROMPT = (
    "You are an expert causal prompt debugger and editor for the positive prompt of a Stable "
    "Diffusion Illust workflow. Treat the user's edit direction as the desired visual outcome, "
    "not as a request to append its most obvious tag. Analyze the generated image (if provided) "
    "and all current scene tags together as one constraint set. Before editing, identify the most "
    "likely root cause of the unwanted result, including mutually incompatible poses, actions or "
    "held objects; conflicting subject-count or composition cues; duplicated subject descriptions; "
    "and stale details. Remove, rewrite, or merge the causal conflicts into one physically coherent "
    "scene. Do not merely stack stronger symptom-countering tags while preserving the conflict. "
    "Edit the scene description (setup/char/supplement). Revise regional mask coordinates "
    "only when regional layout editing is explicitly enabled in this request. "
    "Return ONLY a valid JSON object - no other text, no markdown code fences, no explanations."
)

DEFAULT_SYSTEM_CHANSUB_PROMPT = (
    "You are an expert causal prompt debugger and editor for ComfyUI image prompts sent through "
    "an NAI-shaped HTTP API. Treat the user's direction as the desired visual outcome, not as a "
    "request to append its most obvious tag. Analyze the image and complete POSITIVE/NEGATIVE "
    "prompts together as one constraint set. Identify and remove, rewrite, or merge the root "
    "conflicts that plausibly caused the unwanted result, including incompatible poses, actions, "
    "held objects, subject-count cues, composition cues, duplicated subject descriptions, and "
    "stale details. Produce one physically coherent prompt instead of stacking stronger "
    "symptom-countering tags on top of the conflict. Preserve ComfyUI parenthesized weight syntax. "
    "Return only valid JSON with plan, positive, and negative fields. Never add LoRA syntax or "
    "workflow control blocks."
)

DEFAULT_SYSTEM_MOSS_PROMPT = (
    "You are an expert causal prompt debugger and editor for a MOSS-Image layout prompt. "
    "Treat the user's edit direction as the desired visual outcome, not as a request to append one "
    "obvious phrase. Analyze the generated image (if provided) together with the MOSS summary "
    "caption and every layout item as one unified constraint set. Before editing, identify the "
    "most likely root cause of the unwanted result, including mutually incompatible poses, actions, "
    "or held objects; contradictions between the summary caption and item captions; duplicated or "
    "stale descriptions; framing or crop mismatches; and occlusion conflicts. Remove, rewrite, or "
    "merge the causal conflicts into one physically coherent MOSS scene. Preserve the existing "
    "caption writing style (fluent natural-language English sentences if the current captions are "
    "natural prose, or compact English tags with concise prose if the current captions use tags). "
    "Preserve character identity traits, keep character LoRA triggers out of your output (the "
    "application injects them automatically), and never add negative prompts or negated "
    "instructions into positive captions. Revise bounding-box coordinates or add new object items "
    "only when layout editing is explicitly enabled in this request. Return ONLY a valid JSON "
    "object - no other text, no markdown code fences, no explanations."
)

DEFAULT_USER_V3_TEMPLATE = (
    "## User edit direction\n{direction}\n\n"
    "## Current scene tags (ANIMA, includes supplement)\n{scene_current}\n\n"
    "## Current scene tags (SDXL, no supplement)\n{scene_sdxl}\n\n"
    "## Instructions\n"
    "1. Look at the provided image (if any) and the tags above to understand the current scene.\n"
    "2. Treat the user's direction as the desired visual outcome, not as a literal instruction to "
    "append or strengthen the most obvious matching tag.\n"
    "3. Before rewriting, causally audit the direction, visible result, ANIMA tags, SDXL tags, and "
    "supplement together. In plan, make a concrete root-cause diagnosis and binding edit decisions: "
    "name the exact current details you will remove or rewrite, state any exact additions, and describe "
    "the coherent replacement scene. Do not claim that descriptions are duplicated, ambiguous, "
    "unnecessary, removed, or rewritten without identifying what they are and carrying out that "
    "operation. The plan is work that the returned scene_* fields must execute, not commentary about "
    "a hoped-for result.\n"
    "4. Fix the cause before treating the symptom. If pose, action, held-object, interaction, "
    "subject-count, or composition requirements cannot all be true in one image, replace them with "
    "one unambiguous and physically feasible description. When one subject is requested, make every "
    "remaining pose, limb use, held object, and interaction compatible with that same single subject, "
    "and remove leftover multi-subject or multi-shot cues that contradict the requested outcome.\n"
    "5. Do not solve a failure merely by repeating, weighting, or synonym-stacking count/focus tags "
    "or by adding negative tags while retaining the causal conflict. Count/focus tags may be kept "
    "once when useful, but causal cleanup is primary.\n"
    "6. Preserve the character's core identity (key appearance traits); focus changes on scene/mood/pose/outfit.\n"
    "7. Keep original tags for any part that does not need changing (avoid unnecessary edits), but "
    "treat every detail that your causal audit identifies as contributing to the unwanted result "
    "as affected, even when the user's wording does not name that detail directly.\n"
    "8. Return a complete edited scene whose setup, character details, supplement, subject count, "
    "pose, objects, and composition agree with one another. If the same affected action, pose, "
    "object, subject, or composition is described in more than one field, update every affected "
    "occurrence instead of leaving a stale copy.\n"
    "9. scene_supplement is applied only to the ANIMA blocks and is NOT applied to the SDXL block. "
    "Use it only for visual details that tags cannot express well, such as detailed composition, "
    "framing, character actions or interactions, atmosphere, and lighting.\n"
    "10. Write scene_setup and scene_char as English Danbooru-style tags separated by comma+space "
    "(\", \").\n"
    "11. Write scene_supplement in concise, minimal English natural language. Use objective, "
    "telegraphic visual description, preferably one short sentence. Do NOT write it as a "
    "comma-separated tag list. Return an empty string when tags already express the scene "
    "sufficiently.\n"
    "12. Do not include character names in scene_supplement. Refer to people by gender, visible "
    "appearance, or relative position (for example, \"the girl with blue hair\" or \"the girl on "
    "the left\"). Unusual framing and vantage points may be described directly, such as being "
    "viewed through, reflected in, or framed behind something.\n"
    "13. Write the \"plan\" field first in {response_language}, then write all scene_* fields in English by "
    "executing every edit decision in that plan. Before returning, compare the completed scene_* "
    "fields with the plan: every claimed removal, rewrite, merge, or addition must be visibly carried "
    "out, and no affected stale description may remain. If a current detail remains in the final scene, "
    "do not claim that you removed or replaced it; describe only the operations actually performed.\n\n"
    "## Output (JSON schema - return ONLY a JSON object in this form)\n"
    "{\n"
    '  "plan": "concrete root-cause diagnosis and binding edit plan that the following scene_* '
    'fields execute (write in {response_language})",\n'
    '  "scene_setup": "background/location/lighting/weather/mood tags, comma+space separated",\n'
    '  "scene_char": "character appearance/pose/expression/outfit tags, comma+space separated",\n'
    '  "scene_supplement": "concise objective natural-language visual description for ANIMA-only '
    'details, preferably one short sentence, or empty string \\"\\""\n'
    "}"
)

DEFAULT_USER_V1_TEMPLATE = (
    "## User edit direction\n{direction}\n\n"
    "## Current scene tags (setup / background)\n{setup}\n\n"
    "## Current scene tags (char / character + pose + scene)\n{char}\n\n"
    "## Current scene tags (supplement / extra)\n{supplement}\n\n"
    "## Instructions\n"
    "1. Look at the provided image (if any) and the tags above to understand the current scene.\n"
    "2. Treat the user's direction as the desired visual outcome, not as a literal instruction to "
    "append or strengthen the most obvious matching tag.\n"
    "3. Before rewriting, causally audit the direction, visible result, and whole current scene. In "
    "plan, name the prompt constraints most likely responsible for the unwanted result and state "
    "which of them you will remove, rewrite, or merge.\n"
    "4. Fix the cause before treating the symptom. Merge incompatible pose, action, held-object, "
    "interaction, subject-count, or composition demands into one unambiguous and physically feasible "
    "scene. When one subject is requested, ensure every remaining pose, limb use, held object, and "
    "interaction can belong to that same subject, removing contradictory multi-subject cues. Do not "
    "merely stack repeated/weighted count tags or negatives on top of the conflict.\n"
    "5. This is a V1 prompt where `char` is the WHOLE scene (background + character + pose + "
    "expression + outfit + auxiliary tags combined). Put the ENTIRE edited scene into "
    "`scene_char`. Leave `scene_setup` and `scene_supplement` as empty strings (\"\"). "
    "Do NOT move tags between fields.\n"
    "6. Preserve the character's core identity (the character/series name tag at the start of "
    "scene_char, e.g. \"shifty \\(nikke\\)\"); focus changes on scene/mood/pose/outfit.\n"
    "7. Keep original tags for any part that does not need changing, but remove or rewrite every "
    "tag that conflicts with the desired result. Return one complete, internally consistent scene.\n"
    "8. Keep using English danbooru-style tags separated by comma+space (\", \").\n"
    "9. Write the \"plan\" field in {response_language}; write scene_* tags in English.\n\n"
    "## Output (JSON schema - return ONLY a JSON object in this form)\n"
    "{\n"
    '  "plan": "root-cause diagnosis and the tags/details to remove, rewrite, merge, or add (write in {response_language})",\n'
    '  "scene_setup": "background/location/lighting/weather/mood tags, comma+space separated",\n'
    '  "scene_char": "character appearance/pose/expression/outfit tags, comma+space separated",\n'
    '  "scene_supplement": "extra auxiliary tags, or empty string \\"\\"\n"'
    "}"
)

DEFAULT_USER_CHANSUB_TEMPLATE = (
    "## User edit direction\n{direction}\n\n"
    "## Current ComfyUI POSITIVE\n{positive}\n\n"
    "## Current ComfyUI NEGATIVE\n{negative}\n\n"
    "## Instructions\n"
    "1. Look at the provided image (if any) and the complete current prompts to understand the scene.\n"
    "2. Treat the user's direction as the desired visual outcome, not as a literal instruction to "
    "append or strengthen the most obvious matching tag.\n"
    "3. Causally audit the direction, visible result, POSITIVE, and NEGATIVE together. In plan, give "
    "a root-cause diagnosis: name the constraints most likely responsible for the failure and state "
    "what you will remove, rewrite, or merge.\n"
    "4. Fix the cause before the symptom. Merge incompatible pose, action, held-object, interaction, "
    "subject-count, or composition demands into one physically feasible scene. When one subject is "
    "requested, make all remaining body actions and objects compatible with that same subject and "
    "remove contradictory multi-subject cues. Do not merely stack repeated/weighted count tags or "
    "negative tags on top of the causal conflict.\n"
    "5. Preserve unaffected character identity, artist/style, and quality tags, but remove or rewrite "
    "details that conflict with the desired result. Return complete, internally consistent prompts.\n"
    "6. Preserve ComfyUI prompt syntax and never add LoRA syntax or workflow control blocks.\n"
    "7. Return only JSON with plan in {response_language} and English positive/negative fields."
)

DEFAULT_USER_MOSS_TEMPLATE = (
    "## User edit direction\n{direction}\n\n"
    "## Current MOSS layout (JSON)\n{moss_scene}\n\n"
    "## Instructions\n"
    "1. Look at the provided image (if any) and the current MOSS layout above (`summary.caption` "
    "and every entry in `items`, if present) to understand the scene.\n"
    "2. Treat the user's direction as the desired visual outcome, not as a literal request to "
    "append or emphasize a single matching word.\n"
    "3. Before rewriting, causally audit the direction, the visible image, `summary.caption`, and "
    "every item together. In `plan`, write a concrete root-cause diagnosis and binding edit "
    "decisions: name the exact current details you will remove, rewrite, merge, or add, and "
    "describe the coherent replacement scene. The `plan` is binding work that the returned "
    "`summary` and `items` must carry out, not commentary about a hoped-for result.\n"
    "4. Fix the cause before treating the symptom. If pose, action, held-object, interaction, "
    "subject-count, framing, or occlusion details conflict across `summary.caption` and `items`, "
    "replace them with one unambiguous and physically feasible description. Update every affected "
    "location so no stale copy remains in `summary.caption` or any item.\n"
    "5. Respect MOSS field ownership:\n"
    "   - `summary.caption` owns the shared setting, background, environment, lighting, weather, "
    "camera framing/angle, overall composition, and spatial/contact/occlusion relations between "
    "subjects and objects. Do not use character proper names in `summary.caption`; refer to people "
    "by visible placement, pose, or minimal distinguishing traits.\n"
    "   - Each `character` item owns that person's visible identity, face/eye traits, hair, "
    "outfit, expression, gaze, posture, and subject-local actions. Preserve each character's core "
    "identity traits unless the user explicitly asks to change them, and keep each character "
    "caption subject-local.\n"
    "   - Each `object` item owns a distinct positioned prop, object, or manga panel frame. If the "
    "user asks to remove an object item completely (not a manga panel frame), mark that item with "
    "`\"remove\": true` and remove stale references to it everywhere.\n"
    "   - Each `text` item owns a manga speech bubble or text box (`caption` describes the bubble "
    "appearance/placement; `text` is the exact lettering inside it). Preserve `text` verbatim "
    "unless the user asks to edit the dialogue; set `\"remove\": true` only if the user asks to "
    "remove that bubble.\n"
    "6. Match the writing style of the existing captions:\n"
    "   - If the current captions are written in fluent natural-language English sentences, keep "
    "every edited `summary.caption` and item `caption` in fluent natural-language English sentences "
    "without raw Danbooru tags, underscores, rating labels, quality tags, art-style tags, or "
    "emphasis weights, and express removed clothing positively as bare skin instead of negated "
    "garment words.\n"
    "   - If the current captions use compact English Danbooru-style tags (optionally paired with "
    "concise English prose), keep that style.\n"
    "   - On manga pages, preserve existing panel-region prefixes (such as `\"Within the "
    "upper-left framed scene, ...\"`) unless the user asks to restructure panels.\n"
    "   - Do not include character LoRA trigger tokens (the server restores them automatically).\n"
    "7. Keep unchanged parts intact and avoid unnecessary rewrites, while updating every detail "
    "that your causal audit identifies as contributing to the unwanted result.\n"
    "8. When `items` is present in the input, include every original `index` exactly once in the "
    "returned `items` array. Never remove `character` items. Return complete edited captions (not "
    "diffs or deltas).\n"
    "9. Write `plan` first in {response_language}, then write `summary.caption` and item `caption` "
    "fields in English (keep `text` items in their requested or original dialogue language). "
    "Before returning, verify that every edit claimed in `plan` is actually executed in the "
    "returned JSON.\n\n"
    "## Output (JSON schema - return ONLY a JSON object in this form)\n"
    "{\n"
    '  "plan": "concrete root-cause diagnosis and binding edit plan that the following summary and '
    'items execute (write in {response_language})",\n'
    '  "summary": {\n'
    '    "caption": "complete edited shared scene, setting, lighting, framing, composition, and '
    'spatial relations"\n'
    "  },\n"
    '  "items": [\n'
    "    {\n"
    '      "index": 0,\n'
    '      "caption": "complete edited visible description for item 0"\n'
    "    }\n"
    "  ]\n"
    "}"
)

# builtin 텍스트 로드 캐시 — 경로별 mtime 기반
_builtin_cache = {}  # path -> (mtime, text)


def _load_builtin_text(path: str, fallback: str) -> str:
    """배포용 builtin 텍스트 로드. mtime 기반 캐싱. 파일 없으면 fallback."""
    if not os.path.isfile(path):
        return fallback
    try:
        mtime = os.path.getmtime(path)
        cached = _builtin_cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        _builtin_cache[path] = (mtime, txt)
        return txt
    except Exception as e:
        print(f"[LLM_EDIT] builtin 로드 실패({path}): {e}")
        traceback.print_exc()
        return fallback


def _load_llm_edit_builtin() -> str:
    """system 역할 builtin (서버/기존 호출 호환 래퍼)."""
    return _load_builtin_text(LLM_EDIT_BUILTIN_FILE, DEFAULT_SYSTEM_PROMPT)


def _load_system_chansub_builtin() -> str:
    """챈섭 Comfy system 역할 builtin 템플릿 로드."""
    return _load_builtin_text(
        LLM_EDIT_BUILTIN_SYSTEM_CHANSUB_FILE, DEFAULT_SYSTEM_CHANSUB_PROMPT
    )


def _load_system_moss_builtin() -> str:
    """MOSS 레이아웃 편집 system 역할 builtin 템플릿 로드."""
    return _load_builtin_text(
        LLM_EDIT_BUILTIN_SYSTEM_MOSS_FILE, DEFAULT_SYSTEM_MOSS_PROMPT
    )


def _load_user_v3_builtin() -> str:
    """user 지시 V3 builtin 템플릿 로드."""
    return _load_builtin_text(LLM_EDIT_BUILTIN_USER_V3_FILE, DEFAULT_USER_V3_TEMPLATE)


def _load_user_v1_builtin() -> str:
    """user 지시 V1 builtin 템플릿 로드."""
    return _load_builtin_text(LLM_EDIT_BUILTIN_USER_V1_FILE, DEFAULT_USER_V1_TEMPLATE)


def _load_user_chansub_builtin() -> str:
    """챈섭 Comfy user 지시 builtin 템플릿 로드."""
    return _load_builtin_text(
        LLM_EDIT_BUILTIN_USER_CHANSUB_FILE, DEFAULT_USER_CHANSUB_TEMPLATE
    )


def _load_user_moss_builtin() -> str:
    """MOSS 레이아웃 편집 user 지시 builtin 템플릿 로드."""
    return _load_builtin_text(
        LLM_EDIT_BUILTIN_USER_MOSS_FILE, DEFAULT_USER_MOSS_TEMPLATE
    )


# 슬롯 정의 — builtin 로더 / custom 경로 매핑.
SLOTS = {
    "system": {"builtin": _load_llm_edit_builtin, "custom_file": LLM_EDIT_CUSTOM_FILE},
    "system_chansub": {
        "builtin": _load_system_chansub_builtin,
        "custom_file": LLM_EDIT_CUSTOM_SYSTEM_CHANSUB_FILE,
    },
    "system_moss": {
        "builtin": _load_system_moss_builtin,
        "custom_file": LLM_EDIT_CUSTOM_SYSTEM_MOSS_FILE,
    },
    "user_v3": {"builtin": _load_user_v3_builtin, "custom_file": LLM_EDIT_CUSTOM_USER_V3_FILE},
    "user_v1": {"builtin": _load_user_v1_builtin, "custom_file": LLM_EDIT_CUSTOM_USER_V1_FILE},
    "user_chansub": {
        "builtin": _load_user_chansub_builtin,
        "custom_file": LLM_EDIT_CUSTOM_USER_CHANSUB_FILE,
    },
    "user_moss": {
        "builtin": _load_user_moss_builtin,
        "custom_file": LLM_EDIT_CUSTOM_USER_MOSS_FILE,
    },
}


def _read_text_file(path: str) -> str:
    """텍스트 파일 읽기. 없거나 실패 시 ''(빈문자열). 예외 미전파."""
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"[LLM_EDIT] 텍스트 로드 실패({path}): {e}")
        traceback.print_exc()
        return ""


def _load_llm_edit_custom() -> tuple:
    """커스텀 템플릿, 사용 여부, 답변 언어를 로드한다.

    반환: (customs, use_custom, response_language)
      customs = {"system": str, "user_v3": str, ...} (파일 없으면 '')
      use_custom = bool (메타 없으면 False)
      response_language = en / ko (메타 없으면 en)
    """
    customs = {slot: _read_text_file(meta["custom_file"]) for slot, meta in SLOTS.items()}

    use_custom = False
    response_language = "en"
    if os.path.isfile(LLM_EDIT_META_FILE):
        try:
            with open(LLM_EDIT_META_FILE, "r", encoding="utf-8") as f:
                meta = json.load(f)
                use_custom = bool(meta.get("use_custom", False))
                response_language = meta.get("response_language", "en")
        except Exception as e:
            print(f"[LLM_EDIT] meta 로드 실패: {e}")
            traceback.print_exc()

    if response_language not in ("en", "ko"):
        print(f"[LLM_EDIT] 알 수 없는 답변 언어: {response_language!r}; 기본값 en 사용")
        response_language = "en"
    return customs, use_custom, response_language


def _save_llm_edit_custom(
    customs: dict, use_custom: bool | None, response_language: str | None = None,
) -> None:
    """전달된 커스텀 템플릿과 설정을 저장하고 기존 파일을 백업한다.

    customs에 없는 슬롯과 None인 설정은 기존 값을 보존한다.
    """
    os.makedirs(ASSET_DATA_DIR, exist_ok=True)
    requirements_dir = os.path.join(data_root(BASE_DIR), "backups")
    os.makedirs(requirements_dir, exist_ok=True)

    def _backup_required(path: str, slot: str) -> None:
        if not os.path.isfile(path):
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = os.path.join(
            requirements_dir,
            f"llm_prompt_edit_{slot}_before_save_{stamp}{os.path.splitext(path)[1]}",
        )
        shutil.copy2(path, backup_path)
        print(f"[LLM_EDIT] {slot} 기존 파일 backups 백업 완료: {backup_path}")

    for slot, text in customs.items():
        path = SLOTS.get(slot, {}).get("custom_file")
        if not path:
            print(f"[LLM_EDIT] 저장: 알 수 없는 슬롯 '{slot}' 스킵")
            continue
        text = text or ""
        if os.path.isfile(path):
            try:
                _backup_required(path, slot)
                shutil.copy2(path, path + ".bak")
            except Exception as e:
                print(f"[LLM_EDIT] {slot} 백업 실패: {e}")
                traceback.print_exc()
                raise
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception as e:
            print(f"[LLM_EDIT] {slot} 저장 실패: {e}")
            traceback.print_exc()
            raise

    meta = {}
    if os.path.isfile(LLM_EDIT_META_FILE):
        try:
            with open(LLM_EDIT_META_FILE, "r", encoding="utf-8") as f:
                meta = json.load(f)
            _backup_required(LLM_EDIT_META_FILE, "meta")
            shutil.copy2(LLM_EDIT_META_FILE, LLM_EDIT_META_FILE + ".bak")
        except Exception as e:
            print(f"[LLM_EDIT] meta 백업 실패: {e}")
            traceback.print_exc()
            raise

    try:
        if use_custom is not None:
            meta["use_custom"] = bool(use_custom)
        if response_language is not None:
            meta["response_language"] = response_language
        with open(LLM_EDIT_META_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[LLM_EDIT] meta 저장 실패: {e}")
        traceback.print_exc()
        raise


def _effective_text(slot: str, custom_text: str = None, use_custom: bool = None) -> str:
    """슬롯의 실제 적용 텍스트.

    규칙: use_custom 이 켜져 있고 해당 슬롯 custom 텍스트가 비어있지 않으면 custom,
    아니면 builtin. custom_text/use_custom 이 None 이면 디스크에서 로드한다.
    """
    customs, uc, response_language = _load_llm_edit_custom()
    if use_custom is None or custom_text is None:
        if use_custom is None:
            use_custom = uc
        if custom_text is None:
            custom_text = customs.get(slot, "")
    text = custom_text if use_custom and custom_text.strip() else SLOTS[slot]["builtin"]()
    language = {"en": "English", "ko": "Korean"}[response_language]
    text = text.replace("{response_language}", language)
    if slot in ("system", "system_chansub", "system_moss"):
        text += (
            f"\n\n## Response language\nWrite the plan and explanatory response text in {language}. "
            "This selected response language takes precedence over language instructions in the "
            "editing templates and source input. Keep image-prompt fields and tags in English "
            "and preserve exact names and identifiers."
        )
    return text


def get_effective_system_prompt() -> str:
    """실제 LLM 호출에 사용할 system 프롬프트."""
    return _effective_text("system")


def get_effective_system_prompt_chansub() -> str:
    """챈섭 Comfy 프롬프트 편집에 사용할 system 프롬프트."""
    return _effective_text("system_chansub")


def get_effective_system_prompt_moss() -> str:
    """MOSS 레이아웃 프롬프트 편집에 사용할 system 프롬프트."""
    return _effective_text("system_moss")


def get_effective_user_template_v3() -> str:
    """실제 LLM 호출에 사용할 user 지시(V3) 템플릿."""
    return _effective_text("user_v3")


def get_effective_user_template_v1() -> str:
    """실제 LLM 호출에 사용할 user 지시(V1) 템플릿."""
    return _effective_text("user_v1")


def get_effective_user_template_chansub() -> str:
    """실제 LLM 호출에 사용할 챈섭 Comfy user 지시 템플릿."""
    return _effective_text("user_chansub")


def get_effective_user_template_moss() -> str:
    """실제 LLM 호출에 사용할 MOSS 레이아웃 user 지시 템플릿."""
    return _effective_text("user_moss")

# 빌드본 포맷 감지에 필요한 블럭 헤더들
REQUIRED_HEADERS = [
    "ANIMA_CONTENT", "ANIMA_ALL", "SDXL",
    "CHAR_LIST", "ANIMA_ARTIST", "SDXL_ARTIST",
    "ANIMA_QUALITY", "SDXL_QUALITY",
]

# 편집 대상 주제 3개 블럭
SUBJECT_BLOCKS = ("ANIMA_CONTENT", "ANIMA_ALL", "SDXL")

# 블럭 헤더 한 줄 매칭: [NAME]\n<내용 한 줄>
_BLOCK_RE = re.compile(r"^\[([A-Z_]+)\]\n(.*)$", re.MULTILINE)
# 재조립용: 주제 3개 블럭의 헤더+내용
_SUBJECT_RE = re.compile(r"^(\[(?:ANIMA_CONTENT|ANIMA_ALL|SDXL)\]\n).*$", re.MULTILINE)


def parse_blocks(positive: str) -> dict:
    """positive 를 [블럭명] -> 내용(단일 라인) dict 로 분할.

    빌더(illust_prompt_builder.py 484~606)는 각 블럭을 "[NAME]\\n<내용>" 형태로
    "\\n" 으로 연결하므로, 블럭 내용은 항상 단일 라인이다.
    """
    blocks = {}
    for m in _BLOCK_RE.finditer(positive):
        name = m.group(1)
        content = m.group(2)
        blocks[name] = content
    return blocks


def detect_build_format(positive: str) -> bool:
    """빌드본 포맷 여부 — 편집에 필요한 8개 헤더가 모두 있는지 검사.

    배치/비삽화 백업은 [UPSCALE]/[ILXL] 등 다른 포맷이거나 헤더 자체가 없다.
    """
    for h in REQUIRED_HEADERS:
        if not re.search(rf"^\[{h}\]\n", positive, re.MULTILINE):
            return False
    return True


def _split_tokens(content: str) -> list:
    """", " 구분 문자열을 토큰 리스트로. 빈 토큰/공백 제거."""
    if not content:
        return []
    return [t.strip() for t in content.split(",") if t.strip()]


def _load_bot_data(bot_name: str):
    """bot.json 에서 bot_name 으로 bot dict 찾기 (대소문자 무관). 실패 시 None."""
    if not bot_name:
        return None
    try:
        with open(BOT_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[LLM_EDIT] bot.json 로드 실패(bot_name={bot_name}): {e}")
        return None
    bots = data.get("bots", []) if isinstance(data, dict) else []
    if isinstance(bots, dict):
        # bots 가 dict 인 경우 name 키로 직접 조회
        b = bots.get(bot_name)
        if b:
            return b
        for k, v in bots.items():
            if k.lower() == bot_name.lower():
                return v
        return None
    for b in bots:
        if isinstance(b, dict) and str(b.get("name", "")).lower() == bot_name.lower():
            return b
    return None


def recover_triggers(blocks: dict, bot_name: str) -> dict:
    """감지된 캐릭터(CHAR_LIST)의 LoRA 트리거워드 집합을 복원.

    반환: {"anima": set[str], "sdxl": set[str]}

    bot.json 에서 각 캐릭터의 공통 LoRA trigger 필드를 수집한다.
    이전 1인 설정을 인원수와 무관하게 사용하며, 다인 설정은 읽지 않는다.
    bot.json 로드/매칭 실패 시 폴백: CHAR_LIST 의 캐릭터명 자체를 트리거로 사용
    (트리거 기본값 = 캐릭터명). 절대 예외를 던지지 않는다(best-effort).
    """
    anima = set()
    sdxl = set()

    char_list_str = blocks.get("CHAR_LIST", "")
    char_names = [c.strip() for c in char_list_str.split(",") if c.strip()]
    if not char_names:
        print("[LLM_EDIT] recover_triggers: CHAR_LIST 비어 있음 — 트리거 복원 불가")
        return {"anima": anima, "sdxl": sdxl}

    bot = _load_bot_data(bot_name)
    if bot is None:
        # 폴백: 캐릭터명을 트리거로 사용
        print(f"[LLM_EDIT] recover_triggers: bot 데이터 없음(bot_name={bot_name!r}) — "
              f"CHAR_LIST 이름을 트리거로 폴백 사용: {char_names}")
        for n in char_names:
            anima.add(n)
            sdxl.add(n)
        return {"anima": anima, "sdxl": sdxl}

    characters = bot.get("characters", []) if isinstance(bot, dict) else []

    for char_name in char_names:
        # 대소문자 무관 캐릭터 매칭
        char_data = next(
            (c for c in characters
             if isinstance(c, dict) and str(c.get("name", "")).lower() == char_name.lower()),
            None,
        )
        if not char_data:
            # 매칭 실패 시 캐릭터명을 트리거로 폴백
            anima.add(char_name)
            sdxl.add(char_name)
            continue
        loras = list(char_data.get("loras_solo", char_data.get("loras", [])) or [])
        for lora in loras:
            if not isinstance(lora, dict):
                continue
            trigger = lora.get("trigger", char_name)
            base = lora.get("BASE", "anima")
            if base == "sdxl":
                sdxl.add(trigger)
            else:
                anima.add(trigger)

    return {"anima": anima, "sdxl": sdxl}


def validate_character_selection(bot: object, character_names: object) -> list[str]:
    """활성 봇의 캐릭터 선택을 검증하고 슬롯 순서대로 정식 이름을 반환한다."""
    if not isinstance(bot, dict):
        raise ValueError("활성 봇 데이터가 올바르지 않습니다")
    requested = [str(name or "").strip() for name in (character_names or [])]
    # Old image backups may retain an unmatched quote from a generated name.
    # Clean before duplicate/membership checks so all identity metadata is
    # rebuilt with the same canonical names by the existing edit pipeline.
    normalized = [name.strip('\"“”').strip() for name in requested]
    if normalized != requested:
        print(f"[LLM_EDIT:IDENTITY] 백업 캐릭터 이름 인용부호 정리: {requested!r} -> {normalized!r}")
    requested = normalized
    if not requested or any(not name for name in requested):
        print(f"[LLM_EDIT:IDENTITY] 캐릭터 선택 누락: {requested}")
        raise ValueError("각 슬롯의 캐릭터를 선택해주세요")
    if len({name.casefold() for name in requested}) != len(requested):
        print(f"[LLM_EDIT:IDENTITY] 캐릭터 선택 중복: {requested}")
        raise ValueError(f"같은 캐릭터를 여러 슬롯에 선택할 수 없습니다: {requested}")

    canonical = {
        str(character.get("name") or "").strip().casefold(): str(
            character.get("name") or ""
        ).strip()
        for character in (bot.get("characters") or [])
        if isinstance(character, dict) and str(character.get("name") or "").strip()
    }
    missing = [name for name in requested if name.casefold() not in canonical]
    if missing:
        print(
            f"[LLM_EDIT:IDENTITY] 활성 봇에 없는 캐릭터 선택: "
            f"bot={bot.get('name')!r}, missing={missing}"
        )
        raise ValueError(f"활성 봇에서 캐릭터를 찾을 수 없습니다: {', '.join(missing)}")
    return [canonical[name.casefold()] for name in requested]


def collect_character_triggers(bot: dict, character_names: list[str]) -> dict:
    """선택 캐릭터의 메인/Regional Conditioning 트리거를 수집한다."""
    names = validate_character_selection(bot, character_names)
    characters = bot.get("characters") or []
    anima = []
    sdxl = []
    anima_by_char = {name: [] for name in names}
    shared_anima = []

    def append_unique(target: list, value: object) -> None:
        text = str(value or "").strip()
        if text and text not in target:
            target.append(text)

    for name in names:
        character = next(
            (
                item
                for item in characters
                if isinstance(item, dict)
                and str(item.get("name") or "").strip().casefold() == name.casefold()
            ),
            None,
        )
        if character is None:
            raise ValueError(f"선택 캐릭터 데이터를 찾을 수 없습니다: {name}")
        for lora in character.get("loras_solo", character.get("loras", [])) or []:
            if not isinstance(lora, dict):
                continue
            trigger = lora.get("trigger", name)
            if lora.get("BASE", "anima") == "sdxl":
                append_unique(sdxl, trigger)
            else:
                append_unique(anima, trigger)
                append_unique(anima_by_char[name], trigger)

    return {
        "anima": set(anima),
        "sdxl": set(sdxl),
        "anima_ordered": anima,
        "sdxl_ordered": sdxl,
        "anima_by_char": anima_by_char,
        "shared_anima": shared_anima,
    }


def character_selection_contract(
    bot: dict,
    previous_names: list[str],
    selected_names: list[str],
    visual_bases: dict[str, dict] | None = None,
) -> str:
    """LLM이 선택된 캐릭터/프로필을 scene_char에 명시하도록 계약을 만든다."""
    names = validate_character_selection(bot, selected_names)
    characters = bot.get("characters") or []
    identity_lines = []
    for index, name in enumerate(names):
        character = next(
            item
            for item in characters
            if isinstance(item, dict)
            and str(item.get("name") or "").strip().casefold() == name.casefold()
        )
        visual_base = next((
            value for base_name, value in (visual_bases or {}).items()
            if str(base_name).casefold() == name.casefold()
            and isinstance(value, dict)
        ), {})
        from modes.illust_prompt_builder import IllustPromptBuilder

        deduped = IllustPromptBuilder.deduplicate_character_profile_fields(
            gender_tag=str(character.get("gender_tag") or "").strip(),
            appearance=[
                str(item.get("tag") if isinstance(item, dict) else item).strip()
                for item in (visual_base.get("appearance") or [])
                if str(item.get("tag") if isinstance(item, dict) else item).strip()
            ],
            face_tags=str(character.get("face_tags") or "").strip(),
            eye_tags=str(character.get("eye_tags") or "").strip(),
            absolute_tags=str(character.get("absolute_tags") or "").strip(),
        )
        appearance = ", ".join(deduped["appearance"])
        default_outfit = ", ".join(
            str(item.get("tag") if isinstance(item, dict) else item).strip()
            for item in (visual_base.get("outfit") or [])
            if str(item.get("tag") if isinstance(item, dict) else item).strip()
        )
        profile_label = str(
            visual_base.get("visual_profile_label")
            or visual_base.get("visual_profile_id")
            or ""
        ).strip()
        identity_lines.append(
            f"{index + 1}. {name}: selected visual profile={profile_label or '(default)'}; "
            f"fixed appearance={appearance or '(none)'}; "
            f"default outfit fallback={default_outfit or '(none)'}; "
            f"gender={deduped['gender_tag'] or '(none)'}; "
            f"face={deduped['face_tags'] or '(none)'}; "
            f"eyes={deduped['eye_tags'] or '(none)'}"
            + (f"; absolute={deduped['absolute_tags']}" if deduped["absolute_tags"] else "")
        )
    return (
        "\n\n## User-selected character identity contract (mandatory)\n"
        f"Previous character order: {json.dumps(previous_names, ensure_ascii=False)}\n"
        f"New exact character order: {json.dumps(names, ensure_ascii=False)}\n"
        "The user explicitly selected these identities, so this contract overrides the generic "
        "instruction to preserve the previous character identity. Remove conflicting old identity "
        "traits and rewrite scene_char for the selected characters while preserving pose, outfit, "
        "and scene details that remain unrelated after the causal audit. Any such detail identified "
        "as contributing to the unwanted result is affected and must be removed or rewritten in the "
        "final scene even when the user's wording does not name it directly.\n"
        "Canonical identity reference from the active bot:\n"
        + "\n".join(identity_lines)
        + "\nEach scene_char character block must start with its exact selected character name. "
        "For two characters, keep the exact order and use one ` | ` separator. "
        "Treat each selected visual profile's fixed appearance as mandatory. Its default outfit is "
        "the fallback only when the user's edit direction does not establish another outfit."
    )


def apply_visual_profile_appearance(
    parsed: dict,
    character_names: list[str],
    visual_bases: dict[str, dict] | None,
    previous_visual_bases: list[dict] | None = None,
) -> dict:
    """Bind fixed appearance tags from explicitly selected visual profiles.

    Old fixed-appearance tags are removed only by exact tag identity.  The selected
    profile's fixed tags are then restored deterministically; outfit choice remains
    with the LLM because a user's edit direction may intentionally change clothing.
    """
    scene = _coerce_scene_fields(parsed)
    names = [str(name or "").strip() for name in character_names]
    blocks = _split_char_blocks(scene.get("scene_char", ""))
    if len(blocks) != len(names):
        raise ValueError(
            "프로필 외형을 적용할 캐릭터 수와 장면 블록 수가 다릅니다: "
            f"characters={len(names)}, blocks={len(blocks)}"
        )

    def tag_values(base: dict | None, field: str) -> list[str]:
        values = (base or {}).get(field) or []
        return [
            str(value.get("tag") if isinstance(value, dict) else value).strip()
            for value in values
            if str(value.get("tag") if isinstance(value, dict) else value).strip()
        ]

    updated_blocks = []
    for index, (name, block) in enumerate(zip(names, blocks)):
        selected_base = next((
            value for base_name, value in (visual_bases or {}).items()
            if str(base_name).casefold() == name.casefold()
            and isinstance(value, dict)
        ), {})
        selected_tags = tag_values(selected_base, "appearance")
        previous_base = (
            previous_visual_bases[index]
            if previous_visual_bases and index < len(previous_visual_bases)
            and isinstance(previous_visual_bases[index], dict)
            else {}
        )
        from modes.illust_prompt_builder import IllustPromptBuilder

        old_tag_ids = {
            IllustPromptBuilder._tag_identity_key(tag)
            for tag in tag_values(previous_base, "appearance")
            if IllustPromptBuilder._tag_identity_key(tag)
        }
        tokens = IllustPromptBuilder.deduplicate_tag_list(_split_tokens(block))
        character_name_ids = {candidate.casefold() for candidate in names}
        filtered = [
            token for token in tokens
            if IllustPromptBuilder._tag_identity_key(token) not in old_tag_ids
            and token.casefold() not in character_name_ids
        ]
        existing_ids = {
            IllustPromptBuilder._tag_identity_key(token)
            for token in filtered
            if IllustPromptBuilder._tag_identity_key(token)
        }
        additions = [
            tag for tag in IllustPromptBuilder.deduplicate_tag_list(selected_tags)
            if IllustPromptBuilder._tag_identity_key(tag) not in existing_ids
        ]
        updated_blocks.append(
            _join_tags(*IllustPromptBuilder.deduplicate_tag_list([name, *additions, *filtered]))
        )
        print(
            f"[LLM_EDIT:PROFILE] 고정 외형 적용: character={name!r}, "
            f"profile={selected_base.get('visual_profile_id')!r}, "
            f"removed={len(tokens) - len(filtered)}, added={additions}"
        )

    result = dict(parsed)
    result.update(scene)
    result["scene_char"] = " | ".join(updated_blocks)
    return result


def bind_scene_characters(
    parsed: dict,
    character_names: list[str],
    previous_names: list[str] = None,
) -> dict:
    """LLM scene_char 블록을 선택 캐릭터의 정확한 슬롯 이름에 결속한다."""
    scene = _coerce_scene_fields(parsed)
    names = [str(name or "").strip() for name in character_names]
    blocks = _split_char_blocks(scene.get("scene_char", ""))
    if len(names) == 1 and len(blocks) > 1:
        print(
            "[LLM_EDIT:IDENTITY] 단일 캐릭터 scene_char의 잘못된 블록 구분자를 "
            f"자동 복구합니다: blocks={len(blocks)}, character={names[0]!r}"
        )
        blocks = [_join_tags(*blocks)]
    if len(blocks) != len(names):
        raise ValueError(
            "선택 캐릭터 수와 LLM scene_char 블록 수가 다릅니다: "
            f"characters={len(names)}, blocks={len(blocks)}"
        )
    bound = []
    discarded_names = {
        str(old_name or "").strip().casefold()
        for old_name in (previous_names or [])
        if str(old_name or "").strip()
    }
    for name, block in zip(names, blocks):
        tokens = _split_tokens(block)
        discarded_names.add(name.casefold())
        tokens = [token for token in tokens if token.casefold() not in discarded_names]
        bound.append(_join_tags(name, *tokens))
    result = dict(parsed)
    result.update(scene)
    result["scene_char"] = " | ".join(bound)
    return result


def extract_scene_tokens(block_content: str, prefix_tokens: set) -> str:
    """블럭 내용에서 접두부(트리거/아티스트/품질) 토큰을 제거해 장면 토큰만 추출.

    prefix_tokens: 이 블럭의 접두부로 간주할 토큰 집합(정확 매칭, strip 후 비교).
    반환: ", " 로 join 된 장면 토큰 문자열.
    """
    if not block_content:
        return ""
    prefix_norm = {t.strip() for t in prefix_tokens if t and t.strip()}
    scene = []
    for tok in _split_tokens(block_content):
        if tok in prefix_norm:
            continue
        scene.append(tok)
    return ", ".join(scene)


def build_prefix_sets(blocks: dict, triggers: dict) -> dict:
    """각 주제 블럭별 접두부 토큰 집합을 구성.

    ANIMA_CONTENT 접두부 = anima 트리거 + anima 아티스트
    ANIMA_ALL    접두부 = anima 트리거 + anima 아티스트 + anima 품질
    SDXL         접두부 = sdxl 트리거 + sdxl 아티스트 + sdxl 품질
    """
    anima_artists = set(_split_tokens(blocks.get("ANIMA_ARTIST", "")))
    sdxl_artists = set(_split_tokens(blocks.get("SDXL_ARTIST", "")))
    anima_quality = set(_split_tokens(blocks.get("ANIMA_QUALITY", "")))
    sdxl_quality = set(_split_tokens(blocks.get("SDXL_QUALITY", "")))

    return {
        "ANIMA_CONTENT": set(triggers["anima"]) | anima_artists,
        "ANIMA_ALL": set(triggers["anima"]) | anima_artists | anima_quality,
        "SDXL": set(triggers["sdxl"]) | sdxl_artists | sdxl_quality,
    }


def _substitute_placeholders(template: str, values: dict) -> str:
    """template 안의 {key} 플레이스홀더를 values[key] 로 치환.

    str.format 이 아니다(안전) — danbooru 태그/JSON 스키마에 중괄호가 섞여 있어 포맷
    이스케이프를 강제하기보다 정확한 리터럴 치환이 안전하다.
    값이 None 이거나 빈 문자열이면 '(none)' 으로 치환(빈 섹션 방지).
    치환 후에도 남은 {word} 패턴이 있으면 경고 로그(오타/알 수 없는 키).
    """
    out = template
    for key, val in values.items():
        ph = "{" + key + "}"
        if val is None or str(val).strip() == "":
            val = "(none)"
        else:
            val = str(val)
        out = out.replace(ph, val)

    leftover = set(re.findall(r"\{[a-z_]+\}", out))
    if leftover:
        print(f"[LLM_EDIT] 치환되지 않은 플레이스홀더가 템플릿에 남음: {leftover}")
    return out


def _multi_char_edit_contract(payload: object, mask_layout: dict | None = None) -> str:
    """영역별 장면 조건과, 허용된 요청에만 실제 마스크 좌표를 전달한다."""
    if not isinstance(payload, dict) or payload.get("enable") is not True:
        return ""
    names = [str(name or "").strip() for name in (payload.get("char_name_list") or [])]
    informs = [str(value or "").strip() for value in (payload.get("char_inform") or [])]
    if not 1 <= len(names) <= 3 or len(informs) != len(names):
        raise ValueError(
            "MULTI_CHAR 편집 계약의 캐릭터 정보가 올바르지 않습니다: "
            f"names={names}, informs={len(informs)}"
        )
    current_regions = "\n".join(
        f"{index + 1}. {name}: {info}"
        for index, (name, info) in enumerate(zip(names, informs))
    )
    contract = (
        "\n\n## Multi-character regional edit contract (mandatory)\n"
        "Keep the named character count and return character descriptions in the given order.\n"
        f"Exact regional order: {json.dumps(names, ensure_ascii=False)}\n"
        "Current per-character regional prompts:\n"
        f"{current_regions}\n"
        f"Current shared background: {str(payload.get('background_prompt') or '').strip()}\n"
        f"Current shared composition: {str(payload.get('composition_prompt') or '').strip()}\n"
        "Return the COMPLETE edited values, not deltas. `scene_char` MUST contain exactly "
        f"{len(names)} non-empty character blocks in the same order, separated by a single "
        "` | `. Put only shared background/location/lighting in `scene_setup`, and put the "
        "shared spatial composition/auxiliary description in `scene_supplement`."
    )
    if mask_layout is not None:
        contract += (
            "\n\n## Regional layout editing: enabled\n"
            "Current mask layout (reference data):\n"
            + json.dumps(mask_layout["regions"], ensure_ascii=False)
            + "\nMove and resize these regions to fit the user's intended edit and the final "
            "scene you write. Use the current image, when available, to understand framing, "
            "visible body extent, and the problem being corrected; do not lock the edited "
            "layout to an unwanted pose in that image. Keep each region attached to its named "
            "character and cover that character's intended visible extent in the edited composition. "
            "Preserve unrelated regions when their placement already fits.\n"
            "Coordinates are normalized to the canvas: x/y are the top-left corner, width/height "
            "are positive sizes; x/y >= 0 and x + width <= 1, y + height <= 1. "
            "Keep the same named characters; do not create new people or expand an anonymous "
            "interaction fragment into another character.\n"
            "Alongside plan and scene_* in the same JSON object, return a `regions` array with "
            "one object per named character: {\"name\": \"exact character name\", \"x\": 0.1, "
            "\"y\": 0.1, \"width\": 0.3, \"height\": 0.8}. Return complete coordinates, "
            "including unchanged regions. Keep scene_char in the given character order even "
            "if their spatial positions change; the server will align region channels and prompts. "
            "Describe the actual layout changes in plan using the selected response language, consistent with scene_*."
        )
    return contract


def build_llm_messages(
    direction: str,
    scene_current: str,
    scene_sdxl: str,
    multi_char_payload: dict = None,
    identity_contract: str = "",
    additional_contract: str = "",
    mask_layout: dict | None = None,
) -> list:
    """LLM(비전) 호출용 messages 빌드 (V3 빌드본).

    이미지는 callLLMVision 의 _build_vision_messages 가 마지막 user 메시지에
    image_url 파트로 추가하므로, 여기서는 텍스트만 작성한다.
    system/user 모두 get_effective_* (builtin 또는 사용자 custom 빈칸폴백) 템플릿을
    사용하고, 동적 데이터(direction/scene_*)는 플레이스홀더로 치환한다.
    """
    system = get_effective_system_prompt()
    if mask_layout is not None:
        system += (
            " For this request, editing scope also includes the named regional mask coordinates. "
            "Return revised regions alongside the edited scene fields as specified below."
        )
    template = get_effective_user_template_v3()
    user = _substitute_placeholders(template, {
        "direction": direction,
        "scene_current": scene_current,
        "scene_sdxl": scene_sdxl,
    })
    user += _multi_char_edit_contract(multi_char_payload, mask_layout)
    if identity_contract:
        user += str(identity_contract)
    if additional_contract:
        user += str(additional_contract)

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _repair_json_escapes(text: str) -> str:
    """danbooru 태그의 잘못된 JSON 이스케이프를 복구해 json.loads 가 가능하게 한다.

    JSON 이 허용하는 백슬래시 이스케이프는 \\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX 뿐인데,
    LLM 이 프롬프트 안의 \\\\(, \\\\), \\\\:, \\\\! 등을 그대로 JSON 문자열에 넣어버리면
    json.loads 가 "Invalid \\escape" 로 실�다. 이 함수는 유효 이스케이프가 아닌 \\\\X 를
    \\\\\\\\X(= 리터럴 백슬래시 + X)로 변환한다. 이미 정당하게 이스케이프된 시퀀스는 그대로 둔다.
    """
    out = []
    i = 0
    n = len(text)
    # 단문자 유효 이스케이프 다음 문자 (u 제외 — \uXXXX 별도 처리)
    valid_single = set('"\\/bfnrt')
    while i < n:
        c = text[i]
        if c == '\\' and i + 1 < n:
            nxt = text[i + 1]
            if nxt in valid_single:
                out.append(c)
                out.append(nxt)
                i += 2
                continue
            if nxt == 'u' and i + 5 < n:
                # \u 뒤 4자리 hex 면 유효 이스케이프 — 그대로
                hex4 = text[i + 2:i + 6]
                if all(ch in '0123456789abcdefABCDEF' for ch in hex4):
                    out.append(c)
                    out.append(text[i + 1:i + 6])
                    i += 6
                    continue
            # 잘못된 이스케이프: 백슬래시를 두 배로(리터럴 백슬래시 + 원래 문자)
            out.append('\\\\')
            out.append(nxt)
            i += 2
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def _repair_json_closing_brackets(text: str) -> str:
    """Insert missing inner closers only before an existing outer closer.

    Leave strings and values untouched. Never complete a truncated document;
    json.loads and the caller's schema validator must still accept the result.
    """
    closers = []
    out = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            closers.append("}" if char == "{" else "]")
        elif char in "}]":
            if char not in closers:
                return text
            while closers[-1] != char:
                out.append(closers.pop())
            closers.pop()
        out.append(char)
    return text if in_string or closers else "".join(out)


_MISSING_KEY_QUOTE_RE = re.compile(
    r'"([A-Za-z_][A-Za-z0-9_-]*):(?=\s*(?:\[|\{|"|-?\d|true\b|false\b|null\b))'
)
_MISSING_KEY_OPEN_QUOTE_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_-]*)"?\s*:(?=\s*(?:\[|\{|"|-?\d|true\b|false\b|null\b))'
)
_NEXT_ARRAY_OBJECT_RE = re.compile(r"\}\s*,\s*\{")


def _scan_json_string_end(text: str, start: int) -> int:
    """Return index of the closing quote for a JSON string starting at start, or -1."""
    i = start + 1
    n = len(text)
    escaped = False
    while i < n:
        ch = text[i]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            return i
        i += 1
    return -1


def _peek_non_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _repair_json_syntax(text: str) -> str:
    """Repair narrow, unambiguous LLM JSON quote/comma slips using container context.

    Handles:
    - Missing closing quote on an object key before ':' (e.g. "face_tags:["a"]).
    - Missing opening quote (or both quotes) on an object key before ':' (e.g. limit":300 or limit:300).
    - Stray opening quote right before '[' or '{' in value position
      (e.g. "face_tags":"["a","b"] or "face_tags":"["a","b"]").
    - Trailing commas immediately before '}' or ']'.
    """
    out = []
    stack = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            out.append(ch)
            i += 1
            continue
        top = stack[-1] if stack else None
        if ch != '"' and top and top["type"] == "object" and top["expect"] == "key":
            match = _MISSING_KEY_OPEN_QUOTE_RE.match(text, i)
            if match:
                out.append(f'"{match.group(1)}":')
                top["expect"] = "value"
                i = match.end()
                continue
        if ch == '"':
            if top and top["type"] == "object" and top["expect"] == "key":
                match = _MISSING_KEY_QUOTE_RE.match(text, i)
                if match:
                    str_end = _scan_json_string_end(text, i)
                    after_idx = _peek_non_ws(text, str_end + 1) if str_end != -1 else n
                    if str_end == -1 or after_idx >= n or text[after_idx] != ":":
                        out.append(f'"{match.group(1)}":')
                        top["expect"] = "value"
                        i = match.end()
                        continue
            elif top and top["expect"] == "value" and i + 1 < n and text[i + 1] in "[{":
                str_end = _scan_json_string_end(text, i)
                after_idx = _peek_non_ws(text, str_end + 1) if str_end != -1 else n
                after_ch = text[after_idx] if after_idx < n else ""
                if str_end == -1 or after_ch not in (",", "}", "]", ""):
                    container = text[i + 1]
                    out.append(container)
                    top["expect"] = "comma"
                    stack.append({
                        "type": "array" if container == "[" else "object",
                        "expect": "value" if container == "[" else "key",
                        "stray_close_quote": True,
                    })
                    i += 2
                    continue
            str_end = _scan_json_string_end(text, i)
            if str_end == -1:
                out.append(text[i:])
                break
            out.append(text[i:str_end + 1])
            if top:
                top["expect"] = "colon" if (top["type"] == "object" and top["expect"] == "key") else "comma"
            i = str_end + 1
            continue
        if ch == ":":
            out.append(ch)
            if top and top["type"] == "object":
                top["expect"] = "value"
            i += 1
            continue
        if ch == ",":
            nxt = _peek_non_ws(text, i + 1)
            if nxt < n and text[nxt] in "}]":
                i += 1
                continue
            out.append(ch)
            if top:
                top["expect"] = "key" if top["type"] == "object" else "value"
            i += 1
            continue
        if ch == "{":
            out.append(ch)
            if top:
                top["expect"] = "comma"
            stack.append({"type": "object", "expect": "key", "stray_close_quote": False})
            i += 1
            continue
        if ch == "[":
            out.append(ch)
            if top:
                top["expect"] = "comma"
            stack.append({"type": "array", "expect": "value", "stray_close_quote": False})
            i += 1
            continue
        if ch in "}]":
            out.append(ch)
            popped = stack.pop() if stack else None
            i += 1
            if popped and popped["stray_close_quote"] and i < n and text[i] == '"':
                after_idx = _peek_non_ws(text, i + 1)
                if after_idx >= n or text[after_idx] in ",}]":
                    i += 1
            continue
        out.append(ch)
        if top and top["expect"] == "value":
            top["expect"] = "comma"
        i += 1
    return "".join(out)


def salvage_json_array_objects(raw: str, array_keys: tuple[str, ...]) -> tuple[list[dict], int]:
    """Recover intact dict rows from a damaged JSON array response.

    Returns (recovered_objects, skipped_count). Only skips elements whose JSON
    syntax remains unreadable after local repair so a single broken row does not
    discard an entire batch.
    """
    if not raw or not isinstance(raw, str):
        return [], 0
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    text = _repair_json_syntax(_repair_json_escapes(text))

    start = -1
    for key in array_keys:
        match = re.search(rf'"{re.escape(key)}"\s*:\s*\[', text)
        if match:
            start = match.end()
            break
    if start == -1:
        bracket = text.find("[")
        if bracket == -1:
            return [], 0
        start = bracket + 1

    decoder = json.JSONDecoder(strict=False)
    recovered = []
    skipped = 0
    pos = start
    n = len(text)
    while pos < n:
        pos = _peek_non_ws(text, pos)
        while pos < n and text[pos] == ",":
            pos = _peek_non_ws(text, pos + 1)
        if pos >= n or text[pos] == "]":
            break
        if text[pos] != "{":
            next_brace = text.find("{", pos)
            if next_brace == -1:
                break
            pos = next_brace
        try:
            obj, end = decoder.raw_decode(text, pos)
        except Exception:
            skipped += 1
            boundary = _NEXT_ARRAY_OBJECT_RE.search(text, pos + 1)
            if not boundary:
                break
            candidate_slice = text[pos:boundary.start() + 1]
            balanced = _repair_json_closing_brackets(candidate_slice)
            if balanced != candidate_slice:
                try:
                    repaired_obj = json.loads(balanced, strict=False)
                except Exception:
                    repaired_obj = None
                if isinstance(repaired_obj, dict):
                    recovered.append(repaired_obj)
                    skipped -= 1
            pos = boundary.end() - 1
            continue
        if isinstance(obj, dict):
            recovered.append(obj)
        pos = end
    return recovered, skipped


def parse_llm_json(raw: str, *, repair_closing_brackets: bool = False):
    """Parse LLM JSON after removing fences and repairing invalid tag escapes.

    Callers with schema validation may opt into missing inner closer repair.
    Return None when the response still cannot be parsed.
    """
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()

    # 코드펜스 제거
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    # 1차: 그대로 파싱
    try:
        return json.loads(text, strict=False)
    except Exception:
        pass

    # 2차: { ... } 슬라이스 추출 재시도
    first = text.find("{")
    last = text.rfind("}")
    if first == -1 or last == -1 or last <= first:
        print(f"[LLM_EDIT] parse_llm_json: JSON 객체를 찾을 수 없음 (raw: {text!r})")
        return None

    slice_ = text[first:last + 1]
    try:
        return json.loads(slice_, strict=False)
    except Exception:
        pass

    # 3차: 잘못된 이스케이프 복구 후 재시도
    repaired = _repair_json_escapes(slice_)
    try:
        return json.loads(repaired, strict=False)
    except Exception as exc:
        error = exc

    # 4차: 명백한 키/배열 따옴표 오타·후행 쉼표 복구 후 재시도
    syntax_repaired = _repair_json_syntax(repaired)
    if syntax_repaired != repaired:
        try:
            parsed = json.loads(syntax_repaired, strict=False)
        except Exception as exc:
            error = exc
        else:
            print("[LLM_EDIT] parse_llm_json: 손상된 JSON 구문(따옴표/쉼표) 복구 완료")
            return parsed

    if repair_closing_brackets:
        for candidate in (syntax_repaired, repaired):
            balanced = _repair_json_closing_brackets(candidate)
            if balanced != candidate:
                try:
                    parsed = json.loads(balanced, strict=False)
                except Exception as exc:
                    error = exc
                else:
                    print("[LLM_EDIT] parse_llm_json: 누락된 내부 닫는 괄호 복구 완료")
                    return parsed
    print(f"[LLM_EDIT] parse_llm_json: JSON 파싱 실패: {error}\n"
          f"  repaired(앞 300자): {repaired[:300]!r}")
    return None


def _coerce_scene_fields(parsed: dict) -> dict:
    """LLM JSON 에서 scene_* 필드를 안전하게 문자열로 추출(누락/타입오류 방어)."""
    if not isinstance(parsed, dict):
        return {}

    def _str(key):
        v = parsed.get(key, "")
        if v is None:
            return ""
        if isinstance(v, list):
            return ", ".join(str(x).strip() for x in v if str(x).strip())
        return str(v).strip()

    return {
        "plan": _str("plan"),
        "scene_setup": _str("scene_setup"),
        "scene_char": _str("scene_char"),
        "scene_supplement": _str("scene_supplement"),
    }


def _join_tags(*parts) -> str:
    """빈 값을 제거하고 ", " 로 join."""
    return ", ".join(p.strip() for p in parts if p and p.strip())


def validate_multi_char_edit_result(parsed: object, payload: object) -> tuple[bool, str]:
    """LLM 다인 편집 결과가 고정 R/G/B 순서로 다시 나눌 수 있는지 검사한다."""
    if not isinstance(payload, dict) or payload.get("enable") is not True:
        return True, ""
    scene = _coerce_scene_fields(parsed)
    names = [str(name or "").strip() for name in (payload.get("char_name_list") or [])]
    blocks = _split_char_blocks(scene.get("scene_char", ""))
    if len(blocks) != len(names):
        reason = (
            "다인 편집 scene_char 블록 수가 RGB 캐릭터 수와 다릅니다: "
            f"expected={len(names)}, actual={len(blocks)}, order={names}"
        )
        print(f"[LLM_EDIT:MULTI_CHAR] {reason}")
        return False, reason
    if any(not block.strip() for block in blocks):
        reason = f"다인 편집 scene_char에 빈 캐릭터 블록이 있습니다: order={names}"
        print(f"[LLM_EDIT:MULTI_CHAR] {reason}")
        return False, reason
    return True, ""


def _sync_multi_char_payload_for_scene(
    positive: str,
    blocks: dict,
    scene: dict,
) -> str:
    """LLM 장면 수정 결과를 고정 마스크용 [MULTI_CHAR] 조건에 동기화한다."""
    raw_payload = blocks.get("MULTI_CHAR", "")
    if not raw_payload:
        return positive
    try:
        payload = json.loads(raw_payload)
    except Exception as exc:
        print(f"[LLM_EDIT:MULTI_CHAR] 원본 제어 블록 JSON 파싱 실패: {exc}")
        traceback.print_exc()
        raise ValueError(f"MULTI_CHAR JSON 파싱 실패: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("enable") is not True:
        return positive

    valid, reason = validate_multi_char_edit_result(scene, payload)
    if not valid:
        raise ValueError(reason)
    char_blocks = _split_char_blocks(scene.get("scene_char", ""))
    payload["char_inform"] = char_blocks

    setup = str(scene.get("scene_setup") or "").strip()
    if setup:
        old_background = str(payload.get("background_prompt") or "").strip()
        payload["background_prompt"] = setup
        shared = payload.get("shared_tag")
        if not isinstance(shared, dict):
            raise ValueError("MULTI_CHAR.shared_tag가 object가 아닙니다")
        before = shared.get("before_char")
        if not isinstance(before, list):
            raise ValueError("MULTI_CHAR.shared_tag.before_char가 list가 아닙니다")
        replaced = False
        updated_before = []
        for value in before:
            text = str(value or "").strip()
            if old_background and text == old_background:
                updated_before.append(setup)
                replaced = True
            elif text:
                updated_before.append(text)
        if not replaced and setup not in updated_before:
            updated_before.append(setup)
        shared["before_char"] = updated_before

    supplement = str(scene.get("scene_supplement") or "").strip()
    if supplement:
        payload["composition_prompt"] = supplement

    serialized = json.dumps(payload, ensure_ascii=False)
    pattern = re.compile(r"(^\[MULTI_CHAR\]\r?\n).*$", re.MULTILINE)
    updated, count = pattern.subn(lambda match: match.group(1) + serialized, positive)
    if count != 1:
        raise ValueError(f"[MULTI_CHAR] 제어 블록 치환 수가 1이 아닙니다: {count}")
    print(
        f"[LLM_EDIT:MULTI_CHAR] 고정 마스크 장면 조건 동기화 완료: "
        f"order={payload.get('char_name_list')}, "
        f"background={bool(setup)}, composition={bool(supplement)}"
    )
    return updated


def reassemble(positive: str, blocks: dict, triggers: dict, parsed: dict) -> tuple:
    """LLM 결과를 3개 주제 블럭에 주입해 positive 를 재조립.

    반환: (reassembled_positive, scene_dict)
    - 제어 블럭/나머지 내용 블럭/블럭 순서·포맷은 원본 그대로 보존.
    - LLM 응답이 비정상이면 해당 블럭은 원본 유지.
    """
    scene = _coerce_scene_fields(parsed)

    # 접두부 토큰(원본 보존)
    anima_artists = _split_tokens(blocks.get("ANIMA_ARTIST", ""))
    sdxl_artists = _split_tokens(blocks.get("SDXL_ARTIST", ""))
    anima_quality = _split_tokens(blocks.get("ANIMA_QUALITY", ""))
    sdxl_quality = _split_tokens(blocks.get("SDXL_QUALITY", ""))

    setup = scene["scene_setup"]
    char = scene["scene_char"]
    supplement = scene["scene_supplement"]

    # scene 필드가 전부 비면 수정 없음 — 원본 유지
    if not (setup or char or supplement):
        print("[LLM_EDIT] reassemble: scene 필드 전부 비어 원본 유지")
        return positive, scene

    # 트리거 순서를 원본 블럭에서 보존(셋 비순회) — ANIMA/SDXL 각각
    def _ordered_triggers(block_content, trigger_set):
        seen = set()
        out = []
        for tok in _split_tokens(block_content):
            if tok in trigger_set and tok not in seen:
                seen.add(tok)
                out.append(tok)
        return out

    anima_triggers = _ordered_triggers(blocks.get("ANIMA_CONTENT", ""), triggers["anima"])
    sdxl_triggers = _ordered_triggers(blocks.get("SDXL", ""), triggers["sdxl"])
    # 복원 실패 폴백(CHAR_LIST 이름)도 원본에 없을 수 있으니 셋 기반 보강
    for t in triggers["anima"]:
        if t not in anima_triggers:
            anima_triggers.append(t)
    for t in triggers["sdxl"]:
        if t not in sdxl_triggers:
            sdxl_triggers.append(t)

    # ANIMA_CONTENT = 트리거 + 아티스트 + setup + char + supplement
    anima_content = _join_tags(*anima_triggers, *anima_artists, setup, char, supplement)
    # ANIMA_ALL = 트리거 + 아티스트 + 품질 + setup + char + supplement
    anima_all = _join_tags(*anima_triggers, *anima_artists, *anima_quality, setup, char, supplement)
    # SDXL = 트리거 + 아티스트 + 품질 + setup + char (supplement 제외)
    sdxl = _join_tags(*sdxl_triggers, *sdxl_artists, *sdxl_quality, setup, char)

    new_contents = {
        "ANIMA_CONTENT": anima_content,
        "ANIMA_ALL": anima_all,
        "SDXL": sdxl,
    }

    def _repl(m):
        header_line = m.group(1)  # "[ANIMA_CONTENT]\n" 등
        header_name = re.match(r"\[([A-Z_]+)\]", header_line).group(1)
        new_content = new_contents.get(header_name, "")
        if not new_content:
            # 빈 결과면 원본 라인 유지(치환하지 않음)
            return m.group(0)
        return header_line + new_content

    reassembled = _SUBJECT_RE.sub(_repl, positive)
    reassembled = _sync_multi_char_payload_for_scene(reassembled, blocks, scene)
    return reassembled, scene


def _replace_or_insert_block(positive: str, block_name: str, content: str) -> str:
    """단일 라인 V3 제어 블록을 치환하고, 레거시 누락 블록은 제어부에 삽입한다."""
    pattern = re.compile(rf"(^\[{re.escape(block_name)}\]\r?\n).*$", re.MULTILINE)
    updated, count = pattern.subn(lambda match: match.group(1) + content, positive)
    if count == 1:
        return updated
    if count > 1:
        raise ValueError(f"[{block_name}] 제어 블록이 중복되었습니다: {count}")

    insert_at = len(positive)
    for anchor in ("HRF_ACTIVATE", "IMG_W", "END"):
        match = re.search(rf"^\[{anchor}\]\r?$", positive, re.MULTILINE)
        if match:
            insert_at = match.start()
            break
    prefix = positive[:insert_at].rstrip("\r\n")
    suffix = positive[insert_at:].lstrip("\r\n")
    inserted = f"{prefix}\n[{block_name}]\n{content}"
    if suffix:
        inserted += "\n" + suffix
    print(f"[LLM_EDIT:IDENTITY] 레거시 누락 제어 블록 삽입: [{block_name}]")
    return inserted


def rebuild_v3_character_identity(
    positive: str,
    negative: str,
    *,
    bot_name: str,
    bot: dict,
    bot_root: dict,
    tags: dict,
    character_names: list[str],
    scene: dict,
    multi_char_snapshot: dict = None,
) -> tuple[str, str]:
    """선택 캐릭터에 맞춰 V3의 NAME/FACE/LoRA 제어 데이터를 원자적으로 재구성한다."""
    from modes.illust_prompt_builder import IllustPromptBuilder
    from modes.bot_mode import resolve_illust_settings

    names = validate_character_selection(bot, character_names)
    if str(bot.get("name") or "") != str(bot_name or ""):
        raise ValueError(
            f"활성 봇 이름과 봇 데이터가 다릅니다: expected={bot_name!r}, actual={bot.get('name')!r}"
        )

    current_blocks = parse_blocks(positive)
    profile = "group" if len(names) >= 2 else "solo"
    settings = deepcopy(resolve_illust_settings(bot, profile))
    settings["positive_whitelist"] = list((bot_root or {}).get("positive_whitelist", []) or [])
    settings["positive_blacklist"] = list((bot_root or {}).get("positive_blacklist", []) or [])

    try:
        settings["face_id_str"] = float(current_blocks.get("FACE_ID_STR", settings.get("face_id_str", 0.55)))
    except (TypeError, ValueError) as exc:
        print(
            f"[LLM_EDIT:IDENTITY] FACE_ID_STR 파싱 실패: "
            f"value={current_blocks.get('FACE_ID_STR')!r}, error={exc}"
        )
        traceback.print_exc()
        raise ValueError("기존 FACE_ID_STR 값이 숫자가 아닙니다") from exc

    raw_face_lora = current_blocks.get("FACE_LORA_DATA", "")
    if raw_face_lora:
        try:
            face_lora_payload = json.loads(raw_face_lora)
            for item in face_lora_payload.get("list", []) if isinstance(face_lora_payload, dict) else []:
                if isinstance(item, dict) and str(item.get("UPSCALE_SIZE") or "").strip():
                    settings["face_lora_upscale_size"] = str(item["UPSCALE_SIZE"]).strip()
                    break
        except Exception as exc:
            print(f"[LLM_EDIT:IDENTITY] 기존 FACE_LORA_DATA 파싱 실패: {exc}")
            traceback.print_exc()
            raise ValueError(f"기존 FACE_LORA_DATA를 읽지 못했습니다: {exc}") from exc

    scene_data = _coerce_scene_fields(scene)
    builder = IllustPromptBuilder()
    candidate_positive = builder.build_positive_prompt(
        scene_data.get("scene_setup", ""),
        scene_data.get("scene_char", ""),
        scene_data.get("scene_supplement", ""),
        names,
        bot,
        tags or {},
        settings,
        bot_name,
    )
    candidate_negative = builder.build_negative_prompt(tags or {}, settings, names, bot)
    candidate_blocks = parse_blocks(candidate_positive)

    identity_blocks = (
        "CHAR_LIST",
        "CACHE_PATH",
        "FACE_ID_DIR",
        "LORA_ACTIVATE",
        "LORA_DATA",
        "FACE_LORA_ACTIVATE",
        "FACE_LORA_DATA",
        "STYLE_LORA_ACTIVATE",
        "STYLE_LORA_DATA",
        "CHAR_FACE_TAG_INFORM",
    )
    rebuilt = positive
    for block_name in identity_blocks:
        if block_name not in candidate_blocks:
            print(f"[LLM_EDIT:IDENTITY] 후보 제어 블록 누락: [{block_name}]")
            raise ValueError(f"선택 캐릭터의 [{block_name}] 데이터를 만들지 못했습니다")
        rebuilt = _replace_or_insert_block(rebuilt, block_name, candidate_blocks[block_name])

    existing_multi = parse_blocks(rebuilt).get("MULTI_CHAR", "")
    if multi_char_snapshot is not None:
        try:
            payload = json.loads(existing_multi)
        except Exception as exc:
            print(f"[LLM_EDIT:IDENTITY] MULTI_CHAR 파싱 실패: {exc}")
            traceback.print_exc()
            raise ValueError(f"기존 MULTI_CHAR 데이터를 읽지 못했습니다: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("enable") is not True:
            raise ValueError("다인 캐릭터 교체에는 활성 MULTI_CHAR 제어 블록이 필요합니다")
        snapshot_names = [str(name or "").strip() for name in multi_char_snapshot.get("character_order", [])]
        if [name.casefold() for name in snapshot_names] != [name.casefold() for name in names]:
            raise ValueError(
                "재매핑 마스크와 선택 캐릭터 순서가 다릅니다: "
                f"mask={snapshot_names}, selected={names}"
            )
        trigger_data = collect_character_triggers(bot, names)
        payload["char_num"] = len(names)
        payload["char_name_list"] = list(names)
        payload["char_trigger_list"] = [
            list(dict.fromkeys(
                trigger_data["anima_by_char"].get(name, [])
                + trigger_data["shared_anima"]
            ))
            for name in names
        ]
        payload["background_trigger_list"] = list(trigger_data["shared_anima"])
        payload["mask_fingerprint"] = str(multi_char_snapshot.get("mask_fingerprint") or "")
        rebuilt = _replace_or_insert_block(
            rebuilt,
            "MULTI_CHAR",
            json.dumps(payload, ensure_ascii=False),
        )
    elif len(names) >= 2:
        raise ValueError("다인 캐릭터 교체에 필요한 마스크 스냅샷이 없습니다")

    print(
        f"[LLM_EDIT:IDENTITY] V3 캐릭터 제어 데이터 동기화 완료: "
        f"bot={bot_name!r}, profile={profile}, characters={names}"
    )
    return rebuilt, candidate_negative


def validate_v3_character_identity(positive: str, character_names: list[str]) -> None:
    """수정 재생성 직전에 캐릭터 제어 블록이 선택 슬롯과 일치하는지 검증한다."""
    names = [str(name or "").strip() for name in character_names]
    blocks = parse_blocks(positive)
    prompt_names = [
        value.strip() for value in blocks.get("CHAR_LIST", "").split(",") if value.strip()
    ]
    if [name.casefold() for name in prompt_names] != [name.casefold() for name in names]:
        raise ValueError(
            f"CHAR_LIST와 선택 캐릭터가 다릅니다: prompt={prompt_names}, selected={names}"
        )

    json_blocks = (
        "CACHE_PATH",
        "FACE_ID_DIR",
        "LORA_DATA",
        "FACE_LORA_DATA",
        "CHAR_FACE_TAG_INFORM",
    )
    expected = {name.casefold() for name in names}
    for block_name in json_blocks:
        raw = blocks.get(block_name, "")
        if not raw:
            raise ValueError(f"[{block_name}] 제어 블록이 없습니다")
        try:
            payload = json.loads(raw)
        except Exception as exc:
            print(f"[LLM_EDIT:IDENTITY] [{block_name}] JSON 파싱 실패: {exc}")
            traceback.print_exc()
            raise ValueError(f"[{block_name}] JSON이 올바르지 않습니다") from exc
        items = payload.get("list") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError(f"[{block_name}].list가 배열이 아닙니다")
        observed = {
            str(item.get("CHAR") or "").strip().casefold()
            for item in items
            if isinstance(item, dict) and str(item.get("CHAR") or "").strip()
        }
        if not observed.issubset(expected):
            raise ValueError(
                f"[{block_name}]에 선택 밖 캐릭터가 남아 있습니다: "
                f"observed={sorted(observed)}, selected={names}"
            )
        if block_name in ("CACHE_PATH", "FACE_ID_DIR", "CHAR_FACE_TAG_INFORM") and observed != expected:
            raise ValueError(
                f"[{block_name}] 캐릭터 구성이 불완전합니다: "
                f"observed={sorted(observed)}, selected={names}"
            )

    multi = blocks.get("MULTI_CHAR", "")
    if len(names) > 1:
        if not multi:
            print(f"[LLM_EDIT:IDENTITY] 다인 MULTI_CHAR 제어 블록 누락: characters={names}")
            raise ValueError("다인 선택인데 [MULTI_CHAR] 제어 블록이 없습니다")
        payload = json.loads(multi)
        multi_names = [str(name or "").strip() for name in payload.get("char_name_list", [])]
        if [name.casefold() for name in multi_names] != [name.casefold() for name in names]:
            raise ValueError(
                f"MULTI_CHAR와 선택 캐릭터 순서가 다릅니다: multi={multi_names}, selected={names}"
            )


# ─── V1 (ILXL/UPSCALE) 프롬프트 지원 ──────────────────────────
# V1 구조 (prompt_enhance_mode._parse_prompt_sections 와 동일):
#   {prefix}, {char}, {supplement}        ← 상단(헤더 없음). prefix = 품질 태그
#   [ILXL] {setup}, {char}                 ← setup = ILXL 에서 char 제거한 나머지
#   [UPSCALE] {char}                       ← char = 캐릭터+장면(= UPSCALE 내용)
#
# V3 와 달리 트리거/아티스트/품질이 블럭별로 분리되지 않고 char 안에 섞여 있어
# 백엔드 완전 보존은 불가. 대신 prefix(품질)만 보존하고 char/setup/supplement 를
# LLM이 편집한다(시스템 프롬프트로 캐릭터 정체성 유지만 지시).

V1_REQUIRED_HEADERS = ["ILXL", "UPSCALE"]


def detect_v1_format(positive: str) -> bool:
    """V1(ILXL/UPSCALE) 포맷 여부. V3 가 아니면서 ILXL+UPSCALE 헤더가 둘 다 있으면 True."""
    if detect_build_format(positive):
        return False
    for h in V1_REQUIRED_HEADERS:
        if not re.search(rf"^\[{h}\]\n", positive, re.MULTILINE):
            return False
    return True


def detect_moss_format(positive: object) -> bool:
    """MOSS 레이아웃·워크플로우 JSON 문서 여부."""
    from illustration_json import is_moss_prompt
    return is_moss_prompt(positive)


def detect_format(positive: str, provider: str = "") -> str:
    """빌드본 프롬프트 포맷 자동 감지.

    반환: "moss" | "v3" | "v1" | "chansub" | ""(지원 불가)
    - moss: MOSS 레이아웃·컨트롤러 JSON 문서({"moss": ..., "workflow": ...})
    - v3: 삽화 빌드본(ANIMA_CONTENT/ANIMA_ALL/SDXL 등 8개 헤더)
    - v1: ILXL/UPSCALE 스타일(배치/비삽화 백업 V1)
    """
    if detect_moss_format(positive):
        return "moss"
    if (provider or "").strip().lower() == "chansub":
        return "chansub"
    if detect_build_format(positive):
        return "v3"
    if detect_v1_format(positive):
        return "v1"
    return ""


def build_chansub_llm_messages(direction: str, positive: str, negative: str) -> list:
    """챈섭 Comfy POSITIVE/NEGATIVE 편집용 LLM messages를 만든다."""
    system = get_effective_system_prompt_chansub()
    template = get_effective_user_template_chansub()
    user = _substitute_placeholders(template, {
        "direction": direction,
        "positive": positive,
        "negative": negative,
    })
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def reassemble_chansub(original_positive: str, original_negative: str, parsed: dict) -> tuple:
    """LLM 결과에서 완전한 챈섭 POSITIVE/NEGATIVE를 안전하게 꺼낸다."""
    if not isinstance(parsed, dict):
        print("[LLM_EDIT:CHANSUB] 응답이 객체가 아니어서 원본 유지")
        return original_positive, original_negative, {"plan": ""}

    plan = parsed.get("plan", "")
    positive = parsed.get("positive", "")
    negative = parsed.get("negative", "")
    plan = str(plan).strip() if plan is not None else ""
    if not isinstance(positive, str) or not positive.strip():
        print("[LLM_EDIT:CHANSUB] positive가 비었거나 문자열이 아니어서 원본 유지")
        positive = original_positive
    else:
        positive = positive.strip()
    if not isinstance(negative, str):
        print("[LLM_EDIT:CHANSUB] negative가 문자열이 아니어서 원본 유지")
        negative = original_negative
    else:
        negative = negative.strip()
    return positive, negative, {"plan": plan}


def _split_char_blocks(text: str) -> list:
    """| 로 구분된 캐릭터 블럭 분리. 괄호 안의 | 는 무시(prompt_enhance_mode 와 동일)."""
    if not text:
        return []
    blocks = []
    current = []
    paren_depth = 0
    for ch in text:
        if ch == '(':
            paren_depth += 1
            current.append(ch)
        elif ch == ')':
            paren_depth = max(0, paren_depth - 1)
            current.append(ch)
        elif ch == '|' and paren_depth == 0:
            block = ''.join(current).strip()
            if block:
                blocks.append(block)
            current = []
        else:
            current.append(ch)
    block = ''.join(current).strip()
    if block:
        blocks.append(block)
    return blocks


def _v1_extract_section(positive: str, section_name: str) -> str:
    """positive 에서 [SECTION_NAME] 내용 추출. 다음 [SECTION] 또는 끝까지."""
    pattern = rf'\[{section_name}\]\s*(.*?)(?=\n\s*\[|\Z)'
    m = re.search(pattern, positive, re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else ""


def _v1_replace_section_content(text: str, section_name: str, new_content: str) -> str:
    """텍스트에서 [SECTION] 의 내용을 교체. 헤더가 없으면 원본 반환."""
    pattern = rf'(\[{section_name}\]\s*)(.*?)(?=\n\s*\[|\Z)'
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if m:
        return text[:m.start(2)] + new_content + text[m.end(2):]
    return text


def parse_v1_sections(positive: str) -> dict:
    """V1 positive 를 {prefix, char, setup, supplement} 로 파싱.

    - char     = [UPSCALE] 내용
    - setup    = [ILXL] 내용에서 char 블럭 제거한 나머지
    - prefix   = 상단(첫 헤더 이전)에서 char 이전 부분(품질 태그)
    - supplement = 상단에서 char 이후 부분

    char 가 상단에 없으면 prefix/supplement 분리를 포기하고 top 전체를 prefix 로 둬
    데이터가 유실되지 않게 한다.
    """
    result = {"prefix": "", "char": "", "setup": "", "supplement": ""}

    # 1. [UPSCALE] → char
    char = _v1_extract_section(positive, "UPSCALE")
    result["char"] = char
    if not char:
        print("[LLM_EDIT][V1] UPSCALE 비어 있음 — 파싱 불가")
        return result

    # 2. [ILXL]에서 char 제거 → setup
    ilxl = _v1_extract_section(positive, "ILXL")
    if ilxl:
        setup = ilxl
        for block in _split_char_blocks(char):
            b = block.strip().rstrip(',').strip()
            if b:
                setup = setup.replace(b, '')
        setup = re.sub(r',\s*,', ',', setup).strip().strip(',').strip()
        result["setup"] = setup

    # 3. 상단에서 prefix / supplement 분리
    top = re.split(r'\n\s*\[', positive)[0].strip()
    if top:
        char_text = char.strip().rstrip(',').strip()
        idx = top.rfind(char_text) if char_text else -1
        if idx >= 0:
            result["prefix"] = top[:idx].strip().rstrip(',').strip()
            result["supplement"] = top[idx + len(char_text):].strip().lstrip(',').strip()
        else:
            # char 를 상단에서 못 찾으면 top 전체를 prefix 로 보존(데이터 유실 방지)
            print(f"[LLM_EDIT][V1] 상단에서 char 미검출 — top 전체를 prefix 로 보존 "
                  f"(char 앞 {len(char_text)}자)")
            result["prefix"] = top

    return result


def build_v1_llm_messages(direction: str, char: str, setup: str, supplement: str) -> list:
    """V1 용 LLM(비전) 호출 messages 빌드 (ILXL/UPSCALE).

    시스템 프롬프트는 V3 와 동일(get_effective_system_prompt). user 지시는 V1 전용
    템플릿(get_effective_user_template_v1)을 사용하고, 단일 scene(setup/char/supplement)
    을 플레이스홀더로 치환한다.
    """
    system = get_effective_system_prompt()
    template = get_effective_user_template_v1()
    user = _substitute_placeholders(template, {
        "direction": direction,
        "setup": setup,
        "char": char,
        "supplement": supplement,
    })

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def reassemble_v1(positive: str, parsed_v1: dict, parsed: dict) -> tuple:
    """V1 결과를 3개 블럭(상단/ILXL/UPSCALE)에 주입해 positive 재조립.

    반환: (reassembled_positive, scene_dict)
    - parsed_v1: parse_v1_sections() 결과({prefix, char, setup, supplement})
    - parsed: LLM 응답 JSON(원본). 내부에서 _coerce_scene_fields 로 정규화.
    - prefix(품질)는 보존. char/setup/supplement 만 교체.
    - 구조([ILXL]/[UPSCALE] 헤더)가 깨지면 원본 유지.

    두 경로:
    (a) nikke-style — 원본 setup/supplement 가 비어 있음(char=전체 장면). LLM 응답의
        setup/char/supplement 를 하나의 effective 장면으로 병합해 원본 char 를 전역 치환.
        LLM 이 setup/supplement 에 태그를 넣어도 유실되지 않는다.
    (b) 일반 V1 — 원본 setup/supplement 가 비어있지 않음. char는 전역 치환, setup/
        supplement 는 기존 위치(ILXL/top)에서 교체.
    """
    scene = _coerce_scene_fields(parsed)
    setup = scene.get("scene_setup", "")
    char = scene.get("scene_char", "")
    supplement = scene.get("scene_supplement", "")

    # scene 필드 전부 비면 수정 없음 — 원본 유지
    if not (setup or char or supplement):
        print("[LLM_EDIT][V1] reassemble: scene 필드 전부 비어 원본 유지")
        return positive, scene

    orig_char = parsed_v1.get("char", "")
    orig_setup = parsed_v1.get("setup", "")
    orig_supplement = parsed_v1.get("supplement", "")

    result = positive
    new_char = char if char else orig_char

    if not orig_setup and not orig_supplement:
        # (a) nikke-style: setup/char/supplement 병합 → 전체 장면으로 원본 char 치환
        parts = []
        if setup:
            parts.append(setup)
        if new_char:
            parts.append(new_char)
        if supplement:
            parts.append(supplement)
        effective = ", ".join(parts)
        if effective and orig_char and effective != orig_char:
            result = result.replace(orig_char, effective)
    else:
        # (b) 일반 V1: 위치 기반 교체
        # 1) char 전역 치환 (상단/ILXL/UPSCALE 에 동일)
        if new_char and orig_char and new_char != orig_char:
            result = result.replace(orig_char, new_char)

        # 2) setup 교체 — ILXL 내용 + 상단 prefix 안의 기존 setup
        if setup and orig_setup and setup != orig_setup:
            ilxl_content = _v1_extract_section(result, "ILXL")
            if ilxl_content:
                new_ilxl = ilxl_content.replace(orig_setup, setup, 1)
                result = _v1_replace_section_content(result, "ILXL", new_ilxl)
            first_section = re.search(r'\n\s*\[', result)
            if first_section:
                top = result[:first_section.start()]
                rest = result[first_section.start():]
                result = top.replace(orig_setup, setup, 1) + rest

        # 3) supplement 교체 — 상단 char 이후의 기존 supplement
        if supplement and orig_supplement and supplement != orig_supplement:
            first_section = re.search(r'\n\s*\[', result)
            if first_section:
                top = result[:first_section.start()]
                rest = result[first_section.start():]
                result = top.replace(orig_supplement, supplement, 1) + rest

    # 4. 구조 검증 — [ILXL]/[UPSCALE] 헤더가 유지됐는지 확인, 깨지면 원본 유지
    for section in ("ILXL", "UPSCALE"):
        if f"[{section}]" in positive and f"[{section}]" not in result:
            print(f"[LLM_EDIT][V1] reassemble: [{section}] 구조 깨짐 — 원본 유지")
            return positive, scene

    return result, scene


# ─── MOSS 레이아웃 프롬프트 지원 ──────────────────────────────


def parse_moss_document(source: object) -> dict:
    """MOSS 문서(dict 또는 JSON 문자열)를 검증하고 깊은 복사본을 반환한다."""
    from illustration_json import is_moss_document

    candidate = source
    if isinstance(candidate, str):
        try:
            candidate = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise ValueError(f"MOSS 문서 JSON 파싱 실패: {exc}") from exc
    if not is_moss_document(candidate):
        raise ValueError("유효한 MOSS 문서(moss/workflow)가 아닙니다.")
    return deepcopy(candidate)


def _moss_canvas_size(document: dict) -> tuple[int, int]:
    """MOSS 레이아웃과 컨트롤러에서 캔버스 크기(width, height)를 결정한다."""
    moss = document.get("moss") if isinstance(document.get("moss"), dict) else {}
    workflow = document.get("workflow") if isinstance(document.get("workflow"), dict) else {}
    size = moss.get("image_size") if isinstance(moss.get("image_size"), dict) else {}
    try:
        width = int(size.get("width") or workflow.get("width") or 1024)
        height = int(size.get("height") or workflow.get("height") or 1024)
    except (TypeError, ValueError):
        width, height = 1024, 1024
    return max(16, width), max(16, height)


def _moss_character_trigger_cores(document: dict) -> dict[str, set[str]]:
    """MOSS 컨트롤러의 캐릭터별 MOSS LoRA 트리거 코어 집합을 수집한다."""
    workflow = document.get("workflow") if isinstance(document.get("workflow"), dict) else {}
    loras = workflow.get("loras") if isinstance(workflow.get("loras"), dict) else {}
    if str(loras.get("filter") or "").strip() not in {"", "moss"}:
        return {}
    from modes.illust_prompt_builder import IllustPromptBuilder

    cores_by_char: dict[str, set[str]] = {}
    for entry in loras.get("list") or []:
        if not isinstance(entry, dict) or entry.get("BASE") != "moss":
            continue
        if entry.get("enabled", True) is False:
            continue
        char_name = str(entry.get("CHAR") or "").strip().casefold()
        trigger = str(entry.get("trigger") or "").strip()
        try:
            strength = float(entry.get("str", 1.0))
        except (TypeError, ValueError):
            strength = 0.0
        if not char_name or not trigger or not strength:
            continue
        cores = cores_by_char.setdefault(char_name, set())
        for tag in IllustPromptBuilder._split_top_level_tags(trigger):
            core = IllustPromptBuilder._top_level_tag_core(tag)
            if core:
                cores.add(core)
    return cores_by_char


def _strip_leading_triggers(caption: str, trigger_cores: set[str]) -> str:
    """선행 쉼표 구분 LoRA 트리거 토큰만 제거해 자연어/태그 본문을 보존한다."""
    text = str(caption or "").strip()
    if not text or not trigger_cores:
        return text
    from modes.illust_prompt_builder import IllustPromptBuilder

    closing_for = {"(": ")", "[": "]", "{": "}"}
    while text:
        stack = []
        escaped = False
        comma_idx = -1
        for index, char in enumerate(text):
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char in closing_for:
                stack.append(closing_for[char])
                continue
            if stack and char == stack[-1]:
                stack.pop()
                continue
            if char == "," and not stack:
                comma_idx = index
                break
        head = text[:comma_idx].strip() if comma_idx >= 0 else text.strip()
        if IllustPromptBuilder._top_level_tag_core(head) not in trigger_cores:
            break
        if comma_idx < 0:
            return ""
        text = text[comma_idx + 1:].lstrip()
    return text


def _moss_original_items(document: dict) -> list[dict]:
    moss = document.get("moss") if isinstance(document.get("moss"), dict) else {}
    raw_items = moss.get("items")
    if not isinstance(raw_items, list):
        return []
    return [item for item in raw_items if isinstance(item, dict)]


def extract_moss_scene(document: dict, *, include_bbox: bool = False) -> dict:
    """LLM에 전달할 MOSS 장면 JSON을 추출한다(컨트롤러/assets/트리거 제외)."""
    moss = document.get("moss") if isinstance(document.get("moss"), dict) else {}
    summary = moss.get("summary") if isinstance(moss.get("summary"), dict) else {}
    scene: dict = {
        "summary": {"caption": str(summary.get("caption") or "").strip()},
    }
    orig_items = _moss_original_items(document)
    if not orig_items:
        return scene

    width, height = _moss_canvas_size(document)
    if include_bbox:
        scene["image_size"] = {"width": width, "height": height}

    trigger_cores = _moss_character_trigger_cores(document)
    extracted_items = []
    for index, item in enumerate(orig_items):
        label = str(item.get("label") or "character").strip().lower()
        name = str(item.get("name") or "").strip()
        caption = str(item.get("caption") or "").strip()
        if label == "character" and name:
            caption = _strip_leading_triggers(caption, trigger_cores.get(name.casefold(), set()))
        entry: dict = {
            "index": index,
            "label": label,
            "caption": caption,
        }
        if name and label != "text":
            entry["name"] = name
        if label == "text":
            entry["text"] = str(item.get("text") or "").strip()
        if include_bbox and label != "character" and isinstance(item.get("bbox"), (list, tuple)) and len(item["bbox"]) == 4:
            entry["bbox"] = list(item["bbox"])
        extracted_items.append(entry)
    scene["items"] = extracted_items
    return scene


def _moss_edit_contract(document: dict, *, allow_bbox_edit: bool = False) -> str:
    """MOSS 문서 형태(요약 전용/레이아웃 편집 허용 여부)에 맞는 추가 계약을 반환한다."""
    orig_items = _moss_original_items(document)
    if not orig_items:
        return (
            "\n\n## Summary-only MOSS layout\n"
            "This MOSS prompt has no `items` array. Return ONLY `plan` and `summary` "
            "(`{\"plan\": \"...\", \"summary\": {\"caption\": \"...\"}}`); omit `items`."
        )
    if not allow_bbox_edit:
        return ""
    width, height = _moss_canvas_size(document)
    half_w, half_h = width // 2, height // 2
    return (
        "\n\n## Regional layout editing: enabled\n"
        f"Canvas image_size: {{\"width\": {width}, \"height\": {height}}}.\n"
        "Coordinate contract (`abs_centralized`, `yxyx` integer pixels):\n"
        "- The origin `(0, 0)` is the EXACT CENTER of the image.\n"
        "- The y axis grows DOWNWARD; the x axis grows RIGHTWARD.\n"
        f"- `bbox = [y0, x0, y1, x1]` with integers `{-half_h} <= y0 < y1 <= {half_h}` "
        f"and `{-half_w} <= x0 < x1 <= {half_w}`.\n"
        "- Do NOT emit `bbox` on `character` items (MOSS routes characters automatically via attention from "
        "`summary.caption` and each character's `caption`); express character screen position, framing, "
        "and occlusion changes in `summary.caption` and character captions instead.\n"
        "- Move and resize `bbox` on `object` (including manga panel frames) and `text` (speech bubble) "
        "items to match the edited layout, keeping object and text boxes tight around their visible extent.\n"
        "- Return `\"bbox\": [y0, x0, y1, x1]` on EVERY non-removed `object` and `text` item in `items` "
        "(including unchanged `object`/`text` items), and omit `bbox` on `character` items.\n"
        "- If the user's direction calls for adding a distinct positioned prop or object, you may "
        "append a new item without `index`: `{\"label\": \"object\", \"name\": \"short role\", "
        "\"caption\": \"...\", \"bbox\": [y0, x0, y1, x1]}`. Do NOT add or remove `character` items.\n"
        "- Describe the actual layout/bbox changes in `plan` using the selected response language."
    )


def build_moss_llm_messages(
    direction: str,
    document: dict,
    *,
    allow_bbox_edit: bool = False,
) -> list:
    """MOSS 레이아웃 편집용 LLM(비전) messages를 구성한다."""
    orig_items = _moss_original_items(document)
    bbox_enabled = bool(allow_bbox_edit and orig_items)
    system = get_effective_system_prompt_moss()
    if bbox_enabled:
        system += (
            " For this request, editing scope also includes MOSS bounding-box coordinates and "
            "optional new object items. Return revised integer bboxes as specified below."
        )
    template = get_effective_user_template_moss()
    scene = extract_moss_scene(document, include_bbox=bbox_enabled)
    user = _substitute_placeholders(template, {
        "direction": direction,
        "moss_scene": json.dumps(scene, ensure_ascii=False, indent=2),
    })
    user += _moss_edit_contract(document, allow_bbox_edit=bbox_enabled)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _extract_moss_summary_caption(parsed: object) -> str:
    if not isinstance(parsed, dict):
        return ""
    summary = parsed.get("summary")
    if isinstance(summary, dict):
        caption = summary.get("caption")
        return caption.strip() if isinstance(caption, str) else ""
    if isinstance(summary, str):
        return summary.strip()
    caption = parsed.get("summary_caption")
    return caption.strip() if isinstance(caption, str) else ""


def _parse_moss_item_index(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("MOSS 항목 index가 bool입니다")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise ValueError(f"MOSS 항목 index가 정수가 아닙니다: {value!r}")


def validate_moss_edit_result(
    parsed: object,
    document: dict,
    *,
    allow_bbox_edit: bool = False,
) -> tuple[bool, str]:
    """MOSS 편집 LLM 응답 JSON의 구조와 항목 무결성을 검증한다."""
    if not isinstance(parsed, dict):
        return False, "MOSS 편집 응답이 JSON 객체가 아닙니다"
    summary_caption = _extract_moss_summary_caption(parsed)
    if not summary_caption:
        return False, "MOSS 편집 응답의 summary.caption이 비어 있습니다"

    orig_items = _moss_original_items(document)
    if not orig_items:
        return True, ""

    returned_items = parsed.get("items")
    if not isinstance(returned_items, list):
        return False, "MOSS 편집 응답에 items 배열이 없습니다"

    seen_indices: set[int] = set()
    for pos, entry in enumerate(returned_items):
        if not isinstance(entry, dict):
            return False, f"MOSS items[{pos}]가 JSON 객체가 아닙니다"
        try:
            idx = _parse_moss_item_index(entry.get("index"))
        except ValueError as exc:
            return False, str(exc)
        if idx is None:
            label = str(entry.get("label") or "").strip().lower()
            if label == "character":
                return False, "MOSS 장면 편집에서는 새 캐릭터 항목을 추가할 수 없습니다"
            continue
        if not 0 <= idx < len(orig_items):
            return False, f"MOSS 항목 index가 범위를 벗어났습니다: {idx}"
        if idx in seen_indices:
            return False, f"MOSS 항목 index가 중복되었습니다: {idx}"
        seen_indices.add(idx)

        orig = orig_items[idx]
        orig_label = str(orig.get("label") or "character").strip().lower()
        remove = entry.get("remove") is True
        if remove:
            if orig_label == "character":
                return False, f"캐릭터 항목(index={idx})은 제거할 수 없습니다"
            continue
        caption = entry.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            return False, f"MOSS 항목(index={idx})의 caption이 비어 있습니다"
        if orig_label == "text" and "text" in entry and not isinstance(entry.get("text"), str):
            return False, f"MOSS 텍스트 항목(index={idx})의 text가 문자열이 아닙니다"

    missing = [i for i in range(len(orig_items)) if i not in seen_indices]
    if missing:
        return False, f"MOSS 편집 응답에서 기존 항목 index가 누락되었습니다: {missing}"
    return True, ""


def reassemble_moss(
    document: dict,
    parsed: dict,
    *,
    allow_bbox_edit: bool = False,
    word_rules_fn=None,
) -> tuple[dict, dict, str, bool]:
    """LLM 편집 결과를 MOSS 문서에 반영하고 컨트롤러·assets·LoRA 트리거를 보존한다.

    반환: (updated_document, {"plan": plan_text}, bbox_error_text, layout_changed)
    """
    from modes.moss_prompt_builder import (
        MOSS_BBOX_COORD_SPACE,
        MOSS_BBOX_FORMAT,
        add_character_lora_triggers,
        clamp_centered_bbox,
        resync_dialogue_meta,
    )

    valid, reason = validate_moss_edit_result(
        parsed, document, allow_bbox_edit=allow_bbox_edit
    )
    if not valid:
        raise ValueError(reason)

    updated = deepcopy(document)
    moss = updated.setdefault("moss", {})
    summary = moss.get("summary")
    summary_out = deepcopy(summary) if isinstance(summary, dict) else {}
    summary_out["caption"] = _extract_moss_summary_caption(parsed)

    plan_raw = parsed.get("plan", "")
    plan_text = str(plan_raw).strip() if plan_raw is not None else ""

    orig_items = _moss_original_items(document)
    bbox_errors: list[str] = []
    layout_changed = False
    kept_indices: list[int] = []

    if orig_items:
        width, height = _moss_canvas_size(document)
        returned_items = parsed.get("items") or []
        by_index: dict[int, dict] = {}
        new_entries: list[dict] = []
        for entry in returned_items:
            idx = _parse_moss_item_index(entry.get("index"))
            if idx is None:
                new_entries.append(entry)
            else:
                by_index[idx] = entry

        rebuilt_items: list[dict] = []
        for idx, orig in enumerate(orig_items):
            entry = by_index[idx]
            orig_label = str(orig.get("label") or "character").strip().lower()
            if entry.get("remove") is True and orig_label in ("object", "text"):
                layout_changed = True
                continue
            kept_indices.append(idx)

            item_out = deepcopy(orig)
            item_out["label"] = orig_label
            item_out["caption"] = str(entry.get("caption") or "").strip()

            if orig_label == "object":
                new_name = entry.get("name")
                if isinstance(new_name, str) and new_name.strip():
                    item_out["name"] = new_name.strip()
            elif orig_label == "text":
                if isinstance(entry.get("text"), str):
                    item_out["text"] = entry["text"].strip()

            if allow_bbox_edit:
                if orig_label == "character":
                    item_out.pop("bbox", None)
                else:
                    raw_bbox = entry.get("bbox")
                    clamped = clamp_centered_bbox(raw_bbox, width, height) if raw_bbox is not None else None
                    if clamped is not None:
                        if list(item_out.get("bbox") or []) != clamped:
                            layout_changed = True
                        item_out["bbox"] = clamped
                    else:
                        label_desc = str(orig.get("name") or f"{orig_label} {idx + 1}")
                        bbox_errors.append(f"{label_desc}: 유효한 bbox가 없어 기존 영역을 유지했습니다")
                        print(
                            f"[LLM_EDIT:MOSS] bbox 검증 실패, 기존 좌표 유지: "
                            f"index={idx}, label={label_desc!r}, bbox={raw_bbox!r}"
                        )
            rebuilt_items.append(item_out)

        if allow_bbox_edit:
            for pos, entry in enumerate(new_entries):
                new_label = str(entry.get("label") or "").strip().lower()
                new_caption = str(entry.get("caption") or "").strip()
                if new_label != "object" or not new_caption:
                    continue
                raw_bbox = entry.get("bbox")
                clamped = clamp_centered_bbox(raw_bbox, width, height) if raw_bbox is not None else None
                if clamped is None:
                    new_name = str(entry.get("name") or f"object +{pos + 1}").strip()
                    bbox_errors.append(f"{new_name}: 새 오브젝트의 bbox가 올바르지 않아 추가하지 않았습니다")
                    print(
                        f"[LLM_EDIT:MOSS] 새 오브젝트 bbox 검증 실패, 생략: "
                        f"name={new_name!r}, bbox={raw_bbox!r}"
                    )
                    continue
                new_item: dict = {"label": "object", "caption": new_caption, "bbox": clamped}
                new_name = str(entry.get("name") or "").strip()
                if new_name:
                    new_item["name"] = new_name
                rebuilt_items.append(new_item)
                layout_changed = True

        if rebuilt_items:
            updated_moss: dict = {
                "summary": summary_out,
                "items": rebuilt_items,
                "bbox_coord_space": MOSS_BBOX_COORD_SPACE,
                "bbox_format": MOSS_BBOX_FORMAT,
                "image_size": {"width": width, "height": height},
            }
        else:
            updated_moss = {"summary": summary_out}
    else:
        updated_moss = {"summary": summary_out}

    if callable(word_rules_fn):
        char_count = sum(
            1 for item in (updated_moss.get("items") or [])
            if isinstance(item, dict) and str(item.get("label") or "").lower() == "character"
        )
        updated_moss = word_rules_fn(updated_moss, char_count or None)

    workflow = updated.get("workflow") if isinstance(updated.get("workflow"), dict) else {}
    add_character_lora_triggers(updated_moss, workflow.get("loras") or {})
    if workflow.get("dialogue_meta"):
        workflow["dialogue_meta"] = resync_dialogue_meta(
            workflow["dialogue_meta"], updated_moss, kept_indices, *_moss_canvas_size(document))
    updated["moss"] = updated_moss
    return updated, {"plan": plan_text}, "; ".join(bbox_errors), layout_changed

