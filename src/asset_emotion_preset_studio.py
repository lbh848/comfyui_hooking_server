"""AI Emotion Preset Studio: strictly scoped expression/composition preset generation,
real ComfyUI test rendering, AI vision inspection/refinement, side-by-side human review,
and atomic commit into user-defined preset groups.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import copy
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import re
import shutil
import threading
import time
import uuid
from urllib.parse import urlencode

from aiohttp import web
from PIL import Image

from app_paths import SOURCE_DIR, data_root
from asset_character_maker import (
    MAX_UPLOAD_IMAGE_BYTES,
    UPLOAD_IMAGE_FORMATS,
    generation_job,
)
from json_store import write_json_atomic
from llm_settings import LLM_SP, LLM_SP_SLOTS
from modes import autocomplete_service, llm_prompt_edit, llm_service, tag_classifier
from modes.asset_mode import AUTOMATCH_DEFAULT_OUTFIT_DIR, EMOTION_PRESET_STUDIO_DIR, AssetMode, character_output_labels
from modes.chain_preset_mode import ChainPresetMode
from preset_catalog import normalize_preset_name
from preset_groups import get_preset_group, normalize_preset_group_name
from settings_presets import SettingsPresets

STUDIO_SESSION_RE = re.compile(r"^studio-[0-9a-f]{16}$")
MAX_UPLOAD_BATCH_IMAGES = 40
MAX_UPLOAD_BATCH_BYTES = 120 * 1024 * 1024
MAX_REFERENCE_IMAGE_NAMES = 300
MAX_REFERENCE_IMAGE_NAME_LEN = 160
MAX_AUTO_REFINE_ROUNDS = 3
PROMPT_TEMPLATE_DIR = Path(SOURCE_DIR) / "prompts" / "emotion_preset_studio"
STUDIO_LLM_TASK_KEY = "emotion_preset_studio"
ACTIVE_ITEM_STATUSES = frozenset({"drafting", "generating", "inspecting", "refining"})
# Settings a running job keeps reading; changing them midway would mix two configurations.
RUN_LOCKED_SETTINGS = (
    "character", "style_preset_id", "model_family", "studio_mode", "user_prompt", "auto_refine_rounds",
)
PENDING_MESSAGE_PUBLIC_KEYS = ("id", "kind", "item_id", "instruction", "record_note", "created_at", "paused")

BLOCKED_TOP_CATEGORIES = frozenset({
    "캐릭터",
    "작가",
    "아티스트",
    "창작자",
    "작품",
    "시리즈",
    "저작권",
    "의상",
    "패션",
    "복장",
    "코스프레",
    "장신구",
    "장식",
    "배경",
    "메타",
})

ALLOWED_DYNAMIC_EXPRESSION_TAGS = frozenset({
    "closed eyes",
    "half-closed eyes",
    "wide-eyed",
    "wide eyed",
    "wide eyes",
    "narrowed eyes",
    "empty eyes",
    "hollow eyes",
    "teary eyes",
    "crying",
    "crying with eyes open",
    "one eye closed",
    "winking",
    "wink",
    "squinting",
    "rolling eyes",
    "crazy eyes",
    "jitome",
    "shaded face",
    "blush",
    "heavy blush",
    "light blush",
    "full-face blush",
    "nose blush",
    "sweat",
    "sweatdrop",
    "flying sweatdrops",
    "tears",
    "streaming tears",
    "teardrop",
    "open mouth",
    "closed mouth",
    "parted lips",
    "frown",
    "frowning",
    "smile",
    "light smile",
    "gentle smile",
    "sad smile",
    "nervous smile",
    "forced smile",
    "evil smile",
    "bright smile",
    "awkward smile",
    "wry smile",
    "grin",
    "evil grin",
    "smirk",
    "pout",
    "scowl",
    "grimace",
    "clenched teeth",
    "gritted teeth",
    "wavy mouth",
    "dot mouth",
    "triangle mouth",
    "cat mouth",
    ":3",
    ":d",
    ":o",
    ":p",
    "x_x",
    ">_<",
    "trembling",
    "vein",
    "anger vein",
    "glare",
    "glaring",
    "death glare",
    "staring",
    "blank stare",
    "looking at viewer",
    "looking away",
    "looking down",
    "looking up",
    "looking back",
    "looking to the side",
    "looking ahead",
    "averting eyes",
    "sideways glance",
    "upturned gaze",
    "raised eyebrow",
    "raised eyebrows",
    "furrowed brow",
    "v-shaped eyebrows",
    "thick eyebrows furrowed",
    "worried eyebrows",
    "sparkling eyes",
    "dilated pupils",
    "constricted pupils",
    "heart",
    "hearts",
    "anger",
    "sigh",
    "screaming",
    "shouting",
    "laughing",
    "giggling",
    "sobbing",
    "panting",
    "yawning",
    "sleeping",
    "sleepy",
    "dazed",
    "drowsy",
    "flustered",
    "embarrassed",
    "surprised",
    "shocked",
    "scared",
    "nervous",
    "anxious",
    "relieved",
    "confused",
    "thinking",
    "curious",
    "smug",
    "proud",
    "jealous",
    "annoyed",
    "angry",
    "sad",
    "depressed",
    "disgusted",
    "contemptuous",
    "bored",
    "exhausted",
    "gloom (expression)",
    "gloomy",
    "panicking",
    "panic",
    "lovestruck",
    "shy",
    "blushing",
    "nosebleed",
    "eyebrows hidden by hair",
})

_EYE_COLOR_WORDS = (
    r"blue|red|green|yellow|purple|violet|pink|brown|black|white|grey|gray|orange|"
    r"aqua|cyan|teal|amber|gold|golden|silver|hazel|emerald|crimson|scarlet|turquoise|lavender|magenta"
)
_HAIR_COLOR_WORDS = (
    _EYE_COLOR_WORDS
    + r"|blonde|blond|brunette|auburn|chestnut|platinum|indigo|dark|light|pastel|multicolored|two-tone|streaked|gradient|split-color|ginger|copper"
)

_ANIMA_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("artist/style", re.compile(r"^(?:artist:|by\s+|style\s*:|score_|source_|rating:)", re.I)),
    ("quality/meta", re.compile(
        r"\b(?:masterpiece|best quality|amazing quality|very aesthetic|highres|absurdres|"
        r"lowres|worst quality|bad quality|normal quality|newest|oldest|recent|early|"
        r"photorealistic|watercolor \(medium\)|oil painting|cel shading|anime screencap|sketch|lineart|monochrome)\b",
        re.I,
    )),
    ("count/gender", re.compile(
        r"\b(?:[1-6]\+?(?:girl|boy|other)s?|solo|multiple girls|multiple boys|male focus|female focus|androgynous)\b",
        re.I,
    )),
    ("hair", re.compile(
        r"(?:\bhair\b|\btwintails?\b|\bponytail\b|\bbraid(?:s|ed)?\b|\bbob cut\b|\bahoge\b|\bbangs\b|"
        r"\bsidelocks?\b|\bhair bun\b|\bdouble bun\b|\bhime cut\b|\bpixie cut\b|\bmullet\b|\bdrill(?:s)?\b|"
        r"\bhairpin\b|\bhairband\b|\bhair ornament\b|\bhair ribbon\b|\bhairclip\b|\bcurly hair\b|"
        r"\bwavy hair\b|\bstraight hair\b|\blong hair\b|\bshort hair\b|\bmedium hair\b|\bmessy hair\b|"
        rf"\b(?:{_HAIR_COLOR_WORDS})\s+hair\b)",
        re.I,
    )),
    ("fixed eye trait", re.compile(
        rf"\b(?:(?:{_EYE_COLOR_WORDS})\s+eyes?|heterochromia|multicolored eyes|gradient eyes|"
        r"tareme|tsurime|sanpaku|sanpaku eyes|colored sclera|black sclera|ringed eyes|slit pupils|"
        r"vertical pupils|star-shaped pupils|cross-shaped pupils|animal pupils|long eyelashes)\b",
        re.I,
    )),
    ("body/species/marks", re.compile(
        r"\b(?:flat chest|large breasts|medium breasts|small breasts|huge breasts|gigantic breasts|"
        r"petite|muscular|abs|chubby|curvy|slim|tall|short stature|"
        r"dark skin|pale skin|tan|tanned|tanlines|blue skin|green skin|purple skin|"
        r"cat ears|fox ears|wolf ears|dog ears|bunny ears|rabbit ears|horse ears|cow ears|"
        r"elf ears|pointy ears|animal ears|kemonomimi|tail|cat tail|fox tail|wolf tail|demon tail|"
        r"wings|angel wings|demon wings|horns?|demon horns?|halo|fangs?|pointed ears|"
        r"freckles|mole|beauty mark|scar|scars|tattoo|glasses|sunglasses|round eyewear|eyepatch|blindfold)\b",
        re.I,
    )),
    ("outfit/accessory", re.compile(
        r"\b(?:shirt|t-shirt|blouse|jacket|coat|hoodie|sweater|cardigan|vest|blazer|uniform|"
        r"school uniform|sailor uniform|serafuku|dress|sundress|skirt|pleated skirt|miniskirt|"
        r"pants|jeans|shorts|trousers|stockings|thighhighs|pantyhose|socks|kneehighs|shoes|boots|"
        r"sneakers|heels|sandals|slippers|hat|cap|beret|witch hat|bonnet|headband|headpiece|crown|tiara|"
        r"scarf|tie|necktie|bowtie|ribbon|choker|necklace|pendant|earrings?|bracelet|ring|gloves|"
        r"fingerless gloves|mittens|apron|maid|swimsuit|bikini|lingerie|underwear|bra|panties|"
        r"kimono|yukata|haori|hakama|hanfu|qipao|cheongsam|armor|pauldrons|gauntlets|cape|cloak|robe|"
        r"suit|tuxedo|belt|collar|corset|hood|sleeves?|sleeveless|detached sleeves|garter|suspenders|"
        r"jewelry|brooch|hair bow|wristband)\b",
        re.I,
    )),
    ("background/location", re.compile(
        r"(?:\bbackground\b|\boutdoors?\b|\bindoors?\b|\bbedroom\b|\bclassroom\b|\bkitchen\b|"
        r"\bbathroom\b|\bliving room\b|\boffice\b|\bhallway\b|\brooftop\b|\bstreet\b|\bcity(?:scape)?\b|"
        r"\bforest\b|\bbeach\b|\bocean\b|\bpark\b|\bgarden\b|\btemple\b|\bchurch\b|\bcafe\b|\bnight sky\b|"
        r"\bsky\b|\bclouds?\b|\bsunset\b|\bsunrise\b|\bstars?\b|\bmoon\b|\brain\b|\bsnow\b|\bwindow\b)",
        re.I,
    )),
)

_MOSS_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hair", re.compile(
        rf"\b(?:(?:{_HAIR_COLOR_WORDS})\s+hair|(?:long|short|medium|shoulder-length|curly|wavy|straight|messy|braided|flowing|spiky)\s+hair|"
        r"twintails?|ponytail|braids?|bob cut|ahoge|bangs|sidelocks?|hair bun|hime cut|hairpin|hairband|hair ornament|hair ribbon)\b",
        re.I,
    )),
    ("fixed eye trait", re.compile(
        rf"\b(?:(?:{_EYE_COLOR_WORDS})\s+eyes?|heterochromia|multicolored eyes|tareme|tsurime|sanpaku|colored sclera|slit pupils)\b",
        re.I,
    )),
    ("body/species/marks", re.compile(
        r"\b(?:dark skin|pale skin|tanned skin|tanlines|freckles|beauty mark|scars?|tattoos?|"
        r"cat ears|fox ears|wolf ears|dog ears|bunny ears|rabbit ears|elf ears|pointed ears|animal ears|"
        r"tail|wings|horns|halo|large breasts|flat chest|small breasts|muscular|petite|"
        r"glasses|sunglasses|eyepatch|blindfold)\b",
        re.I,
    )),
    ("outfit/accessory", re.compile(
        r"\b(?:wearing\s+(?:a|an|the\s+)?(?:[a-z-]+\s+){0,2}(?:outfit|clothes|clothing|garment|attire|costume|uniform|dress|skirt|shirt|jacket|coat|hoodie|sweater|blouse|pants|shorts|stockings|socks|shoes|boots|hat|glasses|sunglasses|eyepatch|blindfold|apron|swimsuit|bikini|lingerie|underwear|bra|panties|kimono|armor|cape|cloak|robe|tuxedo|corset)|"
        r"shirt|t-shirt|blouse|jacket|coat|hoodie|sweater|cardigan|vest|blazer|"
        r"uniform|dress|skirt|pants|jeans|shorts|trousers|stockings|thighhighs|pantyhose|socks|shoes|boots|sneakers|high heels|stiletto heels|heeled shoes|"
        r"hat|beret|crown|tiara|scarf|necktie|bowtie|choker|necklace|earrings?|bracelet|gloves|apron|swimsuit|bikini|"
        r"lingerie|underwear|bra|panties|kimono|yukata|hanfu|qipao|armor|cape|cloak|robe|tuxedo|corset)\b",
        re.I,
    )),
    ("style/background", re.compile(
        r"\b(?:white background|simple background|solid background|transparent background|watercolor|oil painting|"
        r"cel shading|masterpiece|best quality|outdoors|indoors|in a bedroom|in a classroom|cityscape|in the forest|on the beach)\b",
        re.I,
    )),
)

_PRESET_FILENAME_BAD_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_PREFIX_CLEAN_RE = re.compile(r"^\d+[\s._-]+")

_TAG_INDEX_LOCK = threading.Lock()
_TAG_INDEX_LOADED = False
_TAG_TOP_CATEGORIES: dict[str, str] = {}
_TAG_KNOWN_SET: set[str] = set()

_SIDE_PARTNER_DIRECTIVE_RE = re.compile(
    r"(?:남성|남자|모브|대머리|파트너|상대방|\bmale\b|\bman\b|\bboy\b|\bbald\b|\bmob\b|\bfaceless\b|\bpartner\b|\b1boy\b|\bhetero\b)",
    re.I,
)
_SIDE_PARTNER_STAGING_TAGS = frozenset({
    "1boy",
    "faceless male",
    "faceless",
    "faceless man",
    "bald",
    "bald male",
    "bald man",
    "nude male",
    "naked male",
    "male nudity",
    "male partner",
    "hetero",
    "pov",
    "pov hands",
    "off-screen partner",
})
_TRAILING_IMG_EXT_RE = re.compile(r"(?:\.(?:png|jpe?g|webp|avif|gif|bmp))+$", re.I)
_DYNAMIC_NSFW_FLUID_RE = re.compile(
    r"^(?:cum(?:\s+(?:on|in|from)\s+[a-z ]+)?|cumdrip|facial|saliva(?:\s+trail)?|drooling|"
    r"paizuri|breast press|between breasts|breast grab|penis in mouth|fellatio|oral|"
    r"cowgirl position|reverse cowgirl|doggystyle|missionary|sex(?:\s+from\s+behind)?|"
    r"ahegao|orgasm|after sex|straddling|all fours|spread legs|kneeling|lying|on back|"
    r"bent over|panting|heavy breathing|nude|topless|clothes lift|clothing aside)$",
    re.I,
)
_DYNAMIC_POSE_GESTURE_RE = re.compile(
    r"^(?:open hand|open hands|clenched fist|raised fist|raised arm|raised arms|arm at side|arms at sides|"
    r"other arm down|arm down|arms down|hands up|arms up|hand up|arms crossed|arms behind back|arms akimbo|"
    r"hand on (?:own )?(?:hip|hips|cheek|cheeks|chin|chest|mouth|neck|face|breast|breasts|thigh|thighs|waist|stomach|shoulder|head|another's hip)|"
    r"hands on (?:own )?(?:hips|cheeks|chin|chest|mouth|neck|face|breasts|thighs|waist|stomach|shoulders|head)|"
    r"hand to (?:mouth|cheek|chest|chin|face)|hand over (?:mouth|chest|face|eyes)|"
    r"finger(?:s|tip)? (?:to|on|near|against) (?:mouth|lips|chin|cheek|face)|spread fingers|"
    r"leaning (?:forward|back|side|to the side)|contrapposto|upper body focus|face focus|"
    r"question mark|shy smile|nervous smile|small frown|gentle frown|droopy eyes|pleading|tired|excited|nervous)$",
    re.I,
)
_STUDIO_PREFIX_WARM_TTL_SEC = 240.0
_STUDIO_PREFIX_WARM_UNTIL: dict[str, float] = {}
_STUDIO_PREFIX_WARMING: dict[str, asyncio.Event] = {}


STUDIO_MODES = ("reference", "prompt")


def _normalize_studio_mode(value) -> str:
    raw = str(value or "").strip().lower()
    return "prompt" if raw == "prompt" else "reference"


def _user_prompt_hash(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]


def _normalize_user_notes(raw, limit: int = 8) -> list[str]:
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for entry in items:
        if not isinstance(entry, str):
            continue
        text = re.sub(r"\s+", " ", entry).strip()[:240]
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out[-limit:] if limit > 0 else out


def _normalize_reference_image_names(raw, limit: int = MAX_REFERENCE_IMAGE_NAMES) -> list[str]:
    if isinstance(raw, str):
        items = raw.splitlines()
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for entry in items:
        if not isinstance(entry, str):
            continue
        basename = Path(entry.replace("\\", "/")).name
        stem = _TRAILING_IMG_EXT_RE.sub("", basename)
        cleaned = re.sub(r"\s+", " ", stem).strip()[:MAX_REFERENCE_IMAGE_NAME_LEN]
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if limit > 0 and len(out) >= limit:
            break
    return out


def _merge_slot_user_notes(existing, new_note: str, limit: int = 6) -> list[str]:
    notes = _normalize_user_notes(existing, limit=limit * 2)
    cleaned = re.sub(r"\s+", " ", str(new_note or "")).strip()[:240]
    if cleaned:
        notes = [n for n in notes if n.casefold() != cleaned.casefold()]
        notes.append(cleaned)
    return notes[-limit:] if limit > 0 else notes


_GENERIC_REDO_INSTRUCTION_RE = re.compile(
    r"^(?:"
    r"별로(?:임|야|예요|에요|네|다|같아|인듯)?|"
    r"다시(?:\s*(?:해\s*줘|해줘|생성|그려\s*줘|그려줘|뽑아\s*줘|뽑아줘|만들어\s*줘|만들어줘|시도))?|"
    r"재생성(?:\s*(?:해\s*줘|해줘))?|"
    r"이상(?:함|해|하네|하다|해요|한데)?|"
    r"구(?:림|려|리네|리다|려요)|"
    r"마음에\s*안\s*(?:듦|들어|드네|든다|들어요)|"
    r"맘에\s*안\s*(?:듦|들어|드네|든다|들어요)|"
    r"안\s*(?:예쁨|예뻐|어울림|어울려|맞음|맞아|좋음|좋아)|"
    r"그닥|노노|패스|"
    r"retry|redo|regenerate|regen|bad|nope|nah|again|try\s+again|not\s+good|ugly|meh"
    r")$",
    re.I,
)
_LOWER_BODY_OUTFIT_RE = re.compile(
    r"\b(?:trousers|pants|jeans|skirt|miniskirt|dress|shorts|stockings|thighhighs|"
    r"boots|shoes|sneakers|heels|ankle|greatcoat|waist\s+belt|legs)\b",
    re.I,
)
_EYE_OCCLUSION_RE = re.compile(
    r"\b(?:sunglasses|tinted\s+lenses|dark\s+lenses|aviator(?:-style)?\s+sunglasses|"
    r"shades|blindfold|eyepatch|eye\s+patch|goggles|visor|eyes\s+hidden\s+by\s+hair|"
    r"covered\s+eyes|bandaged\s+eyes|opaque\s+glasses|reflective\s+glasses)\b",
    re.I,
)
_MOUTH_OCCLUSION_RE = re.compile(
    r"\b(?:face\s+mask|surgical\s+mask|gas\s+mask|mouth\s+mask|respirator|"
    r"bandana\s+over\s+mouth|full-face\s+helmet|masked\s+face)\b",
    re.I,
)


def _is_generic_redo_instruction(text: str) -> bool:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    cleaned = cleaned.rstrip("!?.~…").strip()
    if not cleaned or len(cleaned) > 24:
        return False
    return bool(_GENERIC_REDO_INSTRUCTION_RE.match(cleaned))


def _unique_regex_hits(pattern: re.Pattern[str], text: str, limit: int = 4) -> list[str]:
    seen: set[str] = set()
    hits: list[str] = []
    for match in pattern.finditer(text):
        phrase = re.sub(r"\s+", " ", match.group(0)).strip()
        key = phrase.casefold()
        if not phrase or key in seen:
            continue
        seen.add(key)
        hits.append(phrase)
        if len(hits) >= limit:
            break
    return hits


def _extract_test_rig_context(
    server,
    session: dict,
    char_ctx: dict | None,
    template: dict | None = None,
) -> dict:
    width = 0
    height = 0
    snapref_active = False
    snapref_strength = 0.0
    snapref_fidelity = 0.0
    if isinstance(template, dict):
        pj = template.get("prompt_json") if isinstance(template.get("prompt_json"), dict) else {}
        wf = pj.get("workflow") if isinstance(pj.get("workflow"), dict) else {}
        if wf:
            try:
                width = int(wf.get("width") or 0)
                height = int(wf.get("height") or 0)
            except (TypeError, ValueError):
                width = height = 0
            ref = wf.get("reference")
            if isinstance(ref, dict):
                snapref_active = bool(ref.get("activate"))
                try:
                    snapref_strength = float(ref.get("strength") or 0.0)
                except (TypeError, ValueError):
                    snapref_strength = 0.0
                try:
                    snapref_fidelity = float(ref.get("fidelity") or 0.0)
                except (TypeError, ValueError):
                    snapref_fidelity = 0.0
        if width <= 0 or height <= 0:
            try:
                width = int(template.get("img_w") or 0)
                height = int(template.get("img_h") or 0)
            except (TypeError, ValueError):
                width = height = 0
        if not snapref_active:
            if template.get("snapref_enabled"):
                snapref_active = True
            else:
                fields = pj.get("fields") if isinstance(pj.get("fields"), dict) else {}
                snapref_cfg = fields.get("SNAPREF") if isinstance(fields.get("SNAPREF"), dict) else {}
                snapref_active = bool(snapref_cfg.get("enabled"))

    if width <= 0 or height <= 0:
        style_id = str((session or {}).get("style_preset_id") or "").strip()
        config_file = getattr(server, "CONFIG_FILE", None)
        if style_id and config_file:
            try:
                from asset_style_presets import AssetStylePresets
                presets = AssetStylePresets(config_file).read().get("presets") or []
                style = next((p for p in presets if p.get("id") == style_id), None)
                sv = ((style or {}).get("settings") or {}).get("values") or {}
                width = int(sv.get("img_w") or 0)
                height = int(sv.get("img_h") or 0)
            except Exception:
                pass

    vals = (char_ctx or {}).get("values") if isinstance((char_ctx or {}).get("values"), dict) else {}
    if not snapref_active and vals.get("snapref_enabled"):
        if vals.get("snapref_images") or vals.get("snapref_face_images"):
            snapref_active = True
    if snapref_strength <= 0.0:
        try:
            snapref_strength = float(vals.get("snapref_strength") or 0.0)
        except (TypeError, ValueError):
            snapref_strength = 0.0
    if snapref_fidelity <= 0.0:
        try:
            snapref_fidelity = float(vals.get("snapref_fidelity") or 0.0)
        except (TypeError, ValueError):
            snapref_fidelity = 0.0

    text_parts: list[str] = []
    for key in ("raw_appearance_tags", "raw_outfit_tags"):
        raw_val = vals.get(key)
        if isinstance(raw_val, list):
            text_parts.extend(str(entry) for entry in raw_val if entry)
        elif isinstance(raw_val, str) and raw_val:
            text_parts.append(raw_val)
    for key in ("face_tags", "eye_tags", "natural_language"):
        raw_val = vals.get(key)
        if isinstance(raw_val, str) and raw_val:
            text_parts.append(raw_val)
    char_text = ", ".join(text_parts)

    is_tall_sprite = width > 0 and height > 0 and (height / width) >= 1.4
    has_lower_body_outfit = bool(_LOWER_BODY_OUTFIT_RE.search(char_text))
    fixed_sprite_framing = bool(is_tall_sprite and (snapref_active or has_lower_body_outfit))
    eye_occlusions = _unique_regex_hits(_EYE_OCCLUSION_RE, char_text, limit=4)
    mouth_occlusions = _unique_regex_hits(_MOUTH_OCCLUSION_RE, char_text, limit=4)
    return {
        "width": width,
        "height": height,
        "snapref_active": snapref_active,
        "snapref_strength": snapref_strength,
        "snapref_fidelity": snapref_fidelity,
        "fixed_sprite_framing": fixed_sprite_framing,
        "eye_occlusions": eye_occlusions,
        "mouth_occlusions": mouth_occlusions,
    }


def _format_test_rig_context(rig: dict | None) -> str:
    if not isinstance(rig, dict):
        return ""
    notes: list[str] = []
    eye_occlusions = rig.get("eye_occlusions") or []
    if eye_occlusions:
        joined = ", ".join(eye_occlusions)
        notes.append(
            f"- Fixed eye-occluding test character gear detected ({joined}). "
            "NEVER mention or describe this gear in the saved preset output. "
            "Keep transferable eye/gaze wording for general characters AND pair it with bold visible non-eye cues "
            "(brow angle, mouth/jaw shape, head tilt, hand gesture, torso lean, blush/tears/sweat/anger vein/shadow). "
            "During INSPECT_AND_REFINE, NEVER penalize or deduct score because the test character's fixed eyewear/occlusion hides pupils, irises, or eye-rolling; "
            "judge emotional readability via visible proxies (brows above frames, mouth, jaw, head tilt, hands, posture, and emotion effects)."
        )
    mouth_occlusions = rig.get("mouth_occlusions") or []
    if mouth_occlusions:
        joined = ", ".join(mouth_occlusions)
        notes.append(
            f"- Fixed mouth-occluding test character gear detected ({joined}). "
            "NEVER mention or describe this gear in the saved preset output. "
            "Keep transferable mouth wording for general characters AND pair it with bold visible non-mouth cues "
            "(eyes, brows, head tilt, shoulders, hand gestures, blush/sweat/vein/shadow). "
            "During INSPECT_AND_REFINE, NEVER penalize or deduct score because the test character's fixed gear hides lips or mouth shape."
        )
    if not notes:
        return ""
    return (
        "## TEST RENDER RIG CONSTRAINTS (READ-ONLY CONTEXT — NEVER MENTION THESE IN PRESET OUTPUT)\n"
        + "\n".join(notes)
    )


def _item_prompt_parts(item: dict, model_family: str) -> list[str]:
    """Return the prompt content rendered for an item, or an empty list when nothing is drafted yet."""
    text = str(item.get("text") or "").strip()
    if model_family == "moss":
        return [text] if text else []
    parts = [str(t).strip() for t in (item.get("tags") or []) if isinstance(t, str) and str(t).strip()]
    if text:
        parts.append(text)
    return parts


def _format_item_prompt(source: dict, model_family: str) -> str:
    """Format an item or history snapshot as a single prompt string for display and LLM context."""
    if model_family == "moss":
        return str(source.get("text") or "").strip()
    return ", ".join(_item_prompt_parts(source, "anima"))


def _recent_failed_attempts_for_item(item: dict, model_family: str, limit: int = 2) -> list[dict]:
    results: list[dict] = []
    for hist in reversed(item.get("history") or []):
        rev = hist.get("ai_review")
        if not isinstance(rev, dict):
            continue
        if rev.get("verdict") != "refine" and rev.get("user_instruction_satisfied") is not False and rev.get("anatomy_ok") is not False:
            continue
        snap = hist.get("prompt_snapshot") or {}
        prompt_str = _format_item_prompt(snap, model_family)
        if not prompt_str:
            continue
        results.append({
            "prompt": prompt_str,
            "summary": str(rev.get("summary") or "").strip(),
            "issues": [str(x).strip() for x in (rev.get("issues") or []) if isinstance(x, str) and x.strip()],
        })
        if len(results) >= limit:
            break
    results.reverse()
    return results


def _item_prompt_snapshot(source: dict) -> dict:
    """Normalize the prompt fields of an item or a stored history snapshot for storage and comparison."""
    return {
        "tags": list(source.get("tags") or []),
        "text": str(source.get("text") or ""),
        "framing": str(source.get("framing") or ""),
    }


def _reset_active_item_statuses(session: dict) -> None:
    for item in session.get("items") or []:
        if item.get("status") in ACTIVE_ITEM_STATUSES:
            item["status"] = "ready" if item.get("history") else "draft"


def _release_pending_messages(session: dict) -> None:
    """Messages left behind by a run, including the one being applied, wait for an explicit resume."""
    for message in session.get("pending_messages") or []:
        message["paused"] = True
        message.pop("applying", None)


def _history_quality_key(hist: dict) -> tuple[int, int, int, int, int]:
    rev = hist.get("ai_review") if isinstance(hist.get("ai_review"), dict) else {}
    return (
        int(bool(rev.get("anatomy_ok", True))),
        int(rev.get("verdict") == "pass"),
        int(bool(rev.get("user_instruction_satisfied", True))),
        int(rev.get("score", 0)),
        int(hist.get("round", 0)),
    )


def _best_history_attempt_summary(
    item: dict | None,
    history_ids: list[str],
    model_family: str,
) -> dict | None:
    if not isinstance(item, dict) or not history_ids:
        return None
    id_set = set(history_ids)
    candidates = [
        hist for hist in (item.get("history") or [])
        if hist.get("id") in id_set and isinstance(hist.get("ai_review"), dict)
    ]
    if not candidates:
        return None
    best = max(candidates, key=_history_quality_key)
    rev = best.get("ai_review") or {}
    snap = best.get("prompt_snapshot") or {}
    prompt_str = _format_item_prompt(snap, model_family)
    return {
        "prompt": prompt_str,
        "score": int(rev.get("score", 0)),
        "satisfied": bool(rev.get("user_instruction_satisfied", True)),
        "summary": str(rev.get("summary") or "").strip(),
        "issues": [str(x).strip() for x in (rev.get("issues") or []) if isinstance(x, str) and x.strip()],
        "round": int(best.get("round", 0)),
        "quality_key": _history_quality_key(best),
    }


def _directive_allows_side_partner(user_prompt: str) -> bool:
    return bool(user_prompt and _SIDE_PARTNER_DIRECTIVE_RE.search(user_prompt))


def _shared_name_prefix(values: list[str], *, spaces_last: bool = False) -> str:
    """Return the filename prefix shared by every value, cut after its last separator.

    With spaces_last a space only counts when there is no "_" or "-", so that multi-word
    emotions such as "crazy smile" and "crazy laugh" stay whole.
    """
    if len(values) < 2:
        return ""
    shared = values[0]
    for current in values[1:]:
        limit = min(len(shared), len(current))
        j = 0
        while j < limit and shared[j] == current[j]:
            j += 1
        shared = shared[:j]
        if not shared:
            break
    symbol_cut = max(shared.rfind("_"), shared.rfind("-")) + 1
    space_cut = max((i + 1 for i, ch in enumerate(shared) if ch.isspace()), default=0)
    cut = symbol_cut if spaces_last and symbol_cut else max(symbol_cut, space_cut)
    return shared[:cut] if cut >= 4 else ""


def _has_filename_name(item: dict) -> bool:
    """Whether the item still carries the name derived from its uploaded file."""
    original = item.get("original_image")
    if not isinstance(original, dict) or not original.get("name"):
        return False
    _, base = _clean_label_from_filename(original["name"], set())
    return re.fullmatch(rf"{re.escape(base)}(?:_\d+)?", item["name"]) is not None


def _emotion_names(session: dict) -> tuple[list[str], dict[str, str]]:
    """Return the omitted filename prefixes and the emotion name shown and saved for each item.

    A name that was already saved stays fixed until the slot itself is renamed. Otherwise only names
    still derived from an uploaded file lose the prefix they share. An item keeps its full name when
    the short one could not name a folder or would share one with another item.
    """
    items = session.get("items") or []
    saved_prefix = session.get("saved_name_prefix") or ""
    names = {item["id"]: _saved_emotion_name(item) or item["name"] for item in items}
    full_names = {
        item["id"]: item["name"] for item in items if not _saved_emotion_name(item) and _has_filename_name(item)
    }
    others = {iid: name for iid, name in full_names.items() if not saved_prefix or not name.startswith(saved_prefix)}
    other_prefix = _shared_name_prefix(list(others.values()), spaces_last=True)
    stripped = {
        iid: name[len(other_prefix if iid in others else saved_prefix):].strip() for iid, name in full_names.items()
    }
    names.update(stripped)
    while stripped:
        used = [_folder_key(name) for name in names.values()]
        rejected = [
            iid for iid, name in stripped.items()
            if name != full_names[iid]
            and (not any(ch.isalnum() for ch in name) or used.count(_folder_key(name)) > 1)
        ]
        if not rejected:
            break
        for iid in rejected:
            names[iid] = full_names[iid]
            del stripped[iid]
    prefixes = [
        prefix for prefix in dict.fromkeys((saved_prefix, other_prefix))
        if prefix and any(names[item["id"]] != item["name"] and item["name"].startswith(prefix) for item in items)
    ]
    return prefixes, names


def _saved_emotion_name(item: dict) -> str:
    """Return the name this slot was last saved under, unless the slot was renamed since."""
    saved = item.get("saved_name") or {}
    return saved["emotion_name"] if saved.get("slot_name") == item["name"] else ""


def _folder_key(name: str) -> str:
    # Windows folders ignore case and trailing dots.
    return AssetMode._safe_dirname(name).rstrip(". ").casefold()


def _reserved_slot_names(session: dict, exclude_id: str = "") -> set[str]:
    """Names a new or renamed slot must avoid, including short names that were already saved."""
    items = [item for item in session.get("items") or [] if item["id"] != exclude_id]
    return {item["name"] for item in items} | {name for item in items if (name := _saved_emotion_name(item))}


def _custom_label(item: dict) -> str:
    """Return the display label when someone set one, not when it merely repeats the slot or file name."""
    label = str(item.get("label") or "").strip()
    original = item.get("original_image")
    if isinstance(original, dict) and original.get("name"):
        if label == _clean_label_from_filename(original["name"], set())[0]:
            return ""
    return label if label != item["name"] else ""


def _preset_save_name(prefix: str, emotion_name: str) -> str:
    """Join the save prefix and the emotion name, separating them when the prefix does not."""
    prefix = prefix.lstrip()
    if prefix and not re.search(r"[\s_\-./\\]$", prefix):
        prefix += "_"
    return normalize_preset_name(f"{prefix}{emotion_name}")


def _extract_clean_pose_hints(items: list[dict]) -> dict[str, str]:
    """Strip repeated image extensions and common filename prefix to expose pose/emotion keywords."""
    cleaned: dict[str, str] = {}
    for item in items or []:
        iid = str(item.get("id") or "")
        if not iid:
            continue
        raw = str(item.get("label") or item.get("name") or "").strip()
        base = _TRAILING_IMG_EXT_RE.sub("", raw).strip() or str(item.get("name") or "").strip()
        cleaned[iid] = base
    values = list(cleaned.values())
    prefix = _shared_name_prefix(values)
    if not prefix or any(not val[len(prefix):].strip() for val in values):
        return cleaned
    return {iid: val[len(prefix):].strip() for iid, val in cleaned.items()}


def _is_studio_prefix_warm(prefix_key: str) -> bool:
    if not prefix_key:
        return False
    expires_at = _STUDIO_PREFIX_WARM_UNTIL.get(prefix_key, 0.0)
    if expires_at > time.monotonic():
        return True
    _STUDIO_PREFIX_WARM_UNTIL.pop(prefix_key, None)
    return False


def _mark_studio_prefix_warm(prefix_key: str) -> None:
    if prefix_key:
        _STUDIO_PREFIX_WARM_UNTIL[prefix_key] = time.monotonic() + _STUDIO_PREFIX_WARM_TTL_SEC


@asynccontextmanager
async def _studio_prefix_warm_guard(prefix_key: str):
    """Serialize cold-start calls sharing the same system prefix so followers hit warm KV cache."""
    if not prefix_key or _is_studio_prefix_warm(prefix_key):
        yield
        return
    while prefix_key in _STUDIO_PREFIX_WARMING and not _is_studio_prefix_warm(prefix_key):
        await _STUDIO_PREFIX_WARMING[prefix_key].wait()
    if _is_studio_prefix_warm(prefix_key):
        yield
        return
    event = asyncio.Event()
    _STUDIO_PREFIX_WARMING[prefix_key] = event
    try:
        yield
    finally:
        if _STUDIO_PREFIX_WARMING.get(prefix_key) is event:
            _STUDIO_PREFIX_WARMING.pop(prefix_key, None)
            event.set()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_autocomplete_dir() -> Path:
    data_dir = Path(data_root(SOURCE_DIR)) / "auto_complete"
    if data_dir.is_dir() and any(data_dir.glob("*.csv")):
        return data_dir
    return Path(SOURCE_DIR) / "auto_complete"


def _ensure_tag_indexes() -> tuple[set[str], dict[str, str]]:
    global _TAG_INDEX_LOADED, _TAG_TOP_CATEGORIES, _TAG_KNOWN_SET
    if _TAG_INDEX_LOADED:
        return _TAG_KNOWN_SET, _TAG_TOP_CATEGORIES
    with _TAG_INDEX_LOCK:
        if _TAG_INDEX_LOADED:
            return _TAG_KNOWN_SET, _TAG_TOP_CATEGORIES
        directory = _resolve_autocomplete_dir()
        known: set[str] = set()
        top_cats: dict[str, str] = {}
        if directory.is_dir():
            try:
                autocomplete_service.load_all_csv(directory)
            except Exception:
                pass
            if not tag_classifier._loaded:
                old_dir = tag_classifier.AUTOCOMPLETE_DIR
                tag_classifier.AUTOCOMPLETE_DIR = str(directory)
                try:
                    tag_classifier._load()
                finally:
                    tag_classifier.AUTOCOMPLETE_DIR = old_dir
            csv_files = sorted(
                (p for p in directory.glob("*.csv") if "for_anima" not in p.name.lower()),
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
            for csv_path in csv_files:
                try:
                    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
                        reader = csv.reader(handle)
                        for row in reader:
                            if not row:
                                continue
                            name = row[0].strip().lower().replace("_", " ").replace("\ufeff", "")
                            if not name:
                                continue
                            known.add(name)
                            if len(row) >= 4 and name not in top_cats:
                                desc = row[3].strip()
                                match = re.match(r"\[([^\]]+)\]", desc)
                                if match:
                                    top_cats[name] = match.group(1).split(">")[0].strip()
                except OSError:
                    continue
        _TAG_KNOWN_SET = known
        _TAG_TOP_CATEGORIES = top_cats
        _TAG_INDEX_LOADED = True
        return _TAG_KNOWN_SET, _TAG_TOP_CATEGORIES


def _strip_weight_wrapper(tag: str) -> str:
    cleaned = tag.strip().lower().replace("_", " ")
    match = re.match(r"^[\(\[{]+[\d.]*:?\s*(.+?)\s*(?::[\d.+-]+)?[\)\]}]+$", cleaned)
    if match:
        cleaned = match.group(1).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _character_forbidden_tokens(character_context: dict | None) -> set[str]:
    if not isinstance(character_context, dict):
        return set()
    blocked: set[str] = set()
    char_name = str(character_context.get("character") or "").strip()
    if char_name:
        blocked.add(_strip_weight_wrapper(char_name))
    values = character_context.get("values") if isinstance(character_context.get("values"), dict) else {}
    for key in ("raw_appearance_tags", "raw_outfit_tags", "raw_character_negative_tags"):
        raw_list = values.get(key) or []
        if isinstance(raw_list, list):
            for entry in raw_list:
                if not isinstance(entry, str):
                    continue
                for part in entry.split(","):
                    norm = _strip_weight_wrapper(part)
                    if norm and norm not in ALLOWED_DYNAMIC_EXPRESSION_TAGS:
                        blocked.add(norm)
    for key in ("face_tags", "eye_tags"):
        raw_text = values.get(key)
        if isinstance(raw_text, str):
            for part in raw_text.split(","):
                norm = _strip_weight_wrapper(part)
                if norm and norm not in ALLOWED_DYNAMIC_EXPRESSION_TAGS:
                    blocked.add(norm)
    return blocked


def sanitize_expression_tags(
    tags: list[str],
    character_context: dict | None = None,
    *,
    user_prompt: str = "",
) -> tuple[list[str], list[str], list[str]]:
    """Filter strictly to transferable expression/composition tags.

    Returns (kept_tags, stripped_reasons, warnings).
    """
    _, top_cats = _ensure_tag_indexes()
    char_blocked = _character_forbidden_tokens(character_context)
    allow_partner = _directive_allows_side_partner(user_prompt)
    kept: list[str] = []
    seen: set[str] = set()
    stripped: list[str] = []
    warnings: list[str] = []

    raw_items: list[str] = []
    for entry in tags or []:
        if not isinstance(entry, str):
            continue
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                raw_items.append(cleaned)

    for raw in raw_items:
        norm = _strip_weight_wrapper(raw)
        if not norm:
            continue
        if norm in seen:
            continue
        if norm in char_blocked:
            stripped.append(f"{raw} (캐릭터 고정 태그 중복)")
            continue
        is_dynamic_allowed = (
            norm in ALLOWED_DYNAMIC_EXPRESSION_TAGS
            or bool(_DYNAMIC_NSFW_FLUID_RE.match(norm))
            or bool(_DYNAMIC_POSE_GESTURE_RE.match(norm))
            or (allow_partner and norm in _SIDE_PARTNER_STAGING_TAGS)
        )
        if not is_dynamic_allowed:
            top_cat = top_cats.get(norm, "")
            if top_cat in BLOCKED_TOP_CATEGORIES:
                stripped.append(f"{raw} ({top_cat})")
                continue
            cls_group, cls_sub, _ = tag_classifier._classify_tag(norm)
            if cls_group in ("외모/신체", "복장"):
                stripped.append(f"{raw} ({cls_group}:{cls_sub or '고정'})")
                continue
            blocked_label = ""
            for label, pattern in _ANIMA_BLOCK_PATTERNS:
                if pattern.search(norm):
                    blocked_label = label
                    break
            if blocked_label:
                stripped.append(f"{raw} ({blocked_label})")
                continue
        seen.add(norm)
        kept.append(raw.replace("_", " ").strip() if ":" not in raw else raw.strip())

    if stripped:
        warnings.insert(0, "자동 제외됨: " + ", ".join(stripped[:12]) + (" …" if len(stripped) > 12 else ""))
    return kept, stripped, warnings


def detect_forbidden_moss_appearance(
    text: str,
    character_context: dict | None = None,
    *,
    user_prompt: str = "",
) -> list[str]:
    """Detect leaked appearance/outfit/identity/style/background mentions in MOSS prose."""
    del user_prompt  # kept for unified sanitizer contract with sanitize_expression_tags
    if not isinstance(text, str) or not text.strip():
        return []
    hits: list[str] = []
    lowered = text.casefold()
    char_name = str((character_context or {}).get("character") or "").strip()
    if char_name and len(char_name) >= 2 and char_name.casefold() in lowered:
        hits.append(f"캐릭터명({char_name})")
    for label, pattern in _MOSS_BLOCK_PATTERNS:
        for match in pattern.finditer(text):
            phrase = match.group(0).strip()
            if phrase:
                hits.append(f"{phrase} ({label})")
    deduped = list(dict.fromkeys(hits))
    return deduped


def _candidate_expression_tags(hints: list[str], limit: int = 36) -> list[str]:
    _ensure_tag_indexes()
    if not autocomplete_service._loaded:
        return []
    collected: list[str] = []
    seen: set[str] = set()
    search_terms = [*(hints or []), "smile", "angry", "sad", "blush", "surprised", "looking", "upper body", "close-up"]
    for term in search_terms[:10]:
        q = str(term or "").strip()
        if not q or len(q) < 2:
            continue
        try:
            matches = autocomplete_service.search_tags(q, 8)
        except Exception:
            matches = []
        for row in matches:
            tag = str(row.get("tag") or row.get("name") or "").replace("_", " ").strip()
            if not tag or tag in seen:
                continue
            kept, stripped, _ = sanitize_expression_tags([tag])
            if kept and not stripped:
                seen.add(tag)
                collected.append(tag)
                if len(collected) >= limit:
                    return collected
    return collected


def _load_prompt_template(filename: str) -> str:
    return (PROMPT_TEMPLATE_DIR / filename).read_text(encoding="utf-8")


def _session_anima_candidates(session: dict, limit: int = 48) -> list[str]:
    if session.get("model_family", "anima") != "anima":
        return []
    hints: list[str] = []
    user_prompt = str(session.get("user_prompt") or "").strip()
    if user_prompt:
        hints.extend(sorted(set(re.findall(r"[A-Za-z가-힣]+", user_prompt)))[:8])
    labels = sorted({
        str(it.get("label") or it.get("name") or "").strip()
        for it in (session.get("items") or [])
        if it.get("label") or it.get("name")
    })
    hints.extend(labels[:12])
    if _normalize_studio_mode(session.get("studio_mode")) == "prompt":
        ref_names = _normalize_reference_image_names(session.get("reference_image_names") or [])[:40]
        ref_tokens = sorted({
            tok
            for name in ref_names
            for tok in re.findall(r"[A-Za-z가-힣]{2,}", name)
        })
        hints.extend(ref_tokens[:12])
    return sorted(_candidate_expression_tags(hints, limit=limit))


def _build_session_system_prompt(
    session: dict,
    *,
    anima_candidates: list[str] | None = None,
    test_rig_context: dict | None = None,
) -> tuple[str, str]:
    """Return byte-identical (system_content, prefix_cache_key) shared across all modes in a session."""
    model_family = session.get("model_family", "anima")
    base = _load_prompt_template(
        "studio_shared_moss.txt" if model_family == "moss" else "studio_shared_anima.txt"
    ).strip()
    user_prompt = str(session.get("user_prompt") or "").strip()
    directives_block = (
        user_prompt
        if user_prompt
        else "(None — match each reference image's expression, pose, gesture, and framing faithfully.)"
    )
    sections = [
        base,
        "## SESSION CONTEXT (STATIC FOR ALL SLOTS IN THIS RUN)\n"
        f"Set name: {session.get('name') or 'Emotion Set'}\n"
        f"Target main character (context only — NEVER mention this name or their appearance/outfit): {session.get('character') or '(unspecified)'}\n"
        f"Model mode: {'MOSS (English natural language)' if model_family == 'moss' else 'Anima (Danbooru tags + concise English natural language)'}",
        "## MANDATORY SESSION USER DIRECTIVES (HIGHEST PRIORITY — APPLIES TO DRAFT, INSPECT, AND REFINE)\n"
        f"{directives_block}",
    ]
    rig_block = _format_test_rig_context(test_rig_context)
    if rig_block:
        sections.append(rig_block)
    if model_family == "anima" and anima_candidates:
        sections.append(
            "## VERIFIED DANBOORU EXPRESSION/COMPOSITION CANDIDATE TAGS (REFERENCE VOCABULARY)\n"
            + ", ".join(anima_candidates)
        )
    system_content = "\n\n".join(sections)
    prefix_key = hashlib.sha256(system_content.encode("utf-8")).hexdigest()[:24]
    return system_content, prefix_key


def _clean_label_from_filename(filename: str, existing_names: set[str]) -> tuple[str, str]:
    stem = Path(str(filename or "emotion")).name
    while True:
        suffix = Path(stem).suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".avif"} and len(stem) > len(suffix):
            stem = stem[: -len(suffix)]
        else:
            break
    stem = _PREFIX_CLEAN_RE.sub("", stem)
    stem = _PRESET_FILENAME_BAD_RE.sub("_", stem).strip(" ._") or "emotion"
    label = stem
    candidate = normalize_preset_name(stem)
    if not candidate:
        candidate = "emotion"
    base = candidate
    index = 2
    while candidate.casefold() in {n.casefold() for n in existing_names}:
        candidate = f"{base}_{index}"
        index += 1
    return label, candidate


def _extract_tags_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if isinstance(v, str) and str(v).strip()]
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def _parse_draft_json(raw: str, model_family: str) -> tuple[dict | None, str]:
    try:
        data = llm_prompt_edit.parse_llm_json(raw)
    except Exception as exc:
        return None, f"JSON 파싱 실패: {exc}"
    if not isinstance(data, dict):
        return None, "응답은 JSON 객체여야 합니다."
    items = data.get("items")
    if not isinstance(items, list) or not items:
        return None, "items 배열이 비어 있습니다."
    parsed_items = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            return None, f"items[{index}] 형식이 올바르지 않습니다."
        name = str(item.get("name") or item.get("label") or f"emotion_{index}").strip()
        label = str(item.get("label") or name).strip()
        intent = str(item.get("intent") or "").strip()
        framing = str(item.get("framing") or "").strip()
        if model_family == "moss":
            text = str(item.get("text") or "").strip()
            if not text:
                return None, f"items[{index}].text 가 비어 있습니다."
            parsed_items.append({
                "id": str(item.get("id") or "").strip(),
                "name": name,
                "label": label,
                "intent": intent,
                "text": text,
                "framing": framing,
            })
        else:
            tags = _extract_tags_list(item.get("tags"))
            text = str(item.get("text") or "").strip()
            if not tags and not text:
                return None, f"items[{index}].tags / text 가 모두 비어 있습니다."
            parsed_items.append({
                "id": str(item.get("id") or "").strip(),
                "name": name,
                "label": label,
                "intent": intent,
                "tags": tags,
                "text": text,
                "framing": framing,
            })
    raw_drop_notes = data.get("drop_conflicting_notes")
    drop_conflicting_notes = (
        [str(x).strip() for x in raw_drop_notes if isinstance(x, str) and str(x).strip()]
        if isinstance(raw_drop_notes, list)
        else []
    )
    return {
        "assistant_message": str(data.get("assistant_message") or "").strip(),
        "drop_conflicting_notes": drop_conflicting_notes,
        "items": parsed_items,
    }, ""


def _parse_inspect_json(raw: str, model_family: str, *, has_user_instructions: bool = True) -> tuple[dict | None, str]:
    try:
        data = llm_prompt_edit.parse_llm_json(raw)
    except Exception as exc:
        return None, f"JSON 파싱 실패: {exc}"
    if not isinstance(data, dict):
        return None, "응답은 JSON 객체여야 합니다."
    verdict = str(data.get("verdict") or "").strip().lower()
    if verdict not in {"pass", "refine"}:
        return None, "verdict는 pass 또는 refine 이어야 합니다."
    try:
        score = max(1, min(10, int(round(float(data.get("score", 5))))))
    except (TypeError, ValueError):
        score = 5
    anatomy_check = str(data.get("anatomy_check") or "").strip()
    raw_anatomy_ok = data.get("anatomy_ok")
    if isinstance(raw_anatomy_ok, bool):
        anatomy_ok = raw_anatomy_ok
    elif isinstance(raw_anatomy_ok, str):
        anatomy_ok = raw_anatomy_ok.strip().lower() not in {"false", "no", "0", "n"}
    elif raw_anatomy_ok is None:
        anatomy_ok = True
    else:
        anatomy_ok = bool(raw_anatomy_ok)
    if not anatomy_ok:
        verdict = "refine"
        score = min(score, 4)
    raw_satisfied = data.get("user_instruction_satisfied")
    if isinstance(raw_satisfied, bool):
        user_instruction_satisfied = raw_satisfied
    elif isinstance(raw_satisfied, str):
        user_instruction_satisfied = raw_satisfied.strip().lower() not in {"false", "no", "0", "n"}
    elif raw_satisfied is None:
        user_instruction_satisfied = True
    else:
        user_instruction_satisfied = bool(raw_satisfied)
    if not has_user_instructions:
        user_instruction_satisfied = True
    elif not user_instruction_satisfied:
        verdict = "refine"
        score = min(score, 5)
    issues = [str(x).strip() for x in (data.get("issues") or []) if isinstance(x, str) and x.strip()]
    summary = str(data.get("review_summary") or "").strip()
    framing = str(data.get("revised_framing") or "").strip()
    if model_family == "moss":
        revised_text = str(data.get("revised_text") or "").strip()
        if verdict == "refine" and not revised_text:
            return None, "refine 판정 시 revised_text가 필요합니다."
        return {
            "verdict": verdict,
            "score": score,
            "anatomy_ok": anatomy_ok,
            "anatomy_check": anatomy_check,
            "user_instruction_satisfied": user_instruction_satisfied,
            "review_summary": summary,
            "issues": issues,
            "revised_text": revised_text,
            "revised_framing": framing,
        }, ""
    revised_tags = _extract_tags_list(data.get("revised_tags"))
    revised_text = str(data.get("revised_text") or "").strip()
    if verdict == "refine" and not revised_tags and not revised_text:
        return None, "refine 판정 시 revised_tags 또는 revised_text가 필요합니다."
    return {
        "verdict": verdict,
        "score": score,
        "anatomy_ok": anatomy_ok,
        "anatomy_check": anatomy_check,
        "user_instruction_satisfied": user_instruction_satisfied,
        "review_summary": summary,
        "issues": issues,
        "revised_tags": revised_tags,
        "revised_text": revised_text,
        "revised_framing": framing,
    }, ""


class EmotionPresetStudioStore:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or EMOTION_PRESET_STUDIO_DIR)
        self.index_path = self.root / "sessions_index.json"
        self.lock = threading.RLock()
        self.active_runs: dict[str, dict] = {}

    def _validate_session_id(self, session_id: str) -> str:
        sid = str(session_id or "").strip()
        if not STUDIO_SESSION_RE.match(sid):
            raise ValueError("유효하지 않은 작업실 세션 ID입니다.")
        return sid

    def _session_dir(self, session_id: str) -> Path:
        return self.root / self._validate_session_id(session_id)

    def _session_file(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "session.json"

    def _originals_dir(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "originals"

    def _read_index(self) -> list[dict]:
        if not self.index_path.is_file():
            return []
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8-sig"))
            return raw.get("sessions", []) if isinstance(raw, dict) and isinstance(raw.get("sessions"), list) else []
        except (OSError, ValueError):
            return []

    def _write_index(self, entries: list[dict]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.index_path, {"version": 1, "sessions": entries})

    def _read_raw_session(self, session_id: str) -> dict:
        path = self._session_file(session_id)
        if not path.is_file():
            raise ValueError("선택한 작업실 세션을 찾을 수 없습니다.")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("세션 파일 형식을 확인하세요.")
        if data.get("id") not in self.active_runs:
            # No run in this process owns the session (finished, stopped, or the server restarted).
            run_state = data.get("run_state")
            if isinstance(run_state, dict) and run_state.get("running"):
                run_state.update(running=False, cancel_requested=False, stage="", current_item_id="")
            _reset_active_item_statuses(data)
            _release_pending_messages(data)
        return data

    def _save_raw_session(self, session: dict) -> dict:
        session["updated_at"] = _now_iso()
        session["revision"] = int(session.get("revision") or 0) + 1
        sid = self._validate_session_id(session["id"])
        write_json_atomic(self._session_file(sid), session)
        entries = self._read_index()
        summary = self._summary(session)
        updated = [summary if entry.get("id") == sid else entry for entry in entries]
        if not any(entry.get("id") == sid for entry in updated):
            updated.insert(0, summary)
        self._write_index(updated)
        return session

    @staticmethod
    def _summary(session: dict) -> dict:
        items = session.get("items") or []
        return {
            "id": session["id"],
            "name": session.get("name", ""),
            "group_name": session.get("group_name", ""),
            "character": session.get("character", ""),
            "model_family": session.get("model_family", "anima"),
            "studio_mode": _normalize_studio_mode(session.get("studio_mode")),
            "item_count": len(items),
            "approved_count": sum(1 for item in items if item.get("approval") == "approved"),
            "updated_at": session.get("updated_at", ""),
            "running": bool((session.get("run_state") or {}).get("running")),
        }

    @staticmethod
    def _image_url(session_id: str, kind: str, item_id: str, version: str = "") -> str:
        params = {"session_id": session_id, "kind": kind, "id": item_id}
        if version:
            params["v"] = version
        return f"/api/asset/asset/emotion-preset-studio/image?{urlencode(params)}"

    def _public_session(self, session: dict) -> dict:
        sid = session["id"]
        result = copy.deepcopy(session)
        run_state = result.setdefault("run_state", {"running": False, "cancel_requested": False, "stage": "", "current_item_id": "", "completed": 0, "total": 0, "error": ""})
        active_run = self.active_runs.get(sid)
        if active_run is not None:
            active_ids = active_run.get("active_item_ids") or set()
            run_state["active_item_ids"] = sorted(str(x) for x in active_ids if x)
        else:
            if run_state.get("running"):
                run_state["running"] = False
                run_state["stage"] = ""
            run_state["active_item_ids"] = []
        name_prefixes, emotion_names = _emotion_names(session)
        result["common_name_prefix"] = ", ".join(name_prefixes)
        public_items = []
        for item in result.get("items") or []:
            orig = item.get("original_image")
            if isinstance(orig, dict) and orig.get("id"):
                orig = {
                    "id": orig["id"],
                    "name": orig.get("name", ""),
                    "url": self._image_url(sid, "original", orig["id"]),
                }
            else:
                orig = None
            pub_history = []
            for hist in item.get("history") or []:
                pub_history.append({
                    "id": hist["id"],
                    "created_at": hist.get("created_at", ""),
                    "round": hist.get("round", 0),
                    "kind": hist.get("kind", "initial"),
                    "prompt_snapshot": copy.deepcopy(hist.get("prompt_snapshot") or {}),
                    "ai_review": copy.deepcopy(hist.get("ai_review")),
                    "image_url": self._image_url(sid, "history", hist["id"], hist.get("created_at", "")),
                })
            public_items.append({
                "id": item["id"],
                "name": item.get("name", ""),
                "emotion_name": emotion_names[item["id"]],
                "label": item.get("label", ""),
                "custom_label": _custom_label(item),
                "intent": item.get("intent", ""),
                "source_kind": item.get("source_kind", "text"),
                "original_image": orig,
                "tags": list(item.get("tags") or []),
                "text": str(item.get("text") or ""),
                "framing": str(item.get("framing") or ""),
                "user_notes": _normalize_user_notes(item.get("user_notes") or [], limit=8),
                "drafted_user_prompt_hash": str(item.get("drafted_user_prompt_hash") or ""),
                "tag_warnings": list(item.get("tag_warnings") or []),
                "prompt_dirty": bool(item.get("prompt_dirty")),
                "status": item.get("status", "draft"),
                "approval": item.get("approval", "pending"),
                "ai_review": copy.deepcopy(item.get("ai_review")),
                "history": pub_history,
                "active_history_id": item.get("active_history_id", ""),
                "error": item.get("error", ""),
            })
        result["studio_mode"] = _normalize_studio_mode(result.get("studio_mode"))
        result["reference_image_names"] = _normalize_reference_image_names(result.get("reference_image_names") or [])
        result["user_prompt_hash"] = _user_prompt_hash(result.get("user_prompt") or "")
        result["items"] = public_items
        result["pending_messages"] = [
            {key: message.get(key) for key in PENDING_MESSAGE_PUBLIC_KEYS}
            for message in session.get("pending_messages") or []
            if not message.get("applying")
        ]
        return result

    def list_sessions(self) -> list[dict]:
        with self.lock:
            entries = self._read_index()
            alive = []
            for entry in entries:
                sid = str(entry.get("id") or "")
                if STUDIO_SESSION_RE.match(sid) and self._session_file(sid).is_file():
                    alive.append({**entry, "running": sid in self.active_runs})
            if len(alive) != len(entries):
                self._write_index(alive)
            alive.sort(key=lambda e: e.get("updated_at", ""), reverse=True)
            return alive

    def get_session(self, session_id: str) -> dict:
        with self.lock:
            return self._public_session(self._read_raw_session(session_id))

    def create_session(self, body: dict) -> dict:
        with self.lock:
            sid = f"studio-{uuid.uuid4().hex[:16]}"
            name = str(body.get("name") or "").strip() or "새 감정 프리셋 세트"
            raw_group = str(body.get("group_name") if body.get("group_name") is not None else name).strip()
            group_name = normalize_preset_group_name(raw_group) if raw_group else ""
            model_family = str(body.get("model_family") or "anima").strip().lower()
            if model_family not in ("anima", "moss"):
                raise ValueError("모델 모드는 anima 또는 moss만 선택할 수 있습니다.")
            studio_mode = _normalize_studio_mode(body.get("studio_mode"))
            try:
                auto_refine_rounds = max(0, min(MAX_AUTO_REFINE_ROUNDS, int(body.get("auto_refine_rounds", 1))))
            except (TypeError, ValueError):
                auto_refine_rounds = 1
            now = _now_iso()
            session = {
                "id": sid,
                "name": name[:80],
                "group_name": group_name,
                "character": str(body.get("character") or "").strip(),
                "style_preset_id": str(body.get("style_preset_id") or "").strip(),
                "model_family": model_family,
                "studio_mode": studio_mode,
                "reference_image_names": _normalize_reference_image_names(body.get("reference_image_names") or []),
                "user_prompt": str(body.get("user_prompt") or "")[:8000],
                "auto_refine_rounds": auto_refine_rounds,
                "created_at": now,
                "updated_at": now,
                "revision": 0,
                "last_assistant_message": "",
                "run_state": {
                    "running": False,
                    "cancel_requested": False,
                    "stage": "",
                    "current_item_id": "",
                    "completed": 0,
                    "total": 0,
                    "error": "",
                },
                "items": [],
                "pending_messages": [],
            }
            self._save_raw_session(session)
            return self._public_session(session)

    def delete_session(self, session_id: str) -> dict:
        with self.lock:
            sid = self._validate_session_id(session_id)
            if sid in self.active_runs:
                raise ValueError("실행 중인 작업실은 중지 후 삭제할 수 있습니다.")
            target = self._session_dir(sid)
            if target.is_dir():
                shutil.rmtree(target)
            entries = [entry for entry in self._read_index() if entry.get("id") != sid]
            self._write_index(entries)
            return {"deleted": True, "id": sid}

    def update_session(self, session_id: str, body: dict) -> dict:
        with self.lock:
            session = self._read_raw_session(session_id)
            if session["id"] in self.active_runs and any(
                key in body and str(body.get(key) or "").strip() != str(session.get(key) or "").strip()
                for key in RUN_LOCKED_SETTINGS
            ):
                raise ValueError("실행 중에는 테스트 대상·모드·공통 지시를 변경할 수 없습니다. 완료되거나 중지한 뒤 변경하세요.")
            if "name" in body:
                name = str(body.get("name") or "").strip()
                if not name:
                    raise ValueError("작업실 이름을 입력하세요.")
                session["name"] = name[:80]
            if "group_name" in body:
                session["group_name"] = normalize_preset_group_name(body.get("group_name"))
            if "character" in body:
                session["character"] = str(body.get("character") or "").strip()
            if "style_preset_id" in body:
                session["style_preset_id"] = str(body.get("style_preset_id") or "").strip()
            if "model_family" in body:
                mf = str(body.get("model_family") or "").strip().lower()
                if mf not in ("anima", "moss"):
                    raise ValueError("모델 모드는 anima 또는 moss만 선택할 수 있습니다.")
                session["model_family"] = mf
            if "studio_mode" in body:
                sm = str(body.get("studio_mode") or "").strip().lower()
                if sm not in STUDIO_MODES:
                    raise ValueError("작업실 모드는 reference 또는 prompt만 선택할 수 있습니다.")
                session["studio_mode"] = sm
            if "reference_image_names" in body:
                session["reference_image_names"] = _normalize_reference_image_names(body.get("reference_image_names") or [])
            if "user_prompt" in body:
                session["user_prompt"] = str(body.get("user_prompt") or "")[:8000]
            if "auto_refine_rounds" in body:
                try:
                    session["auto_refine_rounds"] = max(0, min(MAX_AUTO_REFINE_ROUNDS, int(body["auto_refine_rounds"])))
                except (TypeError, ValueError):
                    raise ValueError("자동 AI 보정 횟수를 확인하세요.")
            self._save_raw_session(session)
            return self._public_session(session)

    def add_uploaded_originals(self, session_id: str, files: list[tuple[str, bytes]]) -> dict:
        if not files:
            raise ValueError("업로드할 이미지 파일을 선택하세요.")
        if len(files) > MAX_UPLOAD_BATCH_IMAGES:
            raise ValueError(f"한 번에 최대 {MAX_UPLOAD_BATCH_IMAGES}장까지 업로드할 수 있습니다.")
        validated = []
        total_bytes = 0
        for index, (filename, data) in enumerate(files, start=1):
            if not isinstance(data, (bytes, bytearray)) or not data:
                raise ValueError("비어 있는 이미지 파일은 업로드할 수 없습니다.")
            raw = bytes(data)
            if len(raw) > MAX_UPLOAD_IMAGE_BYTES:
                raise ValueError(f"{filename}: 이미지 한 장은 12MB를 넘을 수 없습니다.")
            total_bytes += len(raw)
            if total_bytes > MAX_UPLOAD_BATCH_BYTES:
                raise ValueError("업로드 이미지 전체 크기는 120MB를 넘을 수 없습니다.")
            try:
                with Image.open(BytesIO(raw)) as opened:
                    fmt = (opened.format or "").upper()
                    if fmt not in UPLOAD_IMAGE_FORMATS:
                        raise ValueError("PNG, JPEG, WebP 이미지 파일만 업로드할 수 있습니다.")
                    opened.load()
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(f"{filename}: 이미지를 읽을 수 없습니다.") from exc
            ext = UPLOAD_IMAGE_FORMATS[fmt]
            clean_name = Path(str(filename or "").replace("\\", "/")).name.strip()[:200] or f"image-{index}{ext}"
            validated.append((clean_name, ext, raw))

        with self.lock:
            session = self._read_raw_session(session_id)
            originals_dir = self._originals_dir(session_id)
            originals_dir.mkdir(parents=True, exist_ok=True)
            existing_names = _reserved_slot_names(session)
            created_ids = []
            for clean_name, ext, raw in validated:
                img_id = uuid.uuid4().hex[:16]
                file_path = originals_dir / f"{img_id}{ext}"
                file_path.write_bytes(raw)
                label, preset_name = _clean_label_from_filename(clean_name, existing_names)
                existing_names.add(preset_name)
                item_id = uuid.uuid4().hex[:12]
                session["items"].append({
                    "id": item_id,
                    "name": preset_name,
                    "label": label,
                    "intent": f"{label} expression and framing matched to the original reference",
                    "source_kind": "image",
                    "original_image": {"id": img_id, "name": clean_name, "path": str(file_path)},
                    "tags": [],
                    "text": "",
                    "framing": "",
                    "user_notes": [],
                    "drafted_user_prompt_hash": "",
                    "tag_warnings": [],
                    "prompt_dirty": False,
                    "status": "draft",
                    "approval": "pending",
                    "ai_review": None,
                    "history": [],
                    "active_history_id": "",
                    "error": "",
                })
                created_ids.append(item_id)
            self._save_raw_session(session)
            return {"session": self._public_session(session), "created_ids": created_ids}

    def add_item(self, session_id: str, body: dict) -> dict:
        with self.lock:
            session = self._read_raw_session(session_id)
            existing_names = _reserved_slot_names(session)
            raw_name = str(body.get("name") or "").strip() or f"emotion_{len(session['items']) + 1}"
            name = normalize_preset_name(raw_name)
            if name in existing_names:
                raise ValueError(f"이미 같은 이름의 슬롯이 있습니다: {name}")
            item_id = uuid.uuid4().hex[:12]
            session["items"].append({
                "id": item_id,
                "name": name,
                "label": str(body.get("label") or name).strip(),
                "intent": str(body.get("intent") or "").strip(),
                "source_kind": "text",
                "original_image": None,
                "tags": _extract_tags_list(body.get("tags")),
                "text": str(body.get("text") or "").strip(),
                "framing": str(body.get("framing") or "").strip(),
                "user_notes": [],
                "drafted_user_prompt_hash": "",
                "tag_warnings": [],
                "prompt_dirty": False,
                "status": "draft",
                "approval": "pending",
                "ai_review": None,
                "history": [],
                "active_history_id": "",
                "error": "",
            })
            self._save_raw_session(session)
            return {"session": self._public_session(session), "item_id": item_id}

    def _assert_item_not_active(self, session_id: str, item_id: str) -> None:
        active_run = self.active_runs.get(session_id)
        if active_run is None:
            return
        active_ids = active_run.get("active_item_ids") or set()
        if item_id in active_ids:
            raise ValueError("현재 생성·검수 중인 슬롯은 완료 후 변경할 수 있습니다.")

    def update_item(self, session_id: str, body: dict, character_context: dict | None = None) -> dict:
        with self.lock:
            session = self._read_raw_session(session_id)
            item_id = str(body.get("item_id") or "")
            self._assert_item_not_active(session["id"], item_id)
            item = next((entry for entry in session["items"] if entry["id"] == item_id), None)
            if not item:
                raise ValueError("수정할 슬롯을 찾을 수 없습니다.")
            if "name" in body:
                new_name = normalize_preset_name(str(body.get("name") or ""))
                if not new_name:
                    raise ValueError("프리셋 이름을 입력하세요.")
                if new_name != item["name"] and new_name in _reserved_slot_names(session, item_id):
                    raise ValueError(f"이미 같은 이름의 슬롯이 있습니다: {new_name}")
                item["name"] = new_name
            if "label" in body:
                item["label"] = str(body.get("label") or "").strip()
            if "intent" in body:
                item["intent"] = str(body.get("intent") or "").strip()
            if "framing" in body:
                item["framing"] = str(body.get("framing") or "").strip()
            if "user_notes" in body:
                item["user_notes"] = _normalize_user_notes(body.get("user_notes"), limit=8)
            prompt_changed = False
            session_user_prompt = str(session.get("user_prompt") or "")
            model_family = session.get("model_family", "anima")
            if "tags" in body:
                raw_tags = _extract_tags_list(body.get("tags"))
                if raw_tags != item.get("tags"):
                    item["tags"] = raw_tags
                    prompt_changed = True
            if "text" in body:
                new_text = str(body.get("text") or "").strip()
                if new_text != item.get("text"):
                    item["text"] = new_text
                    prompt_changed = True
            if "tags" in body or "text" in body:
                if model_family == "moss":
                    hits = detect_forbidden_moss_appearance(item.get("text") or "", character_context, user_prompt=session_user_prompt)
                    item["tag_warnings"] = (
                        [f"외형·복장·배경 포함 주의: {', '.join(hits[:8])}"] if hits else []
                    )
                else:
                    _, _, tag_warnings = sanitize_expression_tags(
                        item.get("tags") or [], character_context, user_prompt=session_user_prompt,
                    )
                    hits = detect_forbidden_moss_appearance(item.get("text") or "", character_context, user_prompt=session_user_prompt)
                    merged_warnings = list(tag_warnings)
                    if hits:
                        merged_warnings.append(f"자연어 외형·복장·배경 포함 주의: {', '.join(hits[:8])}")
                    item["tag_warnings"] = merged_warnings
            if prompt_changed and item.get("history"):
                item["prompt_dirty"] = True
            self._save_raw_session(session)
            return self._public_session(session)

    def delete_item(self, session_id: str, item_id: str) -> dict:
        with self.lock:
            session = self._read_raw_session(session_id)
            self._assert_item_not_active(session["id"], item_id)
            target = next((entry for entry in session["items"] if entry["id"] == item_id), None)
            if not target:
                raise ValueError("삭제할 슬롯을 찾을 수 없습니다.")
            orig = target.get("original_image")
            if isinstance(orig, dict) and orig.get("path"):
                Path(orig["path"]).unlink(missing_ok=True)
            session["items"] = [entry for entry in session["items"] if entry["id"] != item_id]
            self._drop_pending_messages(session, {item_id})
            self._save_raw_session(session)
            return self._public_session(session)

    @staticmethod
    def _drop_pending_messages(session: dict, item_ids: set[str]) -> None:
        session["pending_messages"] = [
            message for message in session.get("pending_messages") or [] if message["item_id"] not in item_ids
        ]

    def cancel_pending_message(self, session_id: str, message_id: str) -> dict:
        with self.lock:
            session = self._read_raw_session(session_id)
            messages = session.get("pending_messages") or []
            remaining = [message for message in messages if message["id"] != message_id or message.get("applying")]
            if len(remaining) == len(messages):
                raise ValueError("이미 반영을 시작했거나 취소된 요청입니다.")
            session["pending_messages"] = remaining
            self._save_raw_session(session)
            return self._public_session(session)

    def set_approval(self, session_id: str, item_ids: list[str], approval: str) -> dict:
        if approval not in {"pending", "approved", "rejected"}:
            raise ValueError("승인 상태를 확인하세요.")
        with self.lock:
            session = self._read_raw_session(session_id)
            wanted = set(item_ids or [])
            for item in session["items"]:
                if item["id"] in wanted:
                    item["approval"] = approval
            self._save_raw_session(session)
            return self._public_session(session)

    def restore_history(self, session_id: str, item_id: str, history_id: str) -> dict:
        with self.lock:
            session = self._read_raw_session(session_id)
            self._assert_item_not_active(session["id"], item_id)
            item = next((entry for entry in session["items"] if entry["id"] == item_id), None)
            if not item:
                raise ValueError("슬롯을 찾을 수 없습니다.")
            hist = next((h for h in item.get("history") or [] if h["id"] == history_id), None)
            if not hist:
                raise ValueError("복원할 테스트 이력을 찾을 수 없습니다.")
            snapshot = hist.get("prompt_snapshot") or {}
            if "tags" in snapshot:
                item["tags"] = list(snapshot["tags"])
            if "text" in snapshot:
                item["text"] = str(snapshot["text"])
            if "framing" in snapshot:
                item["framing"] = str(snapshot["framing"])
            item["active_history_id"] = history_id
            item["ai_review"] = copy.deepcopy(hist.get("ai_review"))
            item["prompt_dirty"] = False
            self._save_raw_session(session)
            return self._public_session(session)

    def resolve_image_path(self, session_id: str, kind: str, target_id: str) -> Path:
        with self.lock:
            session = self._read_raw_session(session_id)
            if kind == "original":
                for item in session.get("items") or []:
                    orig = item.get("original_image")
                    if isinstance(orig, dict) and orig.get("id") == target_id and orig.get("path"):
                        path = Path(orig["path"]).resolve()
                        if path.is_file() and self._originals_dir(session_id).resolve() in path.parents:
                            return path
            elif kind == "history":
                for item in session.get("items") or []:
                    for hist in item.get("history") or []:
                        if hist.get("id") == target_id and hist.get("image_path"):
                            path = Path(hist["image_path"]).resolve()
                            if path.is_file() and self._session_dir(session_id).resolve() in path.parents:
                                return path
            raise ValueError("이미지를 찾을 수 없습니다.")

    def _mutate_session(self, session_id: str, fn) -> dict:
        with self.lock:
            session = self._read_raw_session(session_id)
            fn(session)
            self._save_raw_session(session)
            return session

    def cancel_run(self, session_id: str) -> dict:
        with self.lock:
            sid = self._validate_session_id(session_id)
            run_info = self.active_runs.get(sid)
            if run_info:
                run_info["cancel_requested"] = True
                for task in list(run_info.get("tasks") or ()):
                    try:
                        task.cancel()
                    except Exception:
                        pass
            session = self._read_raw_session(sid)
            if session.get("run_state", {}).get("running"):
                session["run_state"]["cancel_requested"] = True
                session["run_state"]["stage"] = "중지 요청됨…"
                self._save_raw_session(session)
            return self._public_session(session)

    def reset_items(
        self,
        session_id: str,
        *,
        scope: str = "results_and_drafts",
        item_ids: list[str] | None = None,
        keep_approved: bool = False,
    ) -> dict:
        if scope not in {"results_and_drafts", "generated_only"}:
            raise ValueError("초기화 범위를 확인하세요.")
        with self.lock:
            sid = self._validate_session_id(session_id)
            if sid in self.active_runs:
                raise ValueError("실행 중인 작업은 중지한 뒤 초기화할 수 있습니다.")
            session = self._read_raw_session(sid)
            session_root = self._session_dir(sid).resolve()
            originals_root = self._originals_dir(sid).resolve()
            wanted = {str(x) for x in item_ids} if item_ids else None
            reset_ids: set[str] = set()
            for item in session.get("items") or []:
                if wanted is not None and item["id"] not in wanted:
                    continue
                if keep_approved and item.get("approval") == "approved":
                    continue
                for hist in item.get("history") or []:
                    raw_img_path = hist.get("image_path")
                    if not raw_img_path:
                        continue
                    try:
                        img_path = Path(raw_img_path).resolve()
                    except OSError:
                        continue
                    if (
                        session_root in img_path.parents
                        and originals_root not in img_path.parents
                        and img_path != originals_root
                    ):
                        img_path.unlink(missing_ok=True)
                        sidecar = img_path.with_name(f"{img_path.stem}_prompt.json")
                        if (
                            session_root in sidecar.parents
                            and originals_root not in sidecar.parents
                            and sidecar != originals_root
                        ):
                            sidecar.unlink(missing_ok=True)
                item["history"] = []
                item["active_history_id"] = ""
                item["ai_review"] = None
                item["approval"] = "pending"
                item["prompt_dirty"] = False
                item["status"] = "draft"
                item["error"] = ""
                if scope == "results_and_drafts":
                    item["tags"] = []
                    item["text"] = ""
                    item["framing"] = ""
                    item["user_notes"] = []
                    item["drafted_user_prompt_hash"] = ""
                    item["tag_warnings"] = []
                reset_ids.add(item["id"])
            self._drop_pending_messages(session, reset_ids)
            session.setdefault("run_state", {}).update(
                running=False,
                cancel_requested=False,
                completed=0,
                total=0,
                error="",
                stage="",
                current_item_id="",
            )
            if wanted is None:
                session["last_assistant_message"] = ""
            self._save_raw_session(session)
            return {
                "session": self._public_session(session),
                "sessions": self.list_sessions(),
                "reset_count": len(reset_ids),
            }


def _character_context_for_prompt(server, character_name: str) -> dict:
    tags = server.asset_mode.get_tags() if getattr(server, "asset_mode", None) else {}
    char_entry = (tags.get("characters") or {}).get(character_name) or {}
    settings = char_entry.get("settings") if isinstance(char_entry, dict) else {}
    raw_values = settings.get("values") if isinstance(settings, dict) and isinstance(settings.get("values"), dict) else {}
    values = copy.deepcopy(raw_values)
    if isinstance(char_entry, dict):
        if not values.get("raw_appearance_tags"):
            app_name = str(char_entry.get("appearance") or "").strip()
            app_tags = (tags.get("appearances") or {}).get(app_name) if app_name else None
            if isinstance(app_tags, list) and app_tags:
                values["raw_appearance_tags"] = list(app_tags)
        if not values.get("raw_outfit_tags"):
            outfit_name = str(char_entry.get("outfit") or "").strip()
            outfit_tags = (tags.get("outfits") or {}).get(outfit_name) if outfit_name else None
            if isinstance(outfit_tags, list) and outfit_tags:
                values["raw_outfit_tags"] = list(outfit_tags)
    return {
        "character": character_name,
        "values": values,
        "labels": character_output_labels(char_entry) if isinstance(char_entry, dict) and char_entry else None,
    }


def _baseline_image_path_for_character(server, character_name: str) -> str | None:
    if not character_name or not getattr(server, "asset_mode", None):
        return None
    try:
        char_dir = Path(server.asset_mode.asset_dir) / server.asset_mode._safe_dirname(character_name)
        if not char_dir.is_dir():
            return None
        # Studio renders are what gets compared with the baseline, so only a user-picked one may serve as it.
        for rep_file in char_dir.glob("*/*/_representative.json"):
            folder = rep_file.parent
            if folder.parent.name in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR):
                continue
            filename = server.asset_mode._read_valid_representative(folder)
            if filename and not server.asset_mode._representative_studio_session(folder):
                return str(folder / filename)
        for ext in ("*.webp", "*.png", "*.jpg", "*.jpeg"):
            for image in char_dir.rglob(ext):
                if image.is_file() and not server.asset_mode._load_asset_prompt_metadata(
                    str(image.parent), image.name,
                ).get("studio_session_id"):
                    return str(image)
    except Exception:
        return None
    return None


def _studio_llm_execution_policy() -> tuple[bool, int, int]:
    """Return (uses_local_llm, llm_concurrency, draft_batch_size) for the studio task."""
    try:
        primary_slot, fallback_slot = llm_service._routing_for(STUDIO_LLM_TASK_KEY)
    except Exception:
        primary_slot, fallback_slot = "", ""
    uses_local_llm = primary_slot in LLM_SP_SLOTS
    uses_sp_for_images = uses_local_llm or (fallback_slot in LLM_SP_SLOTS if fallback_slot else False)
    batch_size = min(4, int(LLM_SP.get("max_images", 4))) if uses_sp_for_images else 4
    if uses_local_llm:
        llm_concurrency = 1
    else:
        try:
            llm_concurrency = max(1, int(llm_service.routing_primary_max_concurrency(STUDIO_LLM_TASK_KEY) or 1))
        except Exception:
            llm_concurrency = 1
    return uses_local_llm, llm_concurrency, max(1, batch_size)


def register_emotion_preset_studio_runtime(server, prepare_generation=None):
    store = EmotionPresetStudioStore()
    banner_cache: dict[tuple[str, int, str, str, str], tuple[str, str]] = {}

    async def _call_studio_llm(
        task_key: str,
        messages: list[dict],
        images,
        parser,
        call_label: str,
        *,
        prefix_key: str = "",
        use_prefix_guard: bool = True,
    ) -> dict:
        if prefix_key and use_prefix_guard:
            async with _studio_prefix_warm_guard(prefix_key):
                result = await server.character_maker._call_structured_llm(
                    task_key, messages, images, parser=parser, call_label=call_label,
                )
                _mark_studio_prefix_warm(prefix_key)
                return result
        result = await server.character_maker._call_structured_llm(
            task_key, messages, images, parser=parser, call_label=call_label,
        )
        if prefix_key:
            _mark_studio_prefix_warm(prefix_key)
        return result

    def _encode_banner(path: str, *, banner_text: str, short_banner: str, banner_color: str):
        try:
            mtime_ns = Path(path).stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        key = (str(path), mtime_ns, banner_text, short_banner, banner_color)
        cached = banner_cache.get(key)
        if cached is not None:
            return cached
        encoded = server.character_maker._encode_vision_image_with_banner(
            path, banner_text=banner_text, short_banner=short_banner, banner_color=banner_color,
        )
        if encoded is not None and mtime_ns:
            if len(banner_cache) >= 128:
                banner_cache.pop(next(iter(banner_cache)))
            banner_cache[key] = encoded
        return encoded

    async def _sanitize_or_retry_anima(
        raw_tags: list[str],
        raw_text: str,
        char_ctx: dict,
        context_label: str,
        *,
        system_content: str,
        prefix_key: str = "",
        user_prompt: str = "",
    ) -> tuple[list[str], str, list[str]]:
        kept, stripped, warnings = sanitize_expression_tags(raw_tags, char_ctx, user_prompt=user_prompt)
        clean_text = str(raw_text or "").strip()
        text_hits = detect_forbidden_moss_appearance(clean_text, char_ctx, user_prompt=user_prompt) if clean_text else []
        merged_warnings = list(warnings)
        if text_hits:
            merged_warnings.append(f"자연어 외형·복장·배경 포함 주의: {', '.join(text_hits[:8])}")
        if (len(kept) >= 2 or not stripped) and not text_hits:
            return kept, clean_text, merged_warnings
        issues_parts = []
        if stripped:
            issues_parts.append(f"forbidden tags: {', '.join(stripped)}")
        if text_hits:
            issues_parts.append(f"forbidden natural-language phrases: {', '.join(text_hits[:12])}")
        retry_messages = [
            {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": (
                    "MODE: REWRITE_COMPLIANT\n"
                    f"Your previous Anima hybrid output for '{context_label}' was rejected because it contained forbidden "
                    f"main-character appearance, outfit, identity, style, quality, or background references ({'; '.join(issues_parts)}).\n"
                    "Return ONLY valid transferable expression, gaze, eyebrow/eyelid, mouth, gesture, posture, "
                    "emotion effect, camera framing, and any MANDATORY SESSION USER DIRECTIVES-permitted staging cues "
                    "in JSON items[0].tags (6-12 canonical Danbooru tags) AND items[0].text (1-2 concise natural-language English sentences). "
                    "Use neutral 'the character' and avoid the word 'wearing' for expressions.\n"
                    f"Original tags: {', '.join(raw_tags or [])}\nOriginal text:\n{clean_text}"
                ),
            },
        ]
        try:
            retry_parsed = await _call_studio_llm(
                STUDIO_LLM_TASK_KEY,
                retry_messages,
                None,
                parser=lambda raw: _parse_draft_json(raw, "anima"),
                call_label="AI 감정 프리셋 · 표정/구도 전용 재작성(Anima)",
                prefix_key=prefix_key,
            )
            retry_item = retry_parsed["items"][0]
            kept2, _, warnings2 = sanitize_expression_tags(retry_item["tags"], char_ctx, user_prompt=user_prompt)
            rewritten_text = str(retry_item.get("text") or "").strip()
            hits2 = detect_forbidden_moss_appearance(rewritten_text, char_ctx, user_prompt=user_prompt) if rewritten_text else []
            out_warnings = [*warnings, *warnings2]
            if text_hits:
                out_warnings.append(f"자연어 자동 정제됨 (제거 대상: {', '.join(text_hits[:6])})")
            if hits2:
                out_warnings.append(f"자연어 잔여 외형·복장·배경 표현 확인 필요: {', '.join(hits2[:6])}")
            if kept2 or rewritten_text:
                return kept2 or kept, rewritten_text if rewritten_text else clean_text, out_warnings
        except Exception:
            pass
        return kept, clean_text, merged_warnings

    async def _sanitize_or_retry_moss(
        raw_text: str,
        char_ctx: dict,
        context_label: str,
        *,
        system_content: str,
        prefix_key: str = "",
        user_prompt: str = "",
    ) -> tuple[str, list[str]]:
        hits = detect_forbidden_moss_appearance(raw_text, char_ctx, user_prompt=user_prompt)
        if not hits:
            return raw_text.strip(), []
        retry_messages = [
            {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": (
                    "MODE: REWRITE_COMPLIANT\n"
                    f"Rewrite this MOSS expression/composition description for '{context_label}' removing ALL "
                    f"forbidden main-character appearance, hair, eye color, body, species, clothing, style, or background mentions "
                    f"(flagged: {', '.join(hits[:12])}). Keep expression, gaze, posture, hand gesture, mood, framing, and "
                    "all MANDATORY SESSION USER DIRECTIVES (including framing overrides and permitted secondary staging). "
                    f"Use neutral 'the character' and avoid the word 'wearing' for expressions.\nOriginal text:\n{raw_text}"
                ),
            },
        ]
        try:
            retry_parsed = await _call_studio_llm(
                STUDIO_LLM_TASK_KEY,
                retry_messages,
                None,
                parser=lambda raw: _parse_draft_json(raw, "moss"),
                call_label="AI 감정 프리셋 · 표정/구도 전용 재작성(MOSS)",
                prefix_key=prefix_key,
            )
            rewritten = retry_parsed["items"][0]["text"].strip()
            hits2 = detect_forbidden_moss_appearance(rewritten, char_ctx, user_prompt=user_prompt)
            if rewritten:
                warnings = [f"자동 정제됨 (제거 대상: {', '.join(hits[:6])})"]
                if hits2:
                    warnings.append(f"잔여 외형·복장·배경 표현 확인 필요: {', '.join(hits2[:6])}")
                return rewritten, warnings
        except Exception:
            pass
        return raw_text.strip(), [f"외형·복장·배경 포함 주의: {', '.join(hits[:8])}"]

    async def _run_in_queue(session_id: str, run_info: dict, label: str, coroutine_fn, *, prefix_key: str = ""):
        if run_info.get("cancel_requested"):
            raise asyncio.CancelledError("사용자가 중지했습니다.")

        async def _submit():
            if run_info.get("cancel_requested"):
                raise asyncio.CancelledError("사용자가 중지했습니다.")

            async def handler(_item):
                return await coroutine_fn()

            qitem = await server.queue_manager.add_item(
                "character_maker",
                label=label,
                params={"studio_session": session_id},
                runtime_handler=handler,
            )
            return await qitem.completion_future

        if prefix_key:
            # Acquire cold-start prefix guard OUTSIDE the LLM queue worker slot to avoid deadlocking a 1-worker pool.
            async with _studio_prefix_warm_guard(prefix_key):
                return await _submit()
        return await _submit()

    async def _cancel_run(session_id: str) -> dict:
        # Snapshot first: this also covers a job whose add_item call is still in flight.
        queue_items = [
            item for item in server.queue_manager.items
            if (item.params or {}).get("studio_session") == session_id
            and item.status in {"pending", "waiting", "processing"}
        ]
        session = store.cancel_run(session_id)
        # Pending jobs go first so stopping a running one cannot start the next.
        for item in sorted(queue_items, key=lambda entry: entry.status != "pending"):
            try:
                await server.queue_manager.cancel_item(
                    item.id, allow_running=True, reason="사용자가 AI 감정 제작소 작업을 중지했습니다.",
                )
            except Exception as exc:
                print(f"[EMOTION_STUDIO] 큐 항목 취소 실패: item={item.id}, error={exc}")
        return session

    def _track_task(run_info: dict, task: asyncio.Task) -> asyncio.Task:
        with store.lock:
            run_info.setdefault("tasks", set()).add(task)

        def _cleanup(done_task: asyncio.Task):
            with store.lock:
                tasks = run_info.get("tasks")
                if isinstance(tasks, set):
                    tasks.discard(done_task)

        task.add_done_callback(_cleanup)
        return task

    async def _draft_slots(
        session_id: str,
        run_info: dict,
        target_item_ids: list[str] | None,
        *,
        append_from_text: bool = False,
        plan_request: str = "",
        reference_image_names: list[str] | None = None,
        concurrency: int = 1,
        batch_size: int | None = None,
        on_batch_ready=None,
        stage_prefix: str = "AI 초안 작성 중",
        update_stage: bool = True,
        progress_cb=None,
        template: dict | None = None,
        hold_active: bool = False,
    ):
        session = store._read_raw_session(session_id)
        model_family = session.get("model_family", "anima")
        char_ctx = _character_context_for_prompt(server, session.get("character", ""))
        test_rig_context = _extract_test_rig_context(server, session, char_ctx, template=template)
        anima_candidates = _session_anima_candidates(session)
        system_content, prefix_key = _build_session_system_prompt(
            session, anima_candidates=anima_candidates, test_rig_context=test_rig_context,
        )
        existing_items = session.get("items") or []
        targets = (
            [item for item in existing_items if item["id"] in set(target_item_ids)]
            if target_item_ids
            else list(existing_items)
        )
        user_prompt = str(session.get("user_prompt") or "").strip()
        prompt_hash = _user_prompt_hash(user_prompt)

        if (not targets and not append_from_text) or append_from_text:
            if reference_image_names is not None:
                ref_names = _normalize_reference_image_names(reference_image_names)
            elif _normalize_studio_mode(session.get("studio_mode")) == "prompt":
                ref_names = _normalize_reference_image_names(session.get("reference_image_names") or [])
            else:
                ref_names = []
            effective_request = str(plan_request or "").strip() or user_prompt
            if not effective_request and not ref_names:
                raise ValueError("원본 이미지를 업로드하거나 감정 기획 요청 또는 이미지 이름 리스트를 입력하세요.")
            request_block = (
                effective_request
                if effective_request
                else "(No extra text request — review the REFERENCE IMAGE NAME LIST below and decide the most appropriate transferable expression/composition preset slots to create from it.)"
            )
            existing_pose_notes = [
                f"- {it['name']} ({it.get('framing') or 'unspecified'}): {it.get('intent') or ''}"
                for it in existing_items[-40:]
            ]
            content = (
                "MODE: DRAFT_SLOTS (TEXT_PLAN)\n"
                "Create distinct transferable expression/composition preset slots matching USER EMOTION SET REQUEST below "
                "while obeying MANDATORY SESSION USER DIRECTIVES (when present).\n"
                "Honor the exact requested count and variety of distinct emotions, angles, and hand gestures.\n"
                "Keep each slot's `intent` to 1 short Korean phrase, each MOSS `text` to 1–2 concise visual sentences, "
                "and each Anima slot to BOTH 6–12 canonical Danbooru `tags` AND 1–2 concise English sentences in `text` "
                "so large sets (e.g., 20+ slots) fit cleanly in valid JSON without truncation.\n"
                "Return ONLY the DRAFT_SLOTS JSON schema.\n\n"
                f"USER EMOTION SET REQUEST:\n{request_block}"
            )
            if ref_names:
                numbered_refs = "\n".join(f"{idx}. {name}" for idx, name in enumerate(ref_names, start=1))
                content += (
                    f"\n\nREFERENCE IMAGE NAME LIST (FILENAMES ONLY — NO IMAGES ATTACHED; {len(ref_names)} total):\n"
                    f"{numbered_refs}\n\n"
                    "REFERENCE LIST DECISION RULES:\n"
                    "- These are image filenames only (no visual pixels are attached). Use this list as a planning reference to decide which transferable expression/composition preset slots to create.\n"
                    "- Follow USER EMOTION SET REQUEST with highest priority (selecting a subset, filtering by theme/tone/SFW/NSFW, hitting a target count, adapting to a vibe, generating missing emotions not in the list, or covering the entire list).\n"
                    "- When USER EMOTION SET REQUEST does not restrict selection or count, analyze the list thoughtfully: identify distinct emotions, poses, gestures, and situations from the names; collapse pure outfit/costume duplicates or noisy character/numeric prefixes into clean reusable expression/composition presets unless the user asked to preserve exact names; and avoid duplicating slots listed under Already existing slots.\n"
                    "- In `assistant_message` (Korean), briefly explain how you selected or organized the slots from the reference image name list."
                )
            if existing_pose_notes:
                content += "\n\nAlready existing slots (avoid duplicating these poses/framings):\n" + "\n".join(existing_pose_notes)
            if session.get("items") and not append_from_text:
                content += "\nCreate fresh emotion/composition preset slots matching the request."

            store._mutate_session(session_id, lambda s: s["run_state"].update(stage="AI 감정 프리셋 세트 초안 작성 중…"))
            parsed = await _run_in_queue(
                session_id,
                run_info,
                f"AI 감정 프리셋 초안 · {session.get('name', '')}",
                lambda: _call_studio_llm(
                    STUDIO_LLM_TASK_KEY,
                    [{"role": "system", "content": system_content}, {"role": "user", "content": content}],
                    None,
                    parser=lambda raw: _parse_draft_json(raw, model_family),
                    call_label=f"AI 감정 프리셋 · 초안 계획({model_family.upper()})",
                    prefix_key=prefix_key,
                    use_prefix_guard=False,
                ),
                prefix_key=prefix_key,
            )

            created_items = []
            for entry in parsed["items"]:
                if model_family == "moss":
                    cleaned_text, warnings = await _sanitize_or_retry_moss(
                        entry["text"], char_ctx, entry["name"],
                        system_content=system_content, prefix_key=prefix_key, user_prompt=user_prompt,
                    )
                    created_items.append((entry, [], cleaned_text, warnings))
                else:
                    cleaned_tags, cleaned_text, warnings = await _sanitize_or_retry_anima(
                        entry["tags"], entry.get("text", ""), char_ctx, entry["name"],
                        system_content=system_content, prefix_key=prefix_key, user_prompt=user_prompt,
                    )
                    created_items.append((entry, cleaned_tags, cleaned_text, warnings))

            created_ids: list[str] = []

            def apply_created(s: dict):
                used_names = {name.casefold() for name in _reserved_slot_names(s)}
                for entry, cleaned_tags, cleaned_text, warnings in created_items:
                    base_name = normalize_preset_name(entry["name"]) or "emotion"
                    final_name = base_name
                    idx = 2
                    while final_name.casefold() in used_names:
                        final_name = f"{base_name}_{idx}"
                        idx += 1
                    used_names.add(final_name.casefold())
                    new_id = uuid.uuid4().hex[:12]
                    created_ids.append(new_id)
                    s["items"].append({
                        "id": new_id,
                        "name": final_name,
                        "label": entry["label"] or final_name,
                        "intent": entry["intent"],
                        "source_kind": "text",
                        "original_image": None,
                        "tags": cleaned_tags,
                        "text": cleaned_text,
                        "framing": entry["framing"],
                        "user_notes": [],
                        "drafted_user_prompt_hash": prompt_hash,
                        "tag_warnings": warnings,
                        "prompt_dirty": False,
                        "status": "draft",
                        "approval": "pending",
                        "ai_review": None,
                        "history": [],
                        "active_history_id": "",
                        "error": "",
                    })
                s["last_assistant_message"] = parsed["assistant_message"]

            store._mutate_session(session_id, apply_created)
            return created_ids

        if batch_size is None:
            _, _, resolved_batch_size = _studio_llm_execution_policy()
            batch_size = resolved_batch_size
        batch_size = max(1, int(batch_size))
        effective_concurrency = max(1, int(concurrency or 1))
        batches = [targets[offset : offset + batch_size] for offset in range(0, len(targets), batch_size)]
        pose_hints = _extract_clean_pose_hints(existing_items)
        text_only_existing_names: list[str] = [
            f"- {it['name']} ({it.get('framing') or ''})"
            for it in existing_items
            if (it.get("tags") or it.get("text")) and it["id"] not in {t["id"] for t in targets}
        ]
        with store.lock:
            run_info.setdefault("active_item_ids", set()).update(t["id"] for t in targets)
        draft_sem = asyncio.Semaphore(effective_concurrency)
        draft_progress = {"done": 0, "total": len(targets)}
        total_targets = len(targets)

        def _update_draft_stage(current_id: str | None = None):
            if progress_cb is not None:
                progress_cb(draft_progress["done"], draft_progress["total"])
            if not update_stage:
                return
            suffix = f", LLM 동시 {effective_concurrency}" if effective_concurrency > 1 else ""
            stage_text = f"{stage_prefix} ({draft_progress['done']}/{total_targets}{suffix})…"

            def _apply_stage(s: dict):
                s["run_state"]["stage"] = stage_text
                if current_id:
                    s["run_state"]["current_item_id"] = current_id

            store._mutate_session(session_id, _apply_stage)

        async def _draft_one_batch(batch_index: int, batch: list[dict]) -> list[str]:
            batch_ids = [t["id"] for t in batch]
            start_num = batch_index * batch_size + 1
            end_num = min(start_num + len(batch) - 1, total_targets)
            async with draft_sem:
                if run_info.get("cancel_requested"):
                    raise asyncio.CancelledError("사용자가 중지했습니다.")
                try:
                    store._mutate_session(
                        session_id,
                        lambda s, bids=batch_ids, first_id=batch_ids[0]: (
                            s["run_state"].update(current_item_id=first_id) if update_stage else None,
                            [it.update(status="drafting", error="") for it in s["items"] if it["id"] in bids],
                        ),
                    )
                    if update_stage and effective_concurrency == 1:
                        store._mutate_session(
                            session_id,
                            lambda s, end=end_num: s["run_state"].update(
                                stage=f"{stage_prefix} ({end}/{total_targets})…"
                            ),
                        )
                    try:
                        vision_images = []
                        slot_descriptions = []
                        has_ref_images = False
                        for idx, item in enumerate(batch, start=1):
                            orig = item.get("original_image")
                            img_note = "no original image (text slot)"
                            if isinstance(orig, dict) and orig.get("path") and Path(orig["path"]).is_file():
                                ref_id = f"ORIGINAL_REF_{idx}"
                                encoded = _encode_banner(
                                    orig["path"],
                                    banner_text=f"{ref_id} | {item.get('label') or item['name']} (expression/pose ref only)",
                                    short_banner=ref_id,
                                    banner_color="#be123c",
                                )
                                if encoded is not None:
                                    has_ref_images = True
                                    pos = len(vision_images) + 1
                                    vision_images.append((
                                        encoded[0],
                                        encoded[1],
                                        f"Image {pos} [{ref_id}] (red top banner): Reference for slot id='{item['id']}', name='{item['name']}'. "
                                        "Extract expression, gaze, pose, gesture, emotion effects, and framing (overriding crop/staging only within the stated scope of MANDATORY SESSION USER DIRECTIVES).",
                                    ))
                                    img_note = f"attached as Image {pos} [{ref_id}]"
                            hint = pose_hints.get(item["id"], item["name"])
                            notes = _normalize_user_notes(item.get("user_notes") or [])
                            notes_suffix = f" | slot_notes=\"{'; '.join(notes)}\"" if notes else ""
                            slot_descriptions.append(
                                f"- id={item['id']} | name={item['name']} | pose_hint=\"{hint}\" | "
                                f"intent={item.get('intent') or '(match reference emotion and pose_hint)'}{notes_suffix} | image={img_note}"
                            )
                        prompt_text = (
                            "MODE: DRAFT_SLOTS\n"
                            "Follow the single unified priority hierarchy and strictly honor conditional scope in MANDATORY SESSION USER DIRECTIVES "
                            "(for example, apply SFW-only framing like cowboy shot ONLY to SFW slots, NEVER to NSFW sex/kneeling/doggystyle/missionary/paizuri slots).\n"
                            "Treat each slot's `pose_hint` (extracted from the filename) as an authoritative pose, action, emotion, and aftermath specification alongside its reference image; "
                            "for NSFW `pose_hint` values, write direct explicit pose/act/fluid descriptions with action-appropriate framing and zero meta-jargon (never write 'staging element').\n"
                            "Keep `intent` to 1 short natural anime-grounded phrase (no hyperbole).\n"
                            "Draft strictly transferable expression/composition presets for ONLY the exact slot IDs below, preserving each slot's exact `id` and `name`.\n"
                            "Return ONLY the DRAFT_SLOTS JSON schema.\n\n"
                            + "\n".join(slot_descriptions)
                        )
                        if not has_ref_images and text_only_existing_names:
                            prompt_text += "\n\nExisting slots in this set (keep poses distinct):\n" + "\n".join(text_only_existing_names[-20:])

                        parsed = await _run_in_queue(
                            session_id,
                            run_info,
                            f"AI 감정 프리셋 초안 ({start_num}~{end_num})",
                            lambda pt=prompt_text, imgs=(vision_images or None): _call_studio_llm(
                                STUDIO_LLM_TASK_KEY,
                                [{"role": "system", "content": system_content}, {"role": "user", "content": pt}],
                                imgs,
                                parser=lambda raw: _parse_draft_json(raw, model_family),
                                call_label=f"AI 감정 프리셋 · 슬롯 초안({model_family.upper()})",
                                prefix_key=prefix_key,
                                use_prefix_guard=False,
                            ),
                            prefix_key=prefix_key,
                        )
                        by_id = {entry["id"]: entry for entry in parsed["items"] if entry.get("id")}
                        by_name = {entry["name"].casefold(): entry for entry in parsed["items"] if entry.get("name")}
                        resolved_updates = []
                        ready_ids: list[str] = []
                        empty_ids: list[str] = []
                        for item in batch:
                            entry = by_id.get(item["id"]) or by_name.get(item["name"].casefold())
                            if not entry:
                                continue
                            if model_family == "moss":
                                cleaned_text, warnings = await _sanitize_or_retry_moss(
                                    entry["text"], char_ctx, item["name"],
                                    system_content=system_content, prefix_key=prefix_key, user_prompt=user_prompt,
                                )
                                resolved_updates.append((item["id"], entry, [], cleaned_text, warnings))
                                if cleaned_text.strip():
                                    ready_ids.append(item["id"])
                                else:
                                    empty_ids.append(item["id"])
                            else:
                                cleaned_tags, cleaned_text, warnings = await _sanitize_or_retry_anima(
                                    entry["tags"], entry.get("text", ""), char_ctx, item["name"],
                                    system_content=system_content, prefix_key=prefix_key, user_prompt=user_prompt,
                                )
                                resolved_updates.append((item["id"], entry, cleaned_tags, cleaned_text, warnings))
                                if cleaned_tags or cleaned_text.strip():
                                    ready_ids.append(item["id"])
                                else:
                                    empty_ids.append(item["id"])

                        def apply_batch(s: dict, ru=resolved_updates, bids=batch_ids, eids=set(empty_ids), pmsg=parsed.get("assistant_message"), ph=prompt_hash):
                            item_map = {it["id"]: it for it in s["items"]}
                            for item_id, entry, cleaned_tags, cleaned_text, warnings in ru:
                                target = item_map.get(item_id)
                                if not target:
                                    continue
                                if model_family == "moss":
                                    target["text"] = cleaned_text
                                else:
                                    target["tags"] = cleaned_tags
                                    target["text"] = cleaned_text
                                target["framing"] = entry["framing"] or target.get("framing", "")
                                if entry.get("intent"):
                                    target["intent"] = entry["intent"]
                                target["drafted_user_prompt_hash"] = ph
                                target["tag_warnings"] = warnings
                                target["prompt_dirty"] = bool(target.get("history"))
                                if item_id in eids:
                                    target["status"] = "error"
                                    target["error"] = "표정·구도 전용 정제 후 남은 내용이 없습니다."
                                else:
                                    target["status"] = "draft"
                                    target["error"] = ""
                            for batch_id in bids:
                                if batch_id in item_map and item_map[batch_id]["status"] == "drafting":
                                    item_map[batch_id]["status"] = "draft"
                            if pmsg:
                                s["last_assistant_message"] = pmsg

                        store._mutate_session(session_id, apply_batch)
                    except asyncio.CancelledError:
                        raise
                    except Exception as batch_exc:
                        if effective_concurrency <= 1 and len(batches) <= 1 and on_batch_ready is None:
                            raise
                        err_msg = str(batch_exc) or "초안 배치 작성 중 오류가 발생했습니다."
                        store._mutate_session(
                            session_id,
                            lambda s, bids=batch_ids, msg=err_msg: [
                                it.update(status="error", error=msg) for it in s["items"] if it["id"] in bids
                            ],
                        )
                        draft_progress["done"] += len(batch)
                        _update_draft_stage()
                        return []
                finally:
                    if not hold_active:
                        with store.lock:
                            active_set = run_info.get("active_item_ids")
                            if isinstance(active_set, set):
                                active_set.difference_update(batch_ids)

                draft_progress["done"] += len(batch)
                _update_draft_stage()
                if on_batch_ready is not None and ready_ids and not run_info.get("cancel_requested"):
                    await on_batch_ready(ready_ids)
                return ready_ids

        if effective_concurrency == 1:
            for batch_index, batch in enumerate(batches):
                if run_info.get("cancel_requested"):
                    raise asyncio.CancelledError("사용자가 중지했습니다.")
                await _draft_one_batch(batch_index, batch)
        else:
            _update_draft_stage()
            batch_tasks = [
                _track_task(run_info, asyncio.create_task(_draft_one_batch(batch_index, batch)))
                for batch_index, batch in enumerate(batches)
            ]
            try:
                await asyncio.gather(*batch_tasks)
            except BaseException:
                for task in batch_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*batch_tasks, return_exceptions=True)
                raise

    async def _generate_one(
        session_id: str,
        run_info: dict,
        item_id: str,
        template: dict,
        snapshot: dict,
        *,
        round_no: int,
        kind: str,
        update_stage: bool = True,
        seed: int | None = None,
    ) -> str:
        session = store._read_raw_session(session_id)
        item = next((it for it in session["items"] if it["id"] == item_id), None)
        if not item:
            raise ValueError("생성할 슬롯을 찾을 수 없습니다.")
        display_name = _emotion_names(session)[1][item_id]
        model_family = session.get("model_family", "anima")
        char_ctx = _character_context_for_prompt(server, session.get("character", ""))
        char_values = copy.deepcopy(char_ctx.get("values") or {})
        expr_tags = _item_prompt_parts(item, model_family)
        if not expr_tags:
            raise ValueError(f"{item['name']}: 표정·구도 프롬프트가 비어 있습니다. 먼저 AI 초안을 작성하세요.")
        # Strictly inject AI content into raw_expression_tags only; keep character values untouched.
        char_values["raw_expression_tags"] = expr_tags
        char_values["raw_composition_tags"] = []
        job_template = copy.deepcopy(template)
        job_template["expression"] = item["name"]
        built_job = generation_job(job_template, char_values, seed=seed)
        # The prompt is already built above; these only name the output the injected tags belong to.
        if char_ctx.get("labels"):
            built_job.update(char_ctx["labels"], labels_recorded=True)

        def mark_generating(s: dict):
            if update_stage:
                s["run_state"].update(
                    stage=f"테스트 이미지 생성 중 · {display_name} ({round_no + 1}차)",
                    current_item_id=item_id,
                )
            for it in s["items"]:
                if it["id"] == item_id:
                    it.update(status="generating", error="")

        store._mutate_session(session_id, mark_generating)
        qitem = await server.queue_manager.add_item(
            "asset_generation",
            label=f"AI 감정 프리셋 테스트 · {display_name}",
            params={"body": built_job, "asset_model_preset": snapshot, "studio_session": session_id},
        )
        gen_result = await qitem.completion_future
        local_path = gen_result.get("local_path") if isinstance(gen_result, dict) and gen_result.get("success") else None
        if not local_path or not Path(local_path).is_file():
            raise ValueError((gen_result.get("error") if isinstance(gen_result, dict) else "") or "테스트 이미지를 저장하지 못했습니다.")

        hist_id = uuid.uuid4().hex[:14]
        prompt_snap = _item_prompt_snapshot(item)

        def record_history(s: dict):
            target = next((it for it in s["items"] if it["id"] == item_id), None)
            if not target:
                return
            target.setdefault("history", []).append({
                "id": hist_id,
                "created_at": _now_iso(),
                "image_path": str(local_path),
                "prompt_snapshot": prompt_snap,
                "round": round_no,
                "kind": kind,
                "ai_review": None,
            })
            target["active_history_id"] = hist_id
            # The previous review belongs to the previous image, which keeps it in the history.
            target["ai_review"] = None
            target["prompt_dirty"] = _item_prompt_snapshot(target) != prompt_snap
            target["status"] = "ready"
            target["error"] = ""

        store._mutate_session(session_id, record_history)
        return str(local_path)

    async def _inspect_one(
        session_id: str,
        run_info: dict,
        item_id: str,
        *,
        round_no: int,
        baseline_path: str | None,
        update_stage: bool = True,
        focus_instruction: str = "",
        retry_critique: str = "",
        slot_user_instructions: list[str] | None = None,
        failed_attempts: list[dict] | None = None,
        best_attempt: dict | None = None,
        template: dict | None = None,
    ) -> dict:
        session = store._read_raw_session(session_id)
        item = next((it for it in session["items"] if it["id"] == item_id), None)
        if not item:
            raise ValueError("검수할 슬롯을 찾을 수 없습니다.")
        display_name = _emotion_names(session)[1][item_id]
        active_hist = next((h for h in item.get("history") or [] if h["id"] == item.get("active_history_id")), None)
        if not active_hist or not Path(active_hist.get("image_path") or "").is_file():
            raise ValueError(f"{item['name']}: 검수할 생성 이미지가 없습니다.")
        model_family = session.get("model_family", "anima")
        user_prompt = str(session.get("user_prompt") or "").strip()
        char_ctx = _character_context_for_prompt(server, session.get("character", ""))
        test_rig_context = _extract_test_rig_context(server, session, char_ctx, template=template)
        anima_candidates = _session_anima_candidates(session)
        system_content, prefix_key = _build_session_system_prompt(
            session, anima_candidates=anima_candidates, test_rig_context=test_rig_context,
        )

        def mark_inspecting(s: dict):
            if update_stage:
                s["run_state"].update(
                    stage=f"AI 비전 검수 중 · {display_name}",
                    current_item_id=item_id,
                )
            for it in s["items"]:
                if it["id"] == item_id:
                    it.update(status="inspecting", error="")

        store._mutate_session(session_id, mark_inspecting)
        # Keep user_content and Image 1 (ORIGINAL_REF / CHARACTER_BASELINE) round-invariant for KV prefix cache hits.
        vision_images = []
        orig = item.get("original_image")
        if isinstance(orig, dict) and orig.get("path") and Path(orig["path"]).is_file():
            enc = _encode_banner(
                orig["path"],
                banner_text="ORIGINAL_REF | Reference emotion/pose/framing ONLY",
                short_banner="ORIGINAL_REF",
                banner_color="#be123c",
            )
            if enc is not None:
                vision_images.append((
                    enc[0],
                    enc[1],
                    "Image 1 [ORIGINAL_REF] (red top banner): Original emotion reference (expression/pose/framing reference; MANDATORY SESSION USER DIRECTIVES override crop/staging).",
                ))
        elif baseline_path and Path(baseline_path).is_file():
            enc = _encode_banner(
                baseline_path,
                banner_text="CHARACTER_BASELINE | Consistency reference only",
                short_banner="CHARACTER_BASELINE",
                banner_color="#047857",
            )
            if enc is not None:
                vision_images.append((
                    enc[0],
                    enc[1],
                    "Image 1 [CHARACTER_BASELINE] (emerald top banner): Baseline character look for reference only.",
                ))

        gen_enc = _encode_banner(
            active_hist["image_path"],
            banner_text="GENERATED_CURRENT | Inspect against target emotion",
            short_banner="GENERATED_CURRENT",
            banner_color="#1d4ed8",
        )
        if gen_enc is None:
            raise ValueError("생성 이미지를 비전 검수용으로 읽지 못했습니다.")
        snap = active_hist.get("prompt_snapshot") if isinstance(active_hist.get("prompt_snapshot"), dict) else {}
        if model_family == "moss":
            current_prompt = str(snap.get("text") if "text" in snap else (item.get("text") or ""))
        else:
            snap_source = {
                "tags": snap.get("tags") if "tags" in snap else (item.get("tags") or []),
                "text": snap.get("text") if "text" in snap else (item.get("text") or ""),
            }
            current_prompt = _format_item_prompt(snap_source, "anima")
        gen_pos = len(vision_images) + 1
        gen_label = (
            f"Image {gen_pos} [GENERATED_CURRENT] (blue top banner): Generated test asset to evaluate.\n"
            f"Current framing hint: {snap.get('framing') or item.get('framing') or '(unspecified)'}\n"
            f"Current expression/composition prompt:\n{current_prompt}\n"
            "Remember: revised output must honor scoped MANDATORY SESSION USER DIRECTIVES, stay free of forbidden main-character appearance, outfit, style, or background, use positive visible-only phrasing (never name hidden/unwanted parts), and avoid grotesque caricature wording."
        )
        if best_attempt and str(best_attempt.get("prompt") or "").strip():
            best_p_snip = str(best_attempt.get("prompt") or "").replace("\n", " ").strip()[:320]
            best_score = int(best_attempt.get("score", 0))
            best_round = int(best_attempt.get("round", 0)) + 1
            best_issues = "; ".join(str(x).strip() for x in (best_attempt.get("issues") or [])[:3] if str(x).strip())
            gen_label += (
                "\n\nBEST PRIOR ATTEMPT SO FAR (REGRESSION ANCHOR):\n"
                f"- Attempt round {best_round} (score {best_score}/10): prompt=\"{best_p_snip}\""
                + (f" | remaining issues: {best_issues}" if best_issues else "")
                + "\nIf GENERATED_CURRENT regressed below this best prior attempt (worse distortion, lost emotion, or lower fidelity), "
                "pivot `revised_text`/`revised_tags` back to this best prior attempt's clean foundation and simplify instead of building on the regressed wording."
            )
        if failed_attempts:
            fail_lines = [
                "PRIOR ATTEMPT HISTORY (FOR REWRITE STRATEGY ONLY — FIRST SCORE GENERATED_CURRENT OBJECTIVELY ON ITS OWN PIXELS; "
                "NEVER LOWER SCORE OR SET user_instruction_satisfied=false JUST BECAUSE AN EARLIER ATTEMPT FAILED):"
            ]
            for idx, fa in enumerate(failed_attempts[-3:], start=1):
                p_snip = str(fa.get("prompt") or "").replace("\n", " ").strip()[:320]
                issues_snip = "; ".join(str(x).strip() for x in (fa.get("issues") or [])[:4] if str(x).strip())
                reason = issues_snip or str(fa.get("summary") or "").strip()[:200]
                fail_lines.append(f"- Attempt {idx}: prompt=\"{p_snip}\" | failed because: {reason}")
            fail_lines.append(
                "If verdict='refine', REPLACE weak or bloated clauses with clean, natural anime visual wording (no 'mask'/'solid black'/'grin'/'ear-to-ear' traps and no grotesque caricature exaggeration) "
                "(MOSS: 2-3 concise sentences, 25-50 words; Anima: 6-12 high-signal canonical tags + 1-2 concise English sentences in `revised_text`, ~15-40 words, light `(tag:1.2)` emphasis only if needed)."
            )
            gen_label += "\n\n" + "\n".join(fail_lines)
        vision_images.append((gen_enc[0], gen_enc[1], gen_label))

        pose_hints = _extract_clean_pose_hints(session.get("items") or [])
        pose_hint = pose_hints.get(item["id"], item.get("label") or item["name"])
        active_notes = _normalize_user_notes(
            slot_user_instructions if slot_user_instructions is not None else item.get("user_notes") or []
        )
        clean_focus = re.sub(r"\s+", " ", str(focus_instruction or "")).strip()[:240]
        clean_retry_critique = re.sub(r"\s+", " ", str(retry_critique or "")).strip()[:360]
        has_slot_user_instructions = bool(clean_focus or active_notes)
        has_session_directives = bool(user_prompt)
        has_user_instructions = bool(has_slot_user_instructions or has_session_directives)
        user_content = (
            "MODE: INSPECT_AND_REFINE\n"
            "ANATOMY AUDIT FIRST (MANDATORY BEFORE PASSING): Trace each upper arm from shoulder past the chest, waist, and hip FIRST — if an upper arm runs straight down toward the waist, hip, or behind the body, that arm is DOWN, not bending up to the face. "
            "Then check both sides for a continuous bent elbow->forearm->wrist cuff->hand connection. Count total visible main-character arms and hands (must be <= 2 each). "
            "Actively check cheeks, chin, mouth, neck, collarbone, chest, waist, and hips for ANY floating, severed, or 3rd extra hand/arm — including (a) both arms hanging down while a 3rd hand appears near the face, AND (b) one arm going straight down behind the waist/hip while a separate hand floats against that same side's cheek with a stubbed/missing wrist or no visible bent forearm below it. "
            "Do NOT hallucinate or assume a hidden forearm 'behind the hair' when the visible arm runs straight down or the wrist ends abruptly. "
            "Also check joints, fingers, head/neck, torso/hips/legs, and (for NSFW) partner limb integrity. Record this trace in `anatomy_check`. "
            "If ANY structural anatomy collapse is visible, you MUST set anatomy_ok=false, verdict='refine', score <= 4, explain the exact defect in Korean (`review_summary`/`issues`), and rewrite with clear connected full-arm bends using positive visible-only phrasing (never write 'three arms', 'extra hand', or 'only two arms').\n"
            "Evaluate GENERATED_CURRENT against the PRIMARY CORE TARGET — Image 1 [ORIGINAL_REF] (when present) and Pose/Emotion Keyword (from filename) — plus scoped MANDATORY SESSION USER DIRECTIVES and any active user fix instructions (which surgically override only the conflicting aspect requested by the user).\n"
            "Maintain full pose, gesture, head-tilt, and gaze faithfulness against ORIGINAL_REF and Pose/Emotion Keyword. "
            "Ground anime intensity and subtlety directly in Image 1 [ORIGINAL_REF] (when present) — do NOT demand horror extremes from an inflated Target intent, and do NOT grade against AI-invented micro-details from `Current prompt` (extra sweatdrops, floating marks, or invented head/shoulder poses absent from ORIGINAL_REF and user instructions).\n"
            "If GENERATED_CURRENT passes the anatomy/limb-continuity audit (anatomy_ok=true), faithfully captures ORIGINAL_REF's anime expression, gaze, pose, and satisfies any active user fixes cleanly, pass it (score >= 8, verdict='pass', anatomy_ok=true, user_instruction_satisfied=true).\n"
            "Strictly honor conditional scope in MANDATORY SESSION USER DIRECTIVES (e.g., SFW-only framing applies ONLY to SFW slots, NEVER to explicit NSFW poses).\n"
            "If Pose/Emotion Keyword indicates an explicit/NSFW act and GENERATED_CURRENT rendered as a safe standing pose, omitted fluids, or spawned detached/duplicate figures, "
            "score <= 4, set verdict='refine', and rewrite with direct explicit anatomical pose/act phrasing and action-appropriate framing (no meta-jargon).\n"
            "Return ONLY the INSPECT_AND_REFINE JSON schema.\n\n"
            f"Slot name: {item['name']}\n"
            f"Pose/Emotion Keyword (from filename): {pose_hint}\n"
            f"Target intent (reference note only — defer to ORIGINAL_REF, Pose/Emotion Keyword, and user instructions): {item.get('intent') or '(match ORIGINAL_REF emotion, Pose/Emotion Keyword, and scoped MANDATORY SESSION USER DIRECTIVES)'}"
        )
        if active_notes:
            user_content += (
                "\n\nACTIVE SLOT USER INSTRUCTIONS (MUST BE VISIBLY VERIFIED IN GENERATED_CURRENT):\n"
                + "\n".join(f"- {note}" for note in active_notes)
            )
        if has_slot_user_instructions:
            user_content += (
                "\n\nOVERRIDE & INTERPRETATION RULE:\n"
                "User slot instructions OVERRIDE conflicting parts of ORIGINAL_REF and Pose/Emotion Keyword. "
                "Interpret complaint/removal phrasing (e.g. 'creepy, remove teeth', 'too exaggerated', 'looks weird') as defects to eliminate, NOT desired traits to add."
            )
        if clean_focus:
            if _is_generic_redo_instruction(clean_focus):
                user_content += (
                    "\n\nLATEST USER REDO FEEDBACK (GENERAL QUALITY COMPLAINT — NOT A LITERAL SINGLE OBJECT):\n"
                    f"{clean_focus}\n"
                    "Judge GENERATED_CURRENT on whether it clearly improves and naturally expresses the target emotion/pose. "
                    "Set user_instruction_satisfied=true once the rendered image achieves a clear, expressive match (score >= 7); "
                    "if it still looks weak or off-target, set verdict='refine' and rewrite with cleaner, concise visual cues."
                )
            else:
                user_content += (
                    "\n\nLATEST USER FIX INSTRUCTION (MUST BE VISIBLY VERIFIED IN GENERATED_CURRENT):\n"
                    f"{clean_focus}\n"
                    "Do NOT give credit for prompt intent alone. If the rendered pixels of GENERATED_CURRENT do not satisfy this fix (treating complaints/removals as defects to remove), "
                    "set user_instruction_satisfied=false, verdict='refine', score <= 5, and rewrite using clean, natural anime positive visible-only phrasing."
                )
        elif clean_retry_critique:
            user_content += (
                "\n\nAI RETRY IMPROVEMENT FOCUS (ADVISORY — NOT A MANDATORY USER FIX; DO NOT FORCE user_instruction_satisfied=false FOR THIS ALONE):\n"
                f"{clean_retry_critique}\n"
                "Evaluate GENERATED_CURRENT objectively on its own pixels against the true target."
            )
        if not has_slot_user_instructions and has_session_directives:
            user_content += (
                "\n\nNo per-slot user fix instructions are active. "
                "Set user_instruction_satisfied=false ONLY if GENERATED_CURRENT directly violates an explicit rule in MANDATORY SESSION USER DIRECTIVES "
                "(within its stated scope, such as a banned effect or wrong framing on an SFW slot); NEVER set user_instruction_satisfied=false for ordinary expression/pose quality or minor intensity issues."
            )
        elif not has_user_instructions:
            user_content += "\n\nNo slot or session user fix instructions are active; set user_instruction_satisfied=true."
        parsed = await _run_in_queue(
            session_id,
            run_info,
            f"AI 감정 프리셋 검수 · {display_name}",
            lambda: _call_studio_llm(
                STUDIO_LLM_TASK_KEY,
                [{"role": "system", "content": system_content}, {"role": "user", "content": user_content}],
                vision_images,
                parser=lambda raw: _parse_inspect_json(raw, model_family, has_user_instructions=has_user_instructions),
                call_label=f"AI 감정 프리셋 · 비전 검수({model_family.upper()})",
                prefix_key=prefix_key,
                use_prefix_guard=False,
            ),
            prefix_key=prefix_key,
        )
        review_payload = {
            "verdict": parsed["verdict"],
            "score": parsed["score"],
            "anatomy_ok": bool(parsed.get("anatomy_ok", True)),
            "anatomy_check": str(parsed.get("anatomy_check") or ""),
            "user_instruction_satisfied": bool(parsed.get("user_instruction_satisfied", True)),
            "summary": parsed["review_summary"],
            "issues": parsed["issues"],
            "round": round_no,
        }
        if clean_focus:
            review_payload["verified_instruction"] = clean_focus
        cleaned_tags: list[str] = []
        cleaned_text = ""
        warnings: list[str] = []
        if parsed["verdict"] == "refine":
            if model_family == "moss":
                cleaned_text, warnings = await _sanitize_or_retry_moss(
                    parsed["revised_text"], char_ctx, item["name"],
                    system_content=system_content, prefix_key=prefix_key, user_prompt=user_prompt,
                )
            else:
                cleaned_tags, cleaned_text, warnings = await _sanitize_or_retry_anima(
                    parsed["revised_tags"], parsed.get("revised_text", ""), char_ctx, item["name"],
                    system_content=system_content, prefix_key=prefix_key, user_prompt=user_prompt,
                )

        def save_review(s: dict):
            target = next((it for it in s["items"] if it["id"] == item_id), None)
            if not target:
                return
            target["ai_review"] = review_payload
            for hist in target.get("history") or []:
                if hist["id"] == active_hist["id"]:
                    hist["ai_review"] = review_payload
            if (
                parsed["verdict"] == "pass"
                and review_payload["user_instruction_satisfied"]
                and review_payload["anatomy_ok"]
                and _item_prompt_snapshot(target) == _item_prompt_snapshot(item)
            ):
                target["approval"] = "approved" if target.get("approval") == "pending" else target["approval"]
            target["status"] = "ready"
            target["error"] = ""

        store._mutate_session(session_id, save_review)
        return {
            **parsed,
            "review": review_payload,
            "active_history_id": active_hist["id"],
            "cleaned_tags": cleaned_tags,
            "cleaned_text": cleaned_text,
            "warnings": warnings,
        }

    def _collect_edits(body: dict) -> list[tuple[str, str, bool]]:
        raw_edits = body.get("edits")
        if not isinstance(raw_edits, list):
            raise ValueError("반영할 수정 요청 목록을 확인하세요.")
        default_record_note = bool(body.get("record_note", True))
        dedup_edits: dict[str, tuple[str, bool]] = {}
        for entry in raw_edits:
            if not isinstance(entry, dict):
                continue
            eid = str(entry.get("item_id") or "").strip()
            einst = str(entry.get("instruction") or "").strip()
            erec = bool(entry.get("record_note", default_record_note))
            if eid and einst:
                dedup_edits[eid] = (einst, erec)
        if not dedup_edits:
            raise ValueError("반영할 수정 요청이 없습니다.")
        return [(eid, einst, erec) for eid, (einst, erec) in dedup_edits.items()]

    def _prepare_template(session: dict, raw_template) -> tuple[dict, dict]:
        if not isinstance(raw_template, dict) or prepare_generation is None:
            raise ValueError("이미지 생성 설정을 확인하세요.")
        template = copy.deepcopy(raw_template)
        template["character"] = session.get("character") or template.get("character")
        snapshot = prepare_generation(template)
        template.update(storage_group="emotion_preset_studio", storage_session=session["id"])
        return template, snapshot

    def _enqueue_messages(session: dict, mode: str, body: dict) -> dict:
        """Persist edit requests for the active run to pick up. Caller holds store.lock."""
        edits = _collect_edits(body if mode == "batch_ai_edit" else {"edits": [body]})
        known_ids = {item["id"] for item in session["items"]}
        if any(item_id not in known_ids for item_id, _, _ in edits):
            raise ValueError("수정할 슬롯을 찾을 수 없습니다.")
        raw_template = body.get("generation_job")
        regenerate = bool(body.get("regenerate", True))
        if raw_template is not None:
            # Reject unusable settings now, while the user still has the text in front of them.
            _prepare_template(session, raw_template)
        elif regenerate and mode == "batch_ai_edit":
            raise ValueError("그림체와 캐릭터, 그림 모델을 먼저 선택하세요.")
        session.setdefault("pending_messages", []).extend(
            {
                "id": uuid.uuid4().hex[:12],
                "kind": "edit",
                "item_id": item_id,
                "instruction": instruction,
                "record_note": record_note,
                "regenerate": regenerate,
                "generation_job": raw_template,
                "created_at": _now_iso(),
                "paused": False,
            }
            for item_id, instruction, record_note in edits
        )
        store._save_raw_session(session)
        return store._public_session(session)

    def _enqueue_regenerations(session: dict, body: dict) -> dict:
        """Persist plain re-renders for the active run to pick up. Caller holds store.lock."""
        raw_template = body.get("generation_job")
        if raw_template is None:
            raise ValueError("그림체와 캐릭터, 그림 모델을 먼저 선택하세요.")
        item_ids = body.get("item_ids")
        if not isinstance(item_ids, list) or not item_ids:
            raise ValueError("재생성할 슬롯을 선택하세요.")
        items = {item["id"]: item for item in session["items"]}
        messages = session.setdefault("pending_messages", [])
        waiting_ids = {m["item_id"] for m in messages if m.get("kind") == "regenerate"}
        for item_id in item_ids:
            item = items.get(item_id)
            if item is None:
                raise ValueError("재생성할 슬롯을 찾을 수 없습니다.")
            store._assert_item_not_active(session["id"], item_id)
            if item_id in waiting_ids:
                raise ValueError("이 슬롯은 이미 재생성 대기 중입니다.")
            if not _item_prompt_parts(item, session.get("model_family", "anima")):
                raise ValueError(f"{item['name']}: 표정·구도 프롬프트가 비어 있습니다. 먼저 AI 초안을 작성하세요.")
            waiting_ids.add(item_id)
            messages.append({
                "id": uuid.uuid4().hex[:12],
                "kind": "regenerate",
                "item_id": item_id,
                "instruction": "",
                "generation_job": raw_template,
                "created_at": _now_iso(),
                "paused": False,
            })
        _prepare_template(session, raw_template)
        store._save_raw_session(session)
        return store._public_session(session)

    def _resume_messages(session: dict, raw_template: dict) -> None:
        # The test target may have changed while the messages were paused.
        for message in session["pending_messages"]:
            if not message.get("applying"):
                message.update(paused=False, generation_job=raw_template)

    async def _launch_task(session_id: str, mode: str, body: dict):
        raw_template = body.get("generation_job")
        with store.lock:
            sid = store._validate_session_id(session_id)
            session = store._read_raw_session(sid)
            if mode == "resume_pending" and all(m.get("applying") for m in session.get("pending_messages") or []):
                raise ValueError("대기 중인 요청이 없습니다.")
            if sid in store.active_runs:
                if mode in {"ai_edit_item", "batch_ai_edit"}:
                    return _enqueue_messages(session, mode, body)
                if mode == "generate" and body.get("new_seed"):
                    return _enqueue_regenerations(session, body)
                if mode == "resume_pending":
                    if raw_template is None:
                        raise ValueError("그림체와 캐릭터, 그림 모델을 먼저 선택하세요.")
                    _prepare_template(session, raw_template)
                    _resume_messages(session, raw_template)
                    store._save_raw_session(session)
                    return store._public_session(session)
                raise ValueError("이미 이 작업실에서 작업이 실행 중입니다.")
            run_info = {"cancel_requested": False, "tasks": set(), "active_item_ids": set()}
            store.active_runs[sid] = run_info
            session["run_state"] = {
                "running": True,
                "cancel_requested": False,
                "stage": "작업 준비 중…",
                "current_item_id": "",
                "completed": 0,
                "total": 0,
                "error": "",
            }
            store._save_raw_session(session)

        template = None
        snapshot = None
        try:
            if mode in {"run_pipeline", "generate", "ai_edit_item", "batch_ai_edit", "resume_pending"}:
                if raw_template is not None:
                    template, snapshot = _prepare_template(session, raw_template)
                elif mode in {"run_pipeline", "generate", "resume_pending"} or (
                    mode == "batch_ai_edit" and body.get("regenerate", True)
                ):
                    raise ValueError("그림체와 캐릭터, 그림 모델을 먼저 선택하세요.")
        except Exception as exc:
            with store.lock:
                store.active_runs.pop(sid, None)
            err_msg = str(exc)
            store._mutate_session(sid, lambda s: s["run_state"].update(running=False, error=err_msg))
            raise
        if mode == "resume_pending":
            store._mutate_session(sid, lambda s: _resume_messages(s, raw_template))

        async def _execute(mode: str, body: dict, template: dict | None, snapshot: dict | None):
            child_tasks: list[asyncio.Task] = []
            try:
                cur_session = store._read_raw_session(sid)
                if mode in {"draft", "run_pipeline"} and "reference_image_names" in body:
                    normalized_ref_names = _normalize_reference_image_names(body.get("reference_image_names") or [])
                    store._mutate_session(sid, lambda s, rn=normalized_ref_names: s.__setitem__("reference_image_names", rn))
                    cur_session = store._read_raw_session(sid)
                target_ids = body.get("item_ids")
                if not isinstance(target_ids, list) or not target_ids:
                    target_ids = None
                else:
                    target_ids = [str(x) for x in target_ids]
                baseline_path = _baseline_image_path_for_character(server, cur_session.get("character", ""))
                uses_local_llm, llm_concurrency, draft_batch_size = _studio_llm_execution_policy()

                def _mark_active_items(item_ids):
                    ids = [str(x) for x in (item_ids or []) if x]
                    if not ids:
                        return
                    with store.lock:
                        run_info.setdefault("active_item_ids", set()).update(ids)

                def _unmark_active_items(item_ids):
                    ids = [str(x) for x in (item_ids or []) if x]
                    if not ids:
                        return
                    with store.lock:
                        active_set = run_info.get("active_item_ids")
                        if isinstance(active_set, set):
                            active_set.difference_update(ids)

                def _prompt_changed_since(item: dict, history_id: str) -> bool:
                    rendered = next((h for h in item.get("history") or [] if h["id"] == history_id), None)
                    return rendered is not None and (
                        _item_prompt_snapshot(item) != _item_prompt_snapshot(rendered.get("prompt_snapshot") or {})
                    )

                def _apply_refinement(item_id: str, review: dict, model_family: str) -> bool:
                    """Apply a reviewed rewrite unless the prompt was changed after the reviewed render."""
                    applied = False

                    def _mutate(s: dict):
                        nonlocal applied
                        t = next((it for it in s["items"] if it["id"] == item_id), None)
                        if not t:
                            return
                        if _prompt_changed_since(t, review["active_history_id"]):
                            t["prompt_dirty"] = True
                            return
                        applied = True
                        if model_family == "moss":
                            t["text"] = review["cleaned_text"]
                        else:
                            t["tags"] = review["cleaned_tags"]
                            t["text"] = review["cleaned_text"]
                        if review.get("revised_framing"):
                            t["framing"] = review["revised_framing"]
                        t["tag_warnings"] = review["warnings"]
                        t["prompt_dirty"] = True
                        t["status"] = "refining"

                    store._mutate_session(sid, _mutate)
                    return applied

                def _finalize_best_attempt(
                    item_id: str,
                    run_history_ids: list[str],
                    model_family: str,
                    *,
                    assistant_message: str = "",
                ) -> dict | None:
                    picked_holder: dict = {}

                    def _mutate(s: dict):
                        t = next((it for it in s["items"] if it["id"] == item_id), None)
                        if not t:
                            return
                        if _prompt_changed_since(
                            t, run_history_ids[-1] if run_history_ids else t.get("active_history_id", ""),
                        ):
                            t["prompt_dirty"] = True
                            t["status"] = "ready"
                            if assistant_message:
                                s["last_assistant_message"] = assistant_message
                            return
                        history = t.get("history") or []
                        id_set = set(run_history_ids or [])
                        candidates = [
                            h for h in history
                            if h.get("id") in id_set and isinstance(h.get("ai_review"), dict)
                        ]
                        if not candidates:
                            candidates = [h for h in history if isinstance(h.get("ai_review"), dict)]
                        if not candidates:
                            if assistant_message:
                                s["last_assistant_message"] = assistant_message
                            return
                        best = max(candidates, key=_history_quality_key)
                        best_rev = copy.deepcopy(best["ai_review"])
                        snap = best.get("prompt_snapshot") or {}
                        t["active_history_id"] = best["id"]
                        t["ai_review"] = best_rev
                        if model_family == "moss":
                            if "text" in snap:
                                t["text"] = str(snap.get("text") or "")
                        else:
                            if "tags" in snap:
                                t["tags"] = list(snap.get("tags") or [])
                            if "text" in snap:
                                t["text"] = str(snap.get("text") or "")
                        if snap.get("framing"):
                            t["framing"] = str(snap["framing"])
                        if (
                            best_rev.get("verdict") == "pass"
                            and best_rev.get("user_instruction_satisfied", True)
                            and best_rev.get("anatomy_ok", True)
                            and t.get("approval") == "pending"
                        ):
                            t["approval"] = "approved"
                        t["prompt_dirty"] = False
                        t["status"] = "ready"
                        if assistant_message:
                            s["last_assistant_message"] = assistant_message
                        picked_holder["best"] = {
                            "id": best["id"],
                            "round": int(best.get("round", 0)),
                            "score": int(best_rev.get("score", 0)),
                            "verdict": best_rev.get("verdict"),
                            "ai_review": best_rev,
                        }

                    store._mutate_session(sid, _mutate)
                    return picked_holder.get("best")

                async def _run_single_ai_edit(
                    item_id: str,
                    instruction: str,
                    *,
                    regenerate: bool,
                    update_stage: bool,
                    record_note: bool = True,
                ) -> dict:
                    cur = store._read_raw_session(sid)
                    target = next((it for it in cur["items"] if it["id"] == item_id), None)
                    if not target:
                        raise ValueError("수정할 슬롯을 찾을 수 없습니다.")
                    model_family = cur.get("model_family", "anima")
                    char_ctx = _character_context_for_prompt(server, cur.get("character", ""))
                    test_rig_context = _extract_test_rig_context(server, cur, char_ctx, template=template)
                    pose_keyword = _extract_clean_pose_hints(cur.get("items") or []).get(
                        item_id, target.get("label") or target["name"]
                    )
                    short_label = _emotion_names(cur)[1][item_id]
                    is_generic = _is_generic_redo_instruction(instruction)
                    existing_notes = _normalize_user_notes(target.get("user_notes"), limit=8)
                    updated_notes = (
                        _merge_slot_user_notes(existing_notes, instruction, limit=4)
                        if (record_note and not is_generic)
                        else list(existing_notes)
                    )
                    prior_failures = _recent_failed_attempts_for_item(target, model_family, limit=2)
                    store._mutate_session(
                        sid,
                        lambda s, iid=item_id, lbl=short_label, un=updated_notes, us=update_stage: (
                            s["run_state"].update(stage=f"AI 개별 수정 중 · {lbl}", current_item_id=iid) if us else None,
                            [it.update(status="refining", error="", user_notes=list(un)) for it in s["items"] if it["id"] == iid],
                        ),
                    )
                    vision_images = []
                    orig = target.get("original_image")
                    if isinstance(orig, dict) and orig.get("path") and Path(orig["path"]).is_file():
                        enc = _encode_banner(orig["path"], banner_text="ORIGINAL_REF | Reference emotion/pose ONLY", short_banner="ORIGINAL_REF", banner_color="#be123c")
                        if enc:
                            vision_images.append((enc[0], enc[1], "Image 1 [ORIGINAL_REF] (red top banner): Original emotion reference (expression/pose/framing only)."))
                    active_hist = next((h for h in target.get("history") or [] if h["id"] == target.get("active_history_id")), None)
                    if active_hist and Path(active_hist.get("image_path") or "").is_file():
                        enc = _encode_banner(active_hist["image_path"], banner_text="GENERATED_CURRENT | Current generated image", short_banner="GENERATED_CURRENT", banner_color="#1d4ed8")
                        if enc:
                            vision_images.append((enc[0], enc[1], f"Image {len(vision_images) + 1} [GENERATED_CURRENT] (blue top banner): Current test asset to refine."))
                    current_prompt = _format_item_prompt(target, model_family)
                    user_prompt_text = str(cur.get("user_prompt") or "").strip()
                    prompt_hash = _user_prompt_hash(user_prompt_text)
                    anima_candidates = _session_anima_candidates(cur)
                    system_content, prefix_key = _build_session_system_prompt(
                        cur, anima_candidates=anima_candidates, test_rig_context=test_rig_context,
                    )
                    notes_block = "\n".join(f"- {note}" for note in updated_notes) if updated_notes else "(none)"
                    length_rule = (
                        "Keep `text` concise (2-3 natural anime sentences, 25-50 words; replace weak or conflicting clauses; avoid 'mask'/'solid black'/'grin'/'ear-to-ear' traps and caricature exaggeration)."
                        if model_family == "moss"
                        else "Keep `tags` concise (6-12 high-signal canonical tags; front-load key cues, avoid conflicting tags or heavy weights) AND `text` concise (1-2 natural-language English sentences, ~15-40 words, reinforcing framing, connected arm bends, gaze/expression subtlety, and contact)."
                    )
                    drop_notes_rule = (
                        "\nIf the latest instruction supersedes or contradicts any earlier note in ACTIVE SLOT USER INSTRUCTIONS, "
                        "list those exact earlier note strings in top-level `\"drop_conflicting_notes\"` (otherwise `[]`)."
                        if (record_note and existing_notes)
                        else ""
                    )
                    user_content = (
                        "MODE: EDIT_SLOT\n"
                        "ANCHORED FRESH REWRITE: Keep `ORIGINAL_REF` and `Pose/Emotion Keyword` as your PRIMARY core baseline target for untouched aspects, and apply the user's adjustment cleanly on top — "
                        "either fixing drift back toward `ORIGINAL_REF`/`Pose/Emotion Keyword`, OR surgically replacing ONLY the conflicting expression/pose aspect the user asked to change. "
                        "Rewrite `text`/`tags` freshly instead of additively bolting clauses onto a bloated `Current prompt`, and NEVER combine contradictory expressions or poses into one prompt. "
                        "Interpret complaint/removal words (e.g., 'creepy, remove teeth', 'too exaggerated', 'looks weird') as defects in `GENERATED_CURRENT` to eliminate, NOT traits to add. "
                        "Discard leftover AI-invented details from prior rounds that are absent from `ORIGINAL_REF` and user instructions, and update `intent` to 1 short natural anime-grounded phrase matching the single coherent expression/pose (no hyperbole).\n"
                        "Use POSITIVE VISIBLE-ONLY phrasing: NEVER name occluded, removed, or unwanted parts just to say they are hidden or absent, and front-load the requested fix/core pose in the first sentence/first 5 tags.\n"
                        f"{length_rule}{drop_notes_rule}\n"
                        "Return ONLY the DRAFT_SLOTS JSON schema.\n\n"
                        f"Slot: id={target['id']}, name={target['name']}, label={target.get('label') or target['name']}\n"
                        f"Pose/Emotion Keyword (from filename): {pose_keyword}\n"
                        f"Current prompt:\n{current_prompt}\n\n"
                        f"ACTIVE SLOT USER INSTRUCTIONS:\n{notes_block}"
                        f"\n\nLATEST USER ADJUSTMENT INSTRUCTION:\n{instruction}"
                    )
                    if prior_failures:
                        fail_lines = ["PREVIOUS FAILED ATTEMPTS (DO NOT REPEAT THIS PHRASING — REPLACE WEAK/CONFLICTING CUES WITHOUT CARICATURE):"]
                        for idx, fa in enumerate(prior_failures, start=1):
                            p_snip = str(fa.get("prompt") or "").replace("\n", " ").strip()[:320]
                            issues_snip = "; ".join(str(x).strip() for x in (fa.get("issues") or [])[:4] if str(x).strip())
                            reason = issues_snip or str(fa.get("summary") or "").strip()[:200]
                            fail_lines.append(f"- Attempt {idx}: prompt=\"{p_snip}\" | failed because: {reason}")
                        user_content += "\n\n" + "\n".join(fail_lines)
                    parsed = await _run_in_queue(
                        sid,
                        run_info,
                        f"AI 감정 프리셋 개별 수정 · {short_label}",
                        lambda uc=user_content, vi=(vision_images or None), sc=system_content, pk=prefix_key: _call_studio_llm(
                            STUDIO_LLM_TASK_KEY,
                            [{"role": "system", "content": sc}, {"role": "user", "content": uc}],
                            vi,
                            parser=lambda raw: _parse_draft_json(raw, model_family),
                            call_label=f"AI 감정 프리셋 · 개별 수정({model_family.upper()})",
                            prefix_key=pk,
                            use_prefix_guard=False,
                        ),
                        prefix_key=prefix_key,
                    )
                    dropped_notes = parsed.get("drop_conflicting_notes") or []
                    if record_note and dropped_notes:
                        dropped_keys = {re.sub(r"\s+", " ", n).strip().casefold() for n in dropped_notes if isinstance(n, str) and n.strip()}
                        keep_key = re.sub(r"\s+", " ", instruction).strip()[:240].casefold()
                        dropped_keys.discard(keep_key)
                        updated_notes = [
                            n for n in updated_notes
                            if re.sub(r"\s+", " ", n).strip().casefold() not in dropped_keys
                        ]
                    entry = parsed["items"][0]
                    if model_family == "moss":
                        cleaned_text, warnings = await _sanitize_or_retry_moss(
                            entry["text"], char_ctx, target["name"],
                            system_content=system_content, prefix_key=prefix_key, user_prompt=user_prompt_text,
                        )
                        cleaned_tags = []
                    else:
                        cleaned_tags, cleaned_text, warnings = await _sanitize_or_retry_anima(
                            entry["tags"], entry.get("text", ""), char_ctx, target["name"],
                            system_content=system_content, prefix_key=prefix_key, user_prompt=user_prompt_text,
                        )

                    def apply_edit(s: dict):
                        t = next((it for it in s["items"] if it["id"] == item_id), None)
                        if not t:
                            return
                        if model_family == "moss":
                            t["text"] = cleaned_text
                        else:
                            t["tags"] = cleaned_tags
                            t["text"] = cleaned_text
                        if entry.get("framing"):
                            t["framing"] = entry["framing"]
                        if entry.get("intent"):
                            t["intent"] = entry["intent"]
                        t["user_notes"] = list(updated_notes)
                        t["drafted_user_prompt_hash"] = prompt_hash
                        t["tag_warnings"] = warnings
                        t["prompt_dirty"] = bool(t.get("history"))
                        t["status"] = "ready" if t.get("history") else "draft"
                        t["error"] = ""
                        if update_stage and parsed.get("assistant_message"):
                            s["last_assistant_message"] = parsed["assistant_message"]

                    store._mutate_session(sid, apply_edit)
                    if not (regenerate and template is not None and snapshot is not None):
                        return {"item_id": item_id, "label": short_label, "satisfied": True, "score": None, "attempts": 0}

                    max_attempts = max(2, min(4, int(cur.get("auto_refine_rounds", 1)) + 1))
                    short_inst = re.sub(r"\s+", " ", instruction).strip()
                    if len(short_inst) > 48:
                        short_inst = short_inst[:47] + "…"
                    failed_attempts = list(prior_failures)
                    attempt_results: list[dict] = []
                    run_history_ids: list[str] = []
                    next_round = max((int(h.get("round", 0)) for h in (target.get("history") or [])), default=-1) + 1
                    if update_stage:
                        store._mutate_session(
                            sid,
                            lambda s: s["run_state"].update(total=max_attempts, completed=0),
                        )
                    verified_ok = False
                    for attempt in range(1, max_attempts + 1):
                        if run_info.get("cancel_requested"):
                            raise asyncio.CancelledError("사용자가 중지했습니다.")
                        if update_stage:
                            store._mutate_session(
                                sid,
                                lambda s, a=attempt: s["run_state"].update(
                                    stage=f"AI 수정 반영 생성 중 · {short_label} ({a}/{max_attempts}차)",
                                    current_item_id=item_id,
                                ),
                            )
                        await _generate_one(
                            sid,
                            run_info,
                            item_id,
                            template,
                            snapshot,
                            round_no=next_round,
                            kind="manual_regen" if attempt == 1 else "auto_refine",
                            update_stage=False,
                        )
                        if run_info.get("cancel_requested"):
                            raise asyncio.CancelledError("사용자가 중지했습니다.")
                        if update_stage:
                            store._mutate_session(
                                sid,
                                lambda s, a=attempt: s["run_state"].update(
                                    stage=f"AI 수정 반영 확인 중 · {short_label} ({a}/{max_attempts}차 검수)",
                                    current_item_id=item_id,
                                ),
                            )
                        best_so_far = None
                        if attempt >= 2 and run_history_ids:
                            sess_before_inspect = store._read_raw_session(sid)
                            it_before_inspect = next((it for it in sess_before_inspect["items"] if it["id"] == item_id), None)
                            best_so_far = _best_history_attempt_summary(it_before_inspect, run_history_ids, model_family)
                        review = await _inspect_one(
                            sid,
                            run_info,
                            item_id,
                            round_no=next_round,
                            baseline_path=baseline_path,
                            update_stage=False,
                            focus_instruction=instruction if record_note else "",
                            retry_critique="" if record_note else instruction,
                            slot_user_instructions=updated_notes,
                            failed_attempts=failed_attempts,
                            best_attempt=best_so_far,
                            template=template,
                        )
                        if review.get("active_history_id"):
                            run_history_ids.append(review["active_history_id"])
                        latest_sess = store._read_raw_session(sid)
                        latest_it = next((it for it in latest_sess["items"] if it["id"] == item_id), None)
                        rev_payload = review["review"]
                        satisfied = (
                            bool(rev_payload.get("anatomy_ok", True))
                            and bool(rev_payload.get("user_instruction_satisfied", True))
                            and (rev_payload["verdict"] == "pass" or rev_payload["score"] >= 7)
                        )
                        used_text = str(latest_it.get("text") or "") if latest_it else ""
                        used_tags = list(latest_it.get("tags") or []) if latest_it else []
                        attempt_results.append({
                            "attempt": attempt,
                            "verdict": rev_payload["verdict"],
                            "score": int(rev_payload["score"]),
                            "anatomy_ok": bool(rev_payload.get("anatomy_ok", True)),
                            "satisfied": satisfied,
                            "issues": list(rev_payload.get("issues") or []),
                            "summary": rev_payload["summary"],
                        })
                        if update_stage:
                            store._mutate_session(sid, lambda s, a=attempt: s["run_state"].update(completed=a))
                        if satisfied:
                            verified_ok = True
                            msg = (
                                f"[{short_label}] {attempt}차 생성 이미지 확인 완료 — ‘{short_inst}’ 지시가 반영되었습니다 ({rev_payload['score']}/10)."
                                if record_note
                                else f"[{short_label}] {attempt}차 재보정 완료 ({rev_payload['score']}/10)."
                            )
                            if update_stage:
                                store._mutate_session(sid, lambda s, m=msg: s.__setitem__("last_assistant_message", m))
                            return {
                                "item_id": item_id,
                                "label": short_label,
                                "satisfied": True,
                                "score": int(rev_payload["score"]),
                                "attempts": attempt,
                            }
                        failed_prompt = _format_item_prompt({"tags": used_tags, "text": used_text}, model_family)
                        failed_attempts.append({
                            "prompt": failed_prompt,
                            "summary": rev_payload["summary"],
                            "issues": list(rev_payload.get("issues") or []),
                        })
                        failed_attempts = failed_attempts[-3:]
                        if attempt < max_attempts:
                            if update_stage:
                                store._mutate_session(
                                    sid,
                                    lambda s, a=attempt: s["run_state"].update(
                                        stage=f"지시 미반영 확인 · 전략 변경 재시도 ({a + 1}/{max_attempts}차)",
                                        current_item_id=item_id,
                                    ),
                                )
                            if not _apply_refinement(item_id, review, model_family):
                                break
                            next_round += 1

                    if not verified_ok and attempt_results:
                        best_entry = max(
                            attempt_results,
                            key=lambda r: (
                                int(r.get("anatomy_ok", True)),
                                int(r["verdict"] == "pass"),
                                int(r["satisfied"]),
                                r["score"],
                                r["attempt"],
                            ),
                        )
                        top_issue = (best_entry["issues"][0] if best_entry["issues"] else best_entry["summary"]) or "세부 반영 부족"
                        if len(top_issue) > 80:
                            top_issue = top_issue[:79] + "…"
                        fail_msg = (
                            f"[{short_label}] {len(attempt_results)}회 생성·검수 재시도 후에도 ‘{short_inst}’ 지시가 완전히 반영되지 않았습니다 "
                            f"(최고 {best_entry['score']}/10 · 미반영: {top_issue}). "
                            "이력에서 가장 가까운 결과를 선택하거나 프롬프트를 직접 다듬어 주세요."
                            if record_note
                            else f"[{short_label}] {len(attempt_results)}회 재보정 후에도 개선이 제한적이었습니다 "
                            f"(최고 {best_entry['score']}/10 · 남은 항목: {top_issue}). "
                            "이력에서 가장 가까운 결과를 선택하거나 프롬프트를 직접 다듬어 주세요."
                        )
                        _finalize_best_attempt(
                            item_id,
                            run_history_ids,
                            model_family,
                            assistant_message=fail_msg if update_stage else "",
                        )
                        return {
                            "item_id": item_id,
                            "label": short_label,
                            "satisfied": False,
                            "score": best_entry["score"],
                            "attempts": len(attempt_results),
                        }
                    return {"item_id": item_id, "label": short_label, "satisfied": False, "score": None, "attempts": 0}

                async def _drain_tasks(tasks: list[asyncio.Task]):
                    if not tasks:
                        return
                    try:
                        await asyncio.gather(*tasks)
                    except BaseException:
                        for t in tasks:
                            if not t.done():
                                t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        raise

                if mode == "draft":
                    await _draft_slots(
                        sid,
                        run_info,
                        target_ids,
                        append_from_text=bool(body.get("append_from_text")),
                        plan_request=str(body.get("plan_request") or "").strip(),
                        concurrency=1 if uses_local_llm else llm_concurrency,
                        batch_size=draft_batch_size,
                        template=template,
                    )
                elif mode == "ai_edit_item":
                    item_id = str(body.get("item_id") or "")
                    instruction = str(body.get("instruction") or "").strip()
                    if not instruction:
                        raise ValueError("수정 지시를 입력하세요.")
                    record_note = bool(body.get("record_note", True))
                    _mark_active_items([item_id])
                    try:
                        await _run_single_ai_edit(
                            item_id,
                            instruction,
                            regenerate=bool(body.get("regenerate", True)),
                            update_stage=True,
                            record_note=record_note,
                        )
                    finally:
                        _unmark_active_items([item_id])
                elif mode == "batch_ai_edit":
                    edits = _collect_edits(body)
                    regenerate_flag = bool(body.get("regenerate", True))
                    total = len(edits)
                    eff_concurrency = 1 if uses_local_llm else max(1, min(llm_concurrency, 3))
                    edit_sem = asyncio.Semaphore(eff_concurrency)
                    progress = {"done": 0, "ok": 0, "failed": 0}
                    _mark_active_items([eid for eid, _, _ in edits])
                    store._mutate_session(
                        sid,
                        lambda s: s["run_state"].update(
                            total=total, completed=0, stage=f"일괄 요청 반영 중 (0/{total})…",
                        ),
                    )

                    async def _do_edit(eid: str, einst: str, erec: bool):
                        try:
                            async with edit_sem:
                                if run_info.get("cancel_requested"):
                                    raise asyncio.CancelledError("사용자가 중지했습니다.")
                                await _run_single_ai_edit(
                                    eid, einst, regenerate=regenerate_flag, update_stage=False, record_note=erec,
                                )
                            progress["ok"] += 1
                        except asyncio.CancelledError:
                            raise
                        except Exception as item_exc:
                            progress["failed"] += 1
                            err_msg = str(item_exc) or "수정 요청 반영 중 오류가 발생했습니다."
                            store._mutate_session(
                                sid,
                                lambda s, iid=eid, msg=err_msg: [
                                    it.update(status="error", error=msg) for it in s["items"] if it["id"] == iid
                                ],
                            )
                        finally:
                            _unmark_active_items([eid])
                            if not run_info.get("cancel_requested"):
                                progress["done"] += 1
                                done = progress["done"]
                                store._mutate_session(
                                    sid,
                                    lambda s, d=done: s["run_state"].update(
                                        completed=d, stage=f"일괄 요청 반영 중 ({d}/{total})…",
                                    ),
                                )

                    if eff_concurrency == 1:
                        for eid, einst, erec in edits:
                            if run_info.get("cancel_requested"):
                                raise asyncio.CancelledError("사용자가 중지했습니다.")
                            await _do_edit(eid, einst, erec)
                    else:
                        child_tasks = [_track_task(run_info, asyncio.create_task(_do_edit(eid, einst, erec))) for eid, einst, erec in edits]
                        await _drain_tasks(child_tasks)
                    summary_msg = f"일괄 요청 {total}개 처리 완료 (성공 {progress['ok']} · 실패 {progress['failed']})."
                    store._mutate_session(sid, lambda s, m=summary_msg: s.__setitem__("last_assistant_message", m))
                elif mode == "generate":
                    items_to_process = [
                        it for it in cur_session["items"]
                        if (not target_ids or it["id"] in set(target_ids))
                    ]
                    if not items_to_process:
                        raise ValueError("실행할 감정 슬롯이 없습니다.")
                    total = len(items_to_process)
                    progress = {"done": 0}
                    gen_sem = asyncio.Semaphore(4)
                    _mark_active_items([it["id"] for it in items_to_process])
                    store._mutate_session(
                        sid,
                        lambda s: s["run_state"].update(total=total, completed=0, stage=f"일괄 생성 중 (0/{total})…"),
                    )

                    async def _gen_item(item_snapshot: dict):
                        item_id = item_snapshot["id"]
                        try:
                            async with gen_sem:
                                if run_info.get("cancel_requested"):
                                    raise asyncio.CancelledError("사용자가 중지했습니다.")
                                latest_it = next((it for it in store._read_raw_session(sid)["items"] if it["id"] == item_id), item_snapshot)
                                next_round = len(latest_it.get("history") or [])
                                await _generate_one(
                                    sid, run_info, item_id, template, snapshot,
                                    round_no=next_round, kind="manual_regen", update_stage=False,
                                    # A style preset may fix the seed, which would render the same image again.
                                    seed=random.SystemRandom().randint(0, 2**32 - 1) if body.get("new_seed") else None,
                                )
                        except asyncio.CancelledError:
                            raise
                        except Exception as item_exc:
                            if run_info.get("cancel_requested"):
                                raise asyncio.CancelledError("사용자가 중지했습니다.") from item_exc
                            err_msg = str(item_exc) or "슬롯 생성 중 오류가 발생했습니다."
                            store._mutate_session(
                                sid,
                                lambda s, iid=item_id, msg=err_msg: [
                                    it.update(status="error", error=msg) for it in s["items"] if it["id"] == iid
                                ],
                            )
                        finally:
                            _unmark_active_items([item_id])
                            if not run_info.get("cancel_requested"):
                                progress["done"] += 1
                                done = progress["done"]
                                store._mutate_session(
                                    sid,
                                    lambda s, d=done: s["run_state"].update(
                                        completed=d, stage=f"일괄 생성 중 ({d}/{total})…"
                                    ),
                                )

                    child_tasks = [_track_task(run_info, asyncio.create_task(_gen_item(it))) for it in items_to_process]
                    await _drain_tasks(child_tasks)
                elif mode == "inspect":
                    items_to_process = [
                        it for it in cur_session["items"]
                        if (not target_ids or it["id"] in set(target_ids))
                    ]
                    if not items_to_process:
                        raise ValueError("실행할 감정 슬롯이 없습니다.")
                    total = len(items_to_process)
                    eff_concurrency = 1 if uses_local_llm else llm_concurrency
                    progress = {"done": 0}
                    inspect_sem = asyncio.Semaphore(eff_concurrency)
                    suffix = f", LLM 동시 {eff_concurrency}" if eff_concurrency > 1 else ""
                    _mark_active_items([it["id"] for it in items_to_process])
                    store._mutate_session(
                        sid,
                        lambda s: s["run_state"].update(total=total, completed=0, stage=f"일괄 AI 검수 중 (0/{total}{suffix})…"),
                    )

                    async def _inspect_item(item_snapshot: dict):
                        item_id = item_snapshot["id"]
                        try:
                            async with inspect_sem:
                                if run_info.get("cancel_requested"):
                                    raise asyncio.CancelledError("사용자가 중지했습니다.")
                                await _inspect_one(
                                    sid, run_info, item_id,
                                    round_no=max(0, len(item_snapshot.get("history") or []) - 1),
                                    baseline_path=baseline_path,
                                    update_stage=False,
                                )
                        except asyncio.CancelledError:
                            raise
                        except Exception as item_exc:
                            err_msg = str(item_exc) or "슬롯 검수 중 오류가 발생했습니다."
                            store._mutate_session(
                                sid,
                                lambda s, iid=item_id, msg=err_msg: [
                                    it.update(status="error", error=msg) for it in s["items"] if it["id"] == iid
                                ],
                            )
                        finally:
                            _unmark_active_items([item_id])
                            if not run_info.get("cancel_requested"):
                                progress["done"] += 1
                                done = progress["done"]
                                store._mutate_session(
                                    sid,
                                    lambda s, d=done: s["run_state"].update(
                                        completed=d, stage=f"일괄 AI 검수 중 ({d}/{total}{suffix})…"
                                    ),
                                )

                    if eff_concurrency == 1:
                        for item_snapshot in items_to_process:
                            if run_info.get("cancel_requested"):
                                raise asyncio.CancelledError("사용자가 중지했습니다.")
                            await _inspect_item(item_snapshot)
                    else:
                        child_tasks = [_track_task(run_info, asyncio.create_task(_inspect_item(it))) for it in items_to_process]
                        await _drain_tasks(child_tasks)
                else:
                    # run_pipeline: dual-mode scheduler
                    #   - External API LLM: true streaming producer-consumer pipeline honoring provider max_concurrency.
                    #   - Local LLM (llm_sp): strict phase batching to avoid VRAM model swapping per image.
                    target_id_set = set(target_ids) if target_ids else None
                    plan_request = str(body.get("plan_request") or "").strip()
                    append_from_text = bool(body.get("append_from_text"))
                    has_ref_names = _normalize_studio_mode(cur_session.get("studio_mode")) == "prompt" and bool(
                        _normalize_reference_image_names(cur_session.get("reference_image_names") or [])
                    )
                    if (
                        (not cur_session["items"] and (plan_request or cur_session.get("user_prompt") or has_ref_names))
                        or (append_from_text and (plan_request or has_ref_names))
                    ):
                        created_ids = await _draft_slots(
                            sid,
                            run_info,
                            None,
                            append_from_text=True,
                            plan_request=plan_request,
                            concurrency=1,
                            batch_size=draft_batch_size,
                        )
                        cur_session = store._read_raw_session(sid)
                        if append_from_text and created_ids and not target_id_set:
                            target_id_set = set(created_ids)

                    items_to_process = [
                        it for it in cur_session["items"]
                        if (not target_id_set or it["id"] in target_id_set)
                    ]
                    if not items_to_process:
                        raise ValueError("실행할 감정 슬롯이 없습니다.")
                    max_refine = int(cur_session.get("auto_refine_rounds", 1))
                    model_family = cur_session.get("model_family", "anima")
                    current_prompt_hash = _user_prompt_hash(cur_session.get("user_prompt") or "")
                    needs_draft = [
                        it["id"] for it in items_to_process
                        if not (it.get("tags") or it.get("text"))
                        or (
                            current_prompt_hash
                            and it.get("approval") != "approved"
                            and str(it.get("drafted_user_prompt_hash") or "") != current_prompt_hash
                        )
                    ]
                    needs_draft_set = set(needs_draft)
                    already_ready = [
                        it["id"] for it in items_to_process
                        if it["id"] not in needs_draft_set
                    ]
                    total = len(items_to_process)
                    _mark_active_items([it["id"] for it in items_to_process])

                    if not uses_local_llm:
                        gen_sem = asyncio.Semaphore(4)
                        inspect_sem = asyncio.Semaphore(llm_concurrency)
                        progress = {
                            "draft_done": 0,
                            "draft_total": len(needs_draft),
                            "gen_done": 0,
                            "inspect_done": 0,
                            "completed": 0,
                            "total": total,
                        }
                        scheduled_ids: set[str] = set()

                        def _sync_parallel_stage():
                            stage = (
                                f"병렬 파이프라인 (LLM 동시 {llm_concurrency}) · "
                                f"초안 {progress['draft_done']}/{progress['draft_total']} · "
                                f"생성 {progress['gen_done']} · 검수 {progress['inspect_done']} · "
                                f"완료 {progress['completed']}/{progress['total']}"
                            )
                            store._mutate_session(
                                sid,
                                lambda s, st=stage, comp=progress["completed"], tot=progress["total"]: s["run_state"].update(
                                    stage=st, completed=comp, total=tot,
                                ),
                            )

                        async def _run_slot_pipeline(item_id: str):
                            try:
                                latest_for_round = next((it for it in store._read_raw_session(sid)["items"] if it["id"] == item_id), None)
                                round_no = max((int(h.get("round", 0)) for h in ((latest_for_round or {}).get("history") or [])), default=-1) + 1
                                refine_step = 0
                                kind = "initial" if round_no == 0 else "manual_regen"
                                run_history_ids: list[str] = []
                                while True:
                                    if run_info.get("cancel_requested"):
                                        raise asyncio.CancelledError("사용자가 중지했습니다.")
                                    async with gen_sem:
                                        if run_info.get("cancel_requested"):
                                            raise asyncio.CancelledError("사용자가 중지했습니다.")
                                        await _generate_one(
                                            sid, run_info, item_id, template, snapshot,
                                            round_no=round_no, kind=kind, update_stage=False,
                                        )
                                    progress["gen_done"] += 1
                                    _sync_parallel_stage()
                                    if run_info.get("cancel_requested"):
                                        raise asyncio.CancelledError("사용자가 중지했습니다.")
                                    async with inspect_sem:
                                        if run_info.get("cancel_requested"):
                                            raise asyncio.CancelledError("사용자가 중지했습니다.")
                                        failed_ctx = None
                                        best_so_far = None
                                        if refine_step >= 1:
                                            latest_it = next((it for it in store._read_raw_session(sid)["items"] if it["id"] == item_id), None)
                                            if latest_it:
                                                failed_ctx = _recent_failed_attempts_for_item(latest_it, model_family, limit=2)
                                                best_so_far = _best_history_attempt_summary(latest_it, run_history_ids, model_family)
                                        review = await _inspect_one(
                                            sid, run_info, item_id,
                                            round_no=round_no, baseline_path=baseline_path, update_stage=False,
                                            failed_attempts=failed_ctx, best_attempt=best_so_far, template=template,
                                        )
                                    if review.get("active_history_id"):
                                        run_history_ids.append(review["active_history_id"])
                                    progress["inspect_done"] += 1
                                    _sync_parallel_stage()
                                    if review["verdict"] != "refine" or refine_step >= max_refine:
                                        break
                                    if not _apply_refinement(item_id, review, model_family):
                                        break
                                    round_no += 1
                                    refine_step += 1
                                    kind = "auto_refine"
                                if run_history_ids:
                                    _finalize_best_attempt(item_id, run_history_ids, model_family)
                            except asyncio.CancelledError:
                                raise
                            except Exception as item_exc:
                                err_msg = str(item_exc) or "슬롯 처리 중 오류가 발생했습니다."
                                store._mutate_session(
                                    sid,
                                    lambda s, iid=item_id, msg=err_msg: [
                                        it.update(status="error", error=msg) for it in s["items"] if it["id"] == iid
                                    ],
                                )
                            finally:
                                _unmark_active_items([item_id])
                                if not run_info.get("cancel_requested"):
                                    progress["completed"] += 1
                                    _sync_parallel_stage()

                        def _schedule_slot(item_id: str):
                            if item_id in scheduled_ids or run_info.get("cancel_requested"):
                                return
                            scheduled_ids.add(item_id)
                            child_tasks.append(_track_task(run_info, asyncio.create_task(_run_slot_pipeline(item_id))))

                        async def _on_batch_ready(ready_ids: list[str]):
                            for ready_id in ready_ids:
                                _schedule_slot(ready_id)

                        def _on_draft_progress(done: int, _draft_total: int):
                            progress["draft_done"] = done
                            _sync_parallel_stage()

                        _sync_parallel_stage()
                        for ready_id in already_ready:
                            _schedule_slot(ready_id)

                        if needs_draft:
                            await _draft_slots(
                                sid,
                                run_info,
                                needs_draft,
                                concurrency=llm_concurrency,
                                batch_size=draft_batch_size,
                                on_batch_ready=_on_batch_ready,
                                update_stage=False,
                                progress_cb=_on_draft_progress,
                                template=template,
                                hold_active=True,
                            )
                            unscheduled = [iid for iid in needs_draft if iid not in scheduled_ids]
                            if unscheduled and not run_info.get("cancel_requested"):
                                def _mark_missing(s: dict, uids=set(unscheduled)):
                                    for it in s["items"]:
                                        if it["id"] in uids and it.get("status") != "error" and not (it.get("tags") or it.get("text")):
                                            it["status"] = "error"
                                            it["error"] = "AI 초안 응답에 해당 슬롯이 포함되지 않았습니다."
                                store._mutate_session(sid, _mark_missing)
                                _unmark_active_items(unscheduled)
                                progress["completed"] += len(unscheduled)
                                _sync_parallel_stage()

                        await _drain_tasks(child_tasks)
                    else:
                        # Local LLM (llm_sp): strict phase batching to avoid VRAM thrashing.
                        completed = 0
                        store._mutate_session(sid, lambda s: s["run_state"].update(total=total, completed=0))

                        if needs_draft:
                            await _draft_slots(
                                sid,
                                run_info,
                                needs_draft,
                                concurrency=1,
                                batch_size=draft_batch_size,
                                stage_prefix="1단계 일괄 초안",
                                update_stage=True,
                                template=template,
                                hold_active=True,
                            )
                        cur_session = store._read_raw_session(sid)
                        drafted_map = {it["id"]: it for it in cur_session["items"]}
                        round_ids: list[str] = []
                        for it in items_to_process:
                            latest = drafted_map.get(it["id"])
                            if latest and (latest.get("tags") or latest.get("text")):
                                round_ids.append(it["id"])
                            else:
                                if latest and latest.get("status") != "error":
                                    store._mutate_session(
                                        sid,
                                        lambda s, iid=it["id"]: [
                                            x.update(status="error", error="AI 초안 응답에 해당 슬롯이 포함되지 않았습니다.")
                                            for x in s["items"] if x["id"] == iid
                                        ],
                                    )
                                _unmark_active_items([it["id"]])
                                completed += 1
                        store._mutate_session(sid, lambda s, d=completed: s["run_state"].update(completed=d))

                        gen_sem = asyncio.Semaphore(4)
                        local_next_round: dict[str, int] = {
                            iid: max(
                                (int(h.get("round", 0)) for h in ((drafted_map.get(iid) or {}).get("history") or [])),
                                default=-1,
                            ) + 1
                            for iid in round_ids
                        }
                        local_run_histories: dict[str, list[str]] = {iid: [] for iid in round_ids}
                        refine_step = 0
                        while round_ids:
                            if run_info.get("cancel_requested"):
                                raise asyncio.CancelledError("사용자가 중지했습니다.")
                            phase_gen_label = (
                                "2단계 일괄 생성" if refine_step == 0 else f"{refine_step + 1}차 보정 일괄 생성"
                            )
                            phase_inspect_label = (
                                "3단계 일괄 AI 검수" if refine_step == 0 else f"{refine_step + 1}차 보정 일괄 AI 검수"
                            )
                            round_total = len(round_ids)
                            gen_progress = {"done": 0}
                            gen_succeeded: list[str] = []
                            store._mutate_session(
                                sid,
                                lambda s, lbl=phase_gen_label, rt=round_total: s["run_state"].update(
                                    stage=f"{lbl} (0/{rt})…"
                                ),
                            )

                            async def _batch_gen(item_id: str, rstep=refine_step, lbl=phase_gen_label, rt=round_total, gp=gen_progress, succ=gen_succeeded):
                                nonlocal completed
                                rno = local_next_round.get(item_id, 0)
                                rkind = ("initial" if rno == 0 else "manual_regen") if rstep == 0 else "auto_refine"
                                try:
                                    async with gen_sem:
                                        if run_info.get("cancel_requested"):
                                            raise asyncio.CancelledError("사용자가 중지했습니다.")
                                        await _generate_one(
                                            sid, run_info, item_id, template, snapshot,
                                            round_no=rno, kind=rkind, update_stage=False,
                                        )
                                    succ.append(item_id)
                                except asyncio.CancelledError:
                                    raise
                                except Exception as item_exc:
                                    err_msg = str(item_exc) or "슬롯 생성 중 오류가 발생했습니다."
                                    store._mutate_session(
                                        sid,
                                        lambda s, iid=item_id, msg=err_msg: [
                                            it.update(status="error", error=msg) for it in s["items"] if it["id"] == iid
                                        ],
                                    )
                                    _unmark_active_items([item_id])
                                    if not run_info.get("cancel_requested"):
                                        completed += 1
                                finally:
                                    if not run_info.get("cancel_requested"):
                                        gp["done"] += 1
                                        done = gp["done"]
                                        comp = completed
                                        store._mutate_session(
                                            sid,
                                            lambda s, d=done, c=comp, l=lbl, t=rt: s["run_state"].update(
                                                stage=f"{l} ({d}/{t})…", completed=c
                                            ),
                                        )

                            phase_gen_tasks = [_track_task(run_info, asyncio.create_task(_batch_gen(iid))) for iid in round_ids]
                            child_tasks.extend(phase_gen_tasks)
                            await _drain_tasks(phase_gen_tasks)

                            # Preserve original order for deterministic sequential local inspection
                            gen_succeeded_set = set(gen_succeeded)
                            inspect_targets = [iid for iid in round_ids if iid in gen_succeeded_set]
                            inspect_total = len(inspect_targets)
                            next_round_ids: list[str] = []
                            for idx, item_id in enumerate(inspect_targets, start=1):
                                if run_info.get("cancel_requested"):
                                    raise asyncio.CancelledError("사용자가 중지했습니다.")
                                store._mutate_session(
                                    sid,
                                    lambda s, lbl=phase_inspect_label, i=idx, rt=inspect_total: s["run_state"].update(
                                        stage=f"{lbl} ({i}/{rt})…", current_item_id=item_id
                                    ),
                                )
                                try:
                                    failed_ctx = None
                                    best_so_far = None
                                    if refine_step >= 1:
                                        latest_it = next((it for it in store._read_raw_session(sid)["items"] if it["id"] == item_id), None)
                                        if latest_it:
                                            failed_ctx = _recent_failed_attempts_for_item(latest_it, model_family, limit=2)
                                            best_so_far = _best_history_attempt_summary(latest_it, local_run_histories.get(item_id, []), model_family)
                                    cur_round_no = local_next_round.get(item_id, 0)
                                    review = await _inspect_one(
                                        sid, run_info, item_id,
                                        round_no=cur_round_no, baseline_path=baseline_path, update_stage=False,
                                        failed_attempts=failed_ctx, best_attempt=best_so_far, template=template,
                                    )
                                    if review.get("active_history_id"):
                                        local_run_histories.setdefault(item_id, []).append(review["active_history_id"])
                                    if (
                                        review["verdict"] == "refine"
                                        and refine_step < max_refine
                                        and _apply_refinement(item_id, review, model_family)
                                    ):
                                        local_next_round[item_id] = cur_round_no + 1
                                        next_round_ids.append(item_id)
                                    else:
                                        if local_run_histories.get(item_id):
                                            _finalize_best_attempt(item_id, local_run_histories[item_id], model_family)
                                        _unmark_active_items([item_id])
                                        completed += 1
                                except asyncio.CancelledError:
                                    raise
                                except Exception as item_exc:
                                    err_msg = str(item_exc) or "슬롯 검수 중 오류가 발생했습니다."
                                    store._mutate_session(
                                        sid,
                                        lambda s, iid=item_id, msg=err_msg: [
                                            it.update(status="error", error=msg) for it in s["items"] if it["id"] == iid
                                        ],
                                    )
                                    _unmark_active_items([item_id])
                                    completed += 1
                                store._mutate_session(sid, lambda s, c=completed: s["run_state"].update(completed=c))

                            round_ids = next_round_ids
                            refine_step += 1
            except BaseException:
                for t in child_tasks:
                    if not t.done():
                        t.cancel()
                if child_tasks:
                    await asyncio.gather(*child_tasks, return_exceptions=True)
                raise

        def _take_pending_or_finish(run_error: str) -> dict | None:
            """Take the oldest waiting message, or finish the run in the same locked step.

            Finding no message and ending the run must not be separable: a message accepted
            in between would never be picked up. The taken message stays stored as "applying"
            until it is finished, so stopping or a restart puts it back on hold.
            """
            with store.lock:
                current = store._read_raw_session(sid)
                _reset_active_item_statuses(current)
                run_info["active_item_ids"].clear()
                message = None
                if run_info["cancel_requested"]:
                    run_error = "작업이 중지되었습니다."
                else:
                    message = next((m for m in current.get("pending_messages") or [] if not m.get("paused")), None)
                if message is None:
                    _release_pending_messages(current)
                    current["run_state"].update(
                        running=False, cancel_requested=False, stage="", current_item_id="", error=run_error,
                    )
                    store._save_raw_session(current)
                    store.active_runs.pop(sid, None)
                    return None
                message["applying"] = True
                run_info["active_item_ids"].add(message["item_id"])
                current["run_state"].update(
                    stage="대기 요청 반영 중…", current_item_id=message["item_id"], completed=0, total=0,
                )
                store._save_raw_session(current)
                return message

        def _finish_message(message: dict, error: str = "") -> None:
            def _mutate(s: dict):
                s["pending_messages"] = [m for m in s["pending_messages"] if m["id"] != message["id"]]
                if error:
                    for it in s["items"]:
                        if it["id"] == message["item_id"]:
                            it.update(status="error", error=error)

            store._mutate_session(sid, _mutate)

        async def runner():
            run_error = ""
            try:
                if mode != "resume_pending":
                    try:
                        await _execute(mode, body, template, snapshot)
                    except Exception as exc:
                        run_error = str(exc) or "작업 실행 중 오류가 발생했습니다."
                while (message := _take_pending_or_finish(run_error)) is not None:
                    is_regeneration = message.get("kind") == "regenerate"
                    try:
                        job, job_snapshot = None, None
                        if message.get("generation_job") is not None:
                            job, job_snapshot = _prepare_template(
                                store._read_raw_session(sid), message["generation_job"],
                            )
                        if is_regeneration:
                            await _execute(
                                "generate", {"item_ids": [message["item_id"]], "new_seed": True}, job, job_snapshot,
                            )
                        else:
                            await _execute("ai_edit_item", message, job, job_snapshot)
                    except Exception as exc:
                        if run_info["cancel_requested"]:
                            # A job stopped by the user can surface as an ordinary error; keep the message.
                            raise asyncio.CancelledError("사용자가 중지했습니다.") from exc
                        request_label = "재생성" if is_regeneration else f"‘{message['instruction'][:60]}’"
                        _finish_message(message, f"{request_label} 요청 반영 실패: {exc}")
                    else:
                        _finish_message(message)
            except (asyncio.CancelledError, Exception) as exc:
                stop_msg = (
                    "작업이 중지되었습니다."
                    if isinstance(exc, asyncio.CancelledError)
                    else str(exc) or "작업 실행 중 오류가 발생했습니다."
                )
                store._mutate_session(
                    sid,
                    lambda s: (
                        s["run_state"].update(running=False, cancel_requested=False, stage="", current_item_id="", error=stop_msg),
                        _reset_active_item_statuses(s),
                        _release_pending_messages(s),
                    ),
                )
            finally:
                with store.lock:
                    store.active_runs.pop(sid, None)

        _track_task(run_info, asyncio.create_task(runner()))
        # Let the runner take its first step, which marks the items it works on, before answering.
        await asyncio.sleep(0)
        return store.get_session(sid)

    def _plan_commit(session: dict, body: dict) -> tuple[dict[str, str], list[dict]]:
        """Return the preset name of every item and the presets a save with these options writes."""
        scope_mode = str(body.get("target_mode") or "approved")
        selected_ids = set(body.get("item_ids") or [])
        model_family = session.get("model_family", "anima")
        char_ctx = _character_context_for_prompt(server, session.get("character", ""))
        prefix = str(body.get("name_prefix") or "")
        preset_names = {iid: _preset_save_name(prefix, name) for iid, name in _emotion_names(session)[1].items()}
        to_commit = []
        for item in session.get("items") or []:
            if scope_mode == "approved" and item.get("approval") != "approved":
                continue
            if scope_mode == "selected" and item["id"] not in selected_ids:
                continue
            if model_family == "moss":
                text = str(item.get("text") or "").strip()
                if not text:
                    continue
                tags_text = text
            else:
                kept, _, _ = sanitize_expression_tags(
                    item.get("tags") or [], char_ctx, user_prompt=str(session.get("user_prompt") or ""),
                )
                clean_text = str(item.get("text") or "").strip()
                parts = [*kept, *([clean_text] if clean_text else [])]
                if not parts:
                    continue
                tags_text = ", ".join(parts)
            to_commit.append({"name": preset_names[item["id"]], "tags_text": tags_text})
        return preset_names, to_commit

    def _preview_commit(session: dict, body: dict) -> dict:
        """Describe what a save would write and which existing presets share those names."""
        target_group = normalize_preset_group_name(body.get("group_name"))
        names = [entry["name"] for entry in _plan_commit(session, body)[1]]
        preset_store = SettingsPresets(Path(SOURCE_DIR))
        preset_store.load()
        existing = set(preset_store.get_tags().get("expressions") or {})
        if not body.get("overwrite", True):
            # Without overwriting, a hidden preset of the same name blocks the save as well.
            existing |= set(preset_store.load_hidden_tags().get("expressions") or {})
        conflicts = [
            {"name": name, "group": get_preset_group(preset_store.preset_groups, "expressions", name)}
            for name in names if name in existing
        ]
        return {
            "example": names[0] if names else "",
            "same_group": [entry for entry in conflicts if entry["group"] == target_group],
            "other_groups": [entry for entry in conflicts if entry["group"] != target_group],
        }

    async def endpoint(request: web.Request) -> web.Response:
        try:
            if request.method == "GET":
                session_id = request.query.get("session_id", "").strip()
                if session_id:
                    return web.json_response({"session": store.get_session(session_id)}, headers={"Cache-Control": "no-store"})
                return web.json_response({"sessions": store.list_sessions()}, headers={"Cache-Control": "no-store"})

            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("요청 형식을 확인하세요.")
            action = str(body.get("action") or "").strip()
            session_id = str(body.get("session_id") or "").strip()

            if action == "create_session":
                return web.json_response({"session": store.create_session(body), "sessions": store.list_sessions()}, headers={"Cache-Control": "no-store"})
            if action == "delete_session":
                result = store.delete_session(session_id)
                return web.json_response({**result, "sessions": store.list_sessions()}, headers={"Cache-Control": "no-store"})
            if action == "update_session":
                return web.json_response({"session": store.update_session(session_id, body), "sessions": store.list_sessions()}, headers={"Cache-Control": "no-store"})
            if action == "add_item":
                return web.json_response(store.add_item(session_id, body), headers={"Cache-Control": "no-store"})
            if action == "update_item":
                session_raw = store._read_raw_session(session_id)
                char_ctx = _character_context_for_prompt(server, session_raw.get("character", ""))
                return web.json_response({"session": store.update_item(session_id, body, char_ctx)}, headers={"Cache-Control": "no-store"})
            if action == "delete_item":
                return web.json_response({"session": store.delete_item(session_id, str(body.get("item_id") or ""))}, headers={"Cache-Control": "no-store"})
            if action == "set_approval":
                return web.json_response({"session": store.set_approval(session_id, body.get("item_ids") or [], str(body.get("approval") or "pending"))}, headers={"Cache-Control": "no-store"})
            if action == "restore_history":
                return web.json_response({"session": store.restore_history(session_id, str(body.get("item_id") or ""), str(body.get("history_id") or ""))}, headers={"Cache-Control": "no-store"})
            if action == "cancel":
                return web.json_response({"session": await _cancel_run(session_id)}, headers={"Cache-Control": "no-store"})
            if action == "cancel_pending_message":
                return web.json_response({"session": store.cancel_pending_message(session_id, str(body.get("message_id") or ""))}, headers={"Cache-Control": "no-store"})
            if action == "reset_items":
                raw_ids = body.get("item_ids")
                target_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) and raw_ids else None
                result = store.reset_items(
                    session_id,
                    scope=str(body.get("scope") or "results_and_drafts"),
                    item_ids=target_ids,
                    keep_approved=bool(body.get("keep_approved", False)),
                )
                return web.json_response(result, headers={"Cache-Control": "no-store"})
            if action in {"draft", "run_pipeline", "generate", "inspect", "ai_edit_item", "batch_ai_edit", "resume_pending"}:
                session = await _launch_task(session_id, action, body)
                return web.json_response({"session": session}, headers={"Cache-Control": "no-store"})
            if action == "preview_commit":
                session = store._read_raw_session(session_id)
                preview = await asyncio.to_thread(_preview_commit, session, body)
                return web.json_response(preview, headers={"Cache-Control": "no-store"})
            if action == "commit":
                session = store._read_raw_session(session_id)
                target_group = normalize_preset_group_name(body.get("group_name") if "group_name" in body else session.get("group_name"))
                overwrite = bool(body.get("overwrite", True))
                char_ctx = _character_context_for_prompt(server, session.get("character", ""))
                name_prefixes, emotion_names = _emotion_names(session)
                preset_names, to_commit = _plan_commit(session, body)
                if not to_commit:
                    raise ValueError("저장할 표정·구도 프리셋이 없습니다. 승인하거나 슬롯을 선택하세요.")
                preset_store = SettingsPresets(Path(SOURCE_DIR))
                commit_result = await asyncio.to_thread(
                    preset_store.save_batch_to_group,
                    "expressions",
                    to_commit,
                    target_group,
                    overwrite=overwrite,
                )
                slot_names = {item["id"]: item["name"] for item in session["items"]}

                def record_save(s: dict):
                    s["group_name"] = target_group
                    if name_prefixes and not s.get("saved_name_prefix"):
                        s["saved_name_prefix"] = name_prefixes[0]
                    for it in s["items"]:
                        if it["id"] in slot_names:
                            it["saved_name"] = {
                                "slot_name": slot_names[it["id"]], "emotion_name": emotion_names[it["id"]],
                            }

                store._mutate_session(session_id, record_save)
                if getattr(server, "asset_mode", None) is not None:
                    server.asset_mode.load_tags()
                image_result = await asyncio.to_thread(
                    server.asset_mode.import_studio_images,
                    [
                        {
                            "source_path": hist.get("image_path") or "",
                            "history_id": hist["id"],
                            "expression": preset_names[item["id"]],
                            "label": emotion_names[item["id"]],
                            "is_active": hist["id"] == item.get("active_history_id"),
                        }
                        for item in session.get("items") or []
                        for hist in item.get("history") or []
                    ],
                    session["id"],
                    server.asset_mode.get_tags().get("characters") or {},
                )
                chain_result = None
                if body.get("create_chain_preset"):
                    chain_name = str(body.get("chain_name") or target_group or session.get("name") or "").strip()
                    if not chain_name:
                        raise ValueError("체인 프리셋 이름을 입력하세요.")
                    all_tags = server.asset_mode.get_tags() if getattr(server, "asset_mode", None) else {}
                    expr_map = all_tags.get("expressions") or {}
                    # Applied tags travel with the label, so the outfit is added once and never looked up again.
                    outfit_fields = {
                        "outfit": char_ctx["labels"]["outfit"],
                        "raw_outfit_tags": list(char_ctx["values"].get("raw_outfit_tags") or []),
                    } if char_ctx.get("labels") else {}
                    chain_slots = []
                    for preset_name in commit_result["saved_names"]:
                        chain_slots.append({
                            **outfit_fields,
                            "character": session.get("character", ""),
                            "asset_style_preset_id": session.get("style_preset_id", ""),
                            "expression": preset_name,
                            "raw_expression_tags": list(expr_map.get(preset_name) or []),
                        })
                    chain_store = ChainPresetMode(
                        str(data_root(SOURCE_DIR) / "chain_presets"),
                        str(data_root(SOURCE_DIR) / "backups"),
                    )
                    chain_result = await asyncio.to_thread(
                        chain_store.save_preset, chain_name, chain_slots, 1, overwrite=overwrite,
                    )
                return web.json_response(
                    {
                        **commit_result,
                        "asset_images": image_result,
                        "chain_preset": chain_result,
                        "session": store.get_session(session_id),
                    },
                    headers={"Cache-Control": "no-store"},
                )
            raise ValueError(f"지원하지 않는 요청입니다: {action}")
        except (ValueError, TypeError, OSError, KeyError) as exc:
            return web.json_response({"error": str(exc)}, status=400, headers={"Cache-Control": "no-store"})

    async def upload(request: web.Request) -> web.Response:
        try:
            reader = await request.multipart()
            session_id = ""
            files: list[tuple[str, bytes]] = []
            total_bytes = 0
            async for part in reader:
                if part.name == "session_id":
                    session_id = (await part.text()).strip()
                elif part.name == "image":
                    if len(files) >= MAX_UPLOAD_BATCH_IMAGES:
                        raise ValueError(f"한 번에 최대 {MAX_UPLOAD_BATCH_IMAGES}장까지 업로드할 수 있습니다.")
                    chunks = []
                    size = 0
                    while True:
                        chunk = await part.read_chunk(64 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > MAX_UPLOAD_IMAGE_BYTES:
                            raise ValueError("이미지 한 장은 12MB를 넘을 수 없습니다.")
                        if total_bytes + size > MAX_UPLOAD_BATCH_BYTES:
                            raise ValueError("업로드 이미지 전체 크기는 120MB를 넘을 수 없습니다.")
                        chunks.append(chunk)
                    raw = b"".join(chunks)
                    if raw:
                        total_bytes += len(raw)
                        files.append((part.filename or f"emotion_{len(files) + 1}.png", raw))
            if not session_id:
                raise ValueError("작업실 세션을 먼저 선택하세요.")
            result = await asyncio.to_thread(store.add_uploaded_originals, session_id, files)
            return web.json_response(result, headers={"Cache-Control": "no-store"})
        except (ValueError, TypeError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400, headers={"Cache-Control": "no-store"})

    async def image(request: web.Request) -> web.Response:
        try:
            path = store.resolve_image_path(
                request.query.get("session_id", ""),
                request.query.get("kind", ""),
                request.query.get("id", ""),
            )
            return web.FileResponse(path, headers={"Cache-Control": "no-store"})
        except (ValueError, OSError):
            raise web.HTTPNotFound()

    server.app.router.add_get("/api/asset/emotion-preset-studio", endpoint)
    server.app.router.add_post("/api/asset/emotion-preset-studio", endpoint)
    server.app.router.add_post("/api/asset/emotion-preset-studio/upload", upload)
    server.app.router.add_get("/api/asset/emotion-preset-studio/image", image)
