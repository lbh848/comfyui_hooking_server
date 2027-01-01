"""Closed vocabulary for DETAIL-MANGA layered page planning.

The model selects small enum values; the server turns them into the concrete
MOSS captions. Keeping the wording here means the planning response stays
short and the parser is the only place that knows the projected phrases.
"""

import math
import re

PAGE_HIERARCHY = ("balanced", "asymmetric", "dominant_panel")
PAGE_FLOW = ("linear", "diagonal", "layered", "radial")
PAGE_BOUNDARIES = ("touching", "separated", "overlapping", "mixed")
SHARED_DIVIDER_PREFIX = "A single solid black"
SHARED_DIVIDER_NEGATIVE = ("white gutters", "gaps between panels",
                           "double panel borders", "white page margins")
BOUNDARY_PHRASES = {
    "touching": ("Full color manga, {panel_count} abutting borderless image regions fill one page. "
                 "Adjoining views meet directly at a single black ink line."),
    "separated": "Panels are separated by deliberate white gutters.",
    "overlapping": "Panel frames overlap with clear foreground order.",
    "mixed": "Use shared dividers and selective overlaps; gaps only at planned pauses.",
}
PANEL_SHAPE = ("regular", "wide", "tall", "inset", "irregular", "diagonal",
               "borderless")
# Still parsed for saved plans, but contours are now offered only as ``frame_contour``.
LEGACY_PANEL_SHAPE = ("irregular", "diagonal")
PANEL_FRAME_CONTOUR = ("straight", "slanted_top", "slanted_bottom", "slanted_side", "tapered")
# Drawn like a slash and a backslash, for horizontal and vertical edges alike.
PANEL_SLANT_DIRECTION = ("rising", "falling")
PANEL_EDGE = ("top", "right", "bottom", "left")
PANEL_CAMERA_DISTANCE = ("extreme_close_up", "close_up", "medium", "wide")
PANEL_CAMERA_ANGLE = ("eye_level", "high_angle", "low_angle", "side_view",
                      "overhead", "dutch_angle")
PANEL_FOCUS = ("deep_focus", "shallow_focus", "selective_focus")
ACTOR_PANEL_RELATION = ("breaks_border", "spans_adjacent_panels",
                        "page_foreground_overlay")
_ACTOR_COVERAGE_CUES = frozenset({
    "completely nude",
    "nude",
    "topless",
    "shirtless",
    "bottomless",
})
_ACTOR_GARMENT_CUE_RE = re.compile(
    r"\b("
    r"(?:(?:white|black|dark|light|red|blue|navy|green|gray|grey|brown|pink|beige|cream|yellow|purple|crimson|silver|gold|plaid|striped)(?:-(?:white|black|dark|light|red|blue|navy|green|gray|grey|brown|pink|beige|cream|yellow|purple|crimson|silver|gold))?\s+){1,2}"
    r"(?:(?:high-collar|high-collared|cross-collar|wide-sleeved|long-sleeved|sleeveless|hooded|padded|long|short|loose|fitted|martial|sect|scholar['’]s|inner|outer|hemp|silk|linen|cotton|wool|fur-trimmed|gold-trimmed|embroidered)\s+){0,3}"
    r"(?:t[\s-]?shirt|shirt|blouse|sweater|vest|cardigan|hoodie|jacket|blazer|coat|dress|skirt|pants|jeans|shorts|uniform|kimono|qipao|cloak|cape|tunic|robes?|apron|bra|panties)"
    r"|completely\s+nude|(?<!-)nude(?![\s-]+(?:lipstick|lips?|nails?|polish|heels?|shoes?|pantyhose|stockings?|tights?|bra|panties|lingerie|dress|skirt|shirt|top|blouse|coat|jacket|tone|colou?r(?:ed)?|shade|beige|pink|brown|palette)\b)|topless|shirtless|bottomless"
    r")\b",
    re.IGNORECASE,
)
BALLOON = ("oval", "angular", "narration", "thought", "trembling", "shout",
           "explicit", "soft")
BALLOON_TAIL = (
    "down", "up", "left", "right",
    "down_left", "down_right", "up_left", "up_right",
    "none",
)
BALLOON_TAIL_PHRASES = {
    "down": "down",
    "up": "up",
    "left": "left",
    "right": "right",
    "down_left": "down-left",
    "down_right": "down-right",
    "up_left": "up-left",
    "up_right": "up-right",
}
_TAIL_COMPASS = (
    "left", "up_left", "up", "up_right",
    "right", "down_right", "down", "down_left",
)
_ACTOR_GENDER_RE = re.compile(
    r"\b(1girl|1female|1woman|1boy|1male|1man|2girls|2boys|multiple girls|multiple boys)\b",
    re.IGNORECASE,
)
_ACTOR_GENDER_NOUN = {
    "1girl": "girl",
    "1female": "woman",
    "1woman": "woman",
    "1boy": "boy",
    "1male": "man",
    "1man": "man",
    "2girls": "girls",
    "2boys": "boys",
    "multiple girls": "girls",
    "multiple boys": "boys",
}
_ACTOR_NATURAL_GENDER_RE = re.compile(
    r"\b(old\s+women|old\s+woman|old\s+men|old\s+man|girls|girl|women|woman|boys|boy|men|man|people|person)\b",
    re.IGNORECASE,
)
_ACTOR_BIOLOGICAL_GENDER_RE = re.compile(
    r"\b(female|male)\b",
    re.IGNORECASE,
)
_FEMALE_NOUNS = {"girl", "girls", "woman", "women"}
_MALE_NOUNS = {"boy", "boys", "man", "men"}
_HAIR_COLOR = (
    r"(?:blonde|blond|black|brown|white|gray|grey|silver|gold|golden|red|blue|green|"
    r"pink|purple|violet|orange|yellow|aqua|teal|platinum|chestnut|auburn|ginger|raven|"
    r"crimson|emerald|indigo|lavender|magenta|cyan)"
)
# "pale-gray", "dark brown", "silver-white": up to two shades before the color itself.
_HAIR_TONE = (
    r"(?:(?:light|dark|pale|deep|bright|pastel|ash|strawberry|sandy|jet|snow|reddish|silvery|"
    + _HAIR_COLOR + r")[\s-]+){0,2}" + _HAIR_COLOR
)
_HAIR_CUT = r"(?:bob(?:[\s-]cut)?|(?:hime|pixie|bowl|wolf)[\s-]cut)"
_HAIR_STYLE = (
    rf"(?:{_HAIR_CUT}|"
    r"very|short|long|medium|(?:shoulder|waist|chin)[\s-]length|straight|wavy|curly|spiky|"
    r"messy|tousled|shaggy|loose|unbound|tied(?:-back)?|swept-back|slicked-back|braided|"
    r"(?:close-)?cropped|cut|thick|silky)"
)
# Hair itself, not "hair ribbons" or another accessory named after it.
_HAIR_WORD = (
    r"hair\b(?![\s-]*(?:ribbon|tie|clip|pin|ornament|accessory|accessorie|band|bow|net|comb|cord|"
    r"flower|bead|jewel|scrunchie|ring|tube)s?\b)"
)
_ACTOR_HAIR_RE = re.compile(
    rf"\b({_HAIR_TONE})\s+(?:{_HAIR_STYLE}\s+){{0,3}}"
    rf"(?:{_HAIR_WORD}|{_HAIR_CUT}\b(?![\s-]+(?:cut[\s-]+)?hair\b)"
    r"|twin\s+braids\b|twin[\s-]?tails\b|ponytail\b|pigtails\b|(?:side)?locks\b)",
    re.IGNORECASE,
)
# Fallback when no hair color is stated. Bare strands may be thread or trim, so they must lie
# on a face; the match ends before the face word so its owner can be checked.
_ACTOR_STRANDS_RE = re.compile(
    rf"\b({_HAIR_TONE})\s+(?:{_HAIR_STYLE}\s+){{0,3}}"
    r"strands\s+(?:(?!of\b)\w+\s+){1,3}(?:his|her|their)\s+(?=(?:cheek|temple|brow|forehead|face|eye)s?\b)",
    re.IGNORECASE,
)
# "the grey-haired man": trusted only right before the noun that names the actor.
_ACTOR_HAIRED_RE = re.compile(rf"\b({_HAIR_TONE})-haired\s+(?:[\w-]+\s+){{0,2}}$", re.IGNORECASE)
# A tag list may split one hair tag in two; the color must be a whole tag, not "eyes blue, long hair".
_ACTOR_SPLIT_HAIR_RE = re.compile(
    rf"(?:^|,|\b(?:with|has|having)\b)\s*({_HAIR_TONE})\s*,\s*(?:{_HAIR_STYLE}\s+){{1,4}}{_HAIR_WORD}",
    re.IGNORECASE,
)
_ACTOR_OWNER_RE = re.compile(
    r"\b(his|her|[\w-]+['’]s)\s+"
    r"(?:(?!(?:with|in|and|of|on|at|against|under|over|behind|wearing|his|her)\b)[\w-]+\s+){0,3}$",
    re.IGNORECASE,
)
# The noun phrase before a gender noun: "the tall, lean " or, in tag lists, a bare "young ".
_NOUN_PHRASE_RE = re.compile(
    r"\b(?:the|an?|another)\s+(?:(?!(?:the|an?|another)\b)[\w'’-]+,?\s+){0,6}$", re.IGNORECASE)
_BARE_NOUN_PHRASE_RE = re.compile(
    r"(?:^|[.!?;:,])\s*(?:(?!(?:with|in|and|of|on|at|to|by|against|under|over|behind|beside|near|"
    r"towards?|from|as|while|around|between|\w+ing)\b)[\w'’-]+\s+){0,3}$",
    re.IGNORECASE,
)
# "A close-up of the woman" and "She is a tall woman" name the actor despite the words before.
_ACTOR_LEAD_RE = re.compile(
    r"(?:\b(?:close-?up|shot|view|portrait|profile|silhouette)\s+of|\b(?:he|she)\s+is|(?:^|[.!?;:,]\s*)only)\s*$",
    re.IGNORECASE,
)
# "the man with black hair" / "a woman in a red coat": the noun wearing what follows.
_BEARER_RE = re.compile(
    r"\b(girls?|wom[ae]n|boys?|m[ae]n)\s+(?:with|in|wearing)\s+(?:[\w'’-]+\s+){0,4}$", re.IGNORECASE)
_BODY_PART = (
    r"(?:hair|head|face|eye|eyebrow|brow|cheek|lip|mouth|smile|jaw|chin|neck|shoulder|arm|hand|finger|chest|breast|"
    r"back|torso|body|leg|knee|foot|feet|toe|gaze|expression)"
)
_NOT_A_ROLE_RE = re.compile(
    rf"{_BODY_PART}s?|\w+ly|\w+ing|left|right|center|side|edge|frame|panel|scene|view|shot|camera|"
    rf"light|shadow|fire|cloak|sleeve|cuff|boot|low|{_HAIR_COLOR}",
    re.IGNORECASE,
)
_NOT_IN_ROLE_PHRASE = (
    rf"(?!(?:with|in|and|or|of|on|at|to|by|against|under|over|behind|beside|near|towards?|from|as|while|"
    rf"around|between|up|down|the|an?|his|her|their|other|one|two|three|few|is|are|{_BODY_PART}s?)\b)"
)
# "the stocky middle-aged forester sits", "the knight's jaw": a common noun acting as the subject.
_ACTOR_ROLE_RE = re.compile(
    rf"(?:^|[,:]\s*)(?:[Tt]he|[Aa]n?)\s+((?:{_NOT_IN_ROLE_PHRASE}[\w'’-]+,?\s+){{0,6}}?){_NOT_IN_ROLE_PHRASE}([a-z]+)"
    rf"(?:['’]s\s+(?:(?!(?:his|her|the)\b)[\w-]+\s+){{0,3}}(?={_BODY_PART}s?\b)"
    rf"|(?:\s+(?:\w+ly|just|half))?\s+(?=(?!(?:{_BODY_PART}|boot|shoe|sock|glove|sleeve|robe)s\b)[a-z-]+(?<![su])s\b|with\b|who\b|in\b|under\b))"
)
# A clause that already has a subject: "Her face fills the frame, the gold tiara glints".
_EARLIER_SUBJECT_RE = re.compile(r"(?:^|[,:]\s*)(?:his|her|this)\b|\b(?:he|she)\b", re.IGNORECASE)
_GENDERED_ROLE_RE = re.compile(
    r"[a-z]+(woman|girl)|(?!(?:hu|sha|ger|ro|nor)man\b|tomboy\b)[a-z]+(?:man|boy)")
_CHILD_RE = re.compile(r"\b(?:child|kid|toddler|teen\w*|little)\b", re.IGNORECASE)
_SUBJECT_PRONOUN_RE = re.compile(r"(?:^|[.!?;,]\s*)(he|she)\b", re.IGNORECASE)
# Pronouns that point back at the subject; "strokes her cheek" may be about someone else.
_OWN_PRONOUN_RE = re.compile(
    r"\b(himself|herself)\b|(?:[.!?;,]|\bwith|\b(?:inclines|bows|cocks|ducks|hunches|squares|shifts|"
    r"leans|twists|narrows|furrows))\s+(his|her)\s+[\w-]",
    re.IGNORECASE,
)
# Every pronoun except a plain object ("toward her,", "meeting hers"), which can only be someone else.
_NON_OBJECT_PRONOUN_RE = re.compile(
    r"\b(he|she|his|himself|herself|her(?=\s+(?!(?:in|on|at|with|and|as|from|to|while|over|by)\b)[\w-]))\b",
    re.IGNORECASE,
)
# Only the opening clause places the actor itself; later ones often place a limb or a prop.
_ACTOR_POSITION_RE = re.compile(
    r"^\s*(?:on|at|in)\s+(?:the\s+)?(?:(?:far|lower|upper)[\s-]+)?"
    r"(left|right|center|centre|foreground|background)"
    r"(?:\s+(?:side|half))?(?:\s+of\s+the\s+(?:frame|panel|page|image|scene))?\s*,",
    re.IGNORECASE,
)
_ACTOR_POSITION_PHRASES = {
    "left": "on the left",
    "right": "on the right",
    "center": "in the center",
    "centre": "in the center",
    "foreground": "in the foreground",
    "background": "in the background",
}

SHAPE_PHRASES = {
    "regular": "rectangular",
    "wide": "wide rectangular",
    "tall": "tall vertical rectangular",
    "inset": "superimposed inset frame",
    "irregular": "irregular quadrilateral",
    "diagonal": "trapezoid with a slanted edge",
    "borderless": "borderless",
}
# A contoured outline replaces the "rectangular" wording but keeps the panel's proportions.
# Insets are absent on purpose: they always stay plain rectangles.
CONTOUR_SHAPE_PREFIXES = {"regular": "", "wide": "wide ", "tall": "tall vertical "}
CAMERA_DISTANCE_PHRASES = {
    "extreme_close_up": "extreme close-up",
    "close_up": "close-up",
    "medium": "medium shot",
    # "wide shot" is forbidden by the project camera policy.
    "wide": "wide framing",
}
CAMERA_ANGLE_PHRASES = {
    "eye_level": "eye level",
    "high_angle": "high angle",
    "low_angle": "low angle",
    "side_view": "side view",
    "overhead": "overhead view",
    "dutch_angle": "dutch angle",
}
FOCUS_PHRASES = {
    "deep_focus": "deep focus",
    "shallow_focus": "shallow focus",
    "selective_focus": "selective focus",
}
_BALLOON_FINISH = (
    "translucent off-white fill with the underlying background faintly visible "
    "through it, variable-width pen strokes, fine ink grain"
)
BALLOON_PHRASES = {
    # Keep the existing enum for saved plans; describe a drawn contour rather
    # than a geometric ellipse. Ink texture alone leaves the silhouette smooth.
    "oval": "semi-transparent asymmetric freehand speech balloon, uneven rounded contour, " + _BALLOON_FINISH,
    "angular": "semi-transparent angular freehand balloon, " + _BALLOON_FINISH,
    "narration": "semi-transparent hand-drawn rectangular text box, " + _BALLOON_FINISH,
    "thought": ("semi-transparent uneven cloud thought balloon with a small circle trail, "
                + _BALLOON_FINISH),
    "trembling": "semi-transparent trembling freehand balloon, broken wavy contour, " + _BALLOON_FINISH,
    "shout": "semi-transparent uneven hand-drawn starburst balloon, " + _BALLOON_FINISH,
    "explicit": "semi-transparent soft torn freehand balloon, " + _BALLOON_FINISH,
    "soft": "semi-transparent soft asymmetric freehand balloon, uneven rounded contour, " + _BALLOON_FINISH,
}
_TAILED_BALLOONS = {"oval", "angular", "trembling", "shout", "explicit", "soft"}


def normalize_choice(value, allowed: tuple[str, ...], default: str, field: str) -> str:
    """Return a canonical enum value, falling back to ``default`` with a log."""
    candidate = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if candidate in allowed:
        return candidate
    if candidate:
        print(f"[MANGA_VOCAB] 알 수 없는 {field} 값, 기본값 사용: "
              f"value={value!r}, default={default!r}")
    return default


def slant_phrase(slant_direction: str, *, vertical: bool) -> str:
    """Name a slanted edge's direction identically for both neighbors and their divider."""
    rising = slant_direction == "rising"
    if vertical:
        return f"with its top end further {'right' if rising else 'left'} than its bottom end"
    return ("from lower left to upper right" if rising
            else "from upper left to lower right")


def _frame_shape_phrase(shape: str, slanted_edges: dict[str, str]) -> str:
    """Describe a panel outline from its shape and slanted edges."""
    prefix = CONTOUR_SHAPE_PREFIXES.get(shape)
    if prefix is None or not slanted_edges:
        return SHAPE_PHRASES.get(shape, SHAPE_PHRASES["regular"])
    outline = "trapezoid" if len(slanted_edges) == 1 else "irregular quadrilateral"
    phrase = f"{prefix}{outline} outline with " + " and ".join(
        f"its {edge} edge slanting {slant_phrase(slant_direction, vertical=edge in ('left', 'right'))}"
        for edge, slant_direction in slanted_edges.items())
    # Two parallel side edges leave the width unchanged, so only an unambiguous change is stated.
    wider_at_top = {(edge == "right") == (slant_direction == "rising")
                    for edge, slant_direction in slanted_edges.items() if edge in ("left", "right")}
    if len(wider_at_top) == 1:
        phrase += f", so this panel is {'wider' if wider_at_top.pop() else 'narrower'} at the top than at the bottom"
    return phrase


def panel_caption(number: int, panel: dict, *, shape: str,
                  camera_distance: str, camera_angle: str, focus: str,
                  shared_dividers: bool = False,
                  slanted_edges: dict[str, str] | None = None) -> str:
    """Compose the deterministic MOSS panel caption from the enums.

    ``slanted_edges`` maps each slanted edge to its ``PANEL_SLANT_DIRECTION``.
    """
    shape_phrase = _frame_shape_phrase(shape, slanted_edges or {})
    border = "no border, no gutter" if shape == "borderless" else "thin black border"
    camera = ", ".join(part for part in (
        CAMERA_DISTANCE_PHRASES.get(camera_distance, CAMERA_DISTANCE_PHRASES["medium"]),
        CAMERA_ANGLE_PHRASES.get(camera_angle, CAMERA_ANGLE_PHRASES["eye_level"]),
        FOCUS_PHRASES.get(focus, FOCUS_PHRASES["deep_focus"]),
    ) if part)
    instruction = str(panel.get("instruction") or "").strip()
    if shared_dividers and shape not in {"borderless", "inset"}:
        # A closed border on EVERY panel encourages two strokes with a white
        # strip between them, even when their model-authored bboxes touch.
        parts = [f"PANEL {number}. REGION: {shape_phrase}, edge-to-edge artwork "
                 "bounded by shared dividing strokes."]
    else:
        parts = [f"PANEL {number}. FRAME: {shape_phrase}, {border}."]
    if camera:
        parts.append(camera + ".")
    if instruction:
        parts.append(instruction)
    return " ".join(parts)


def _clip_bbox_to_panel(actor_bbox, panel_bbox):
    if not panel_bbox or len(panel_bbox) != 4:
        return actor_bbox
    y0 = max(actor_bbox[0], panel_bbox[0])
    x0 = max(actor_bbox[1], panel_bbox[1])
    y1 = min(actor_bbox[2], panel_bbox[2])
    x1 = min(actor_bbox[3], panel_bbox[3])
    if y1 > y0 and x1 > x0:
        return [y0, x0, y1, x1]
    return actor_bbox


def _actor_head_anchor(bbox, camera_distance: str = "medium") -> tuple[float, float]:
    y0, x0, y1, x1 = (float(value) for value in bbox)
    distance = str(camera_distance or "medium").strip().lower().replace("-", "_").replace(" ", "_")
    head_ratio = 0.40 if distance in ("extreme_close_up", "close_up") else 0.22
    return (x0 + x1) / 2.0, y0 + (y1 - y0) * head_ratio


def _point_in_bbox(point: tuple[float, float], bbox) -> bool:
    return (float(bbox[1]) <= point[0] <= float(bbox[3])
            and float(bbox[0]) <= point[1] <= float(bbox[2]))


def resolve_balloon_tail(
    balloon_bbox,
    speaker_bbox,
    *,
    fallback_tail: str = "none",
    camera_distance: str = "medium",
    panel_bbox=None,
) -> str:
    """Compute an 8-direction balloon tail from the balloon to the speaker's head."""
    fallback = normalize_choice(fallback_tail, BALLOON_TAIL, "none", "tail")
    if not balloon_bbox or not speaker_bbox:
        return fallback
    clipped = _clip_bbox_to_panel(speaker_bbox, panel_bbox)
    bx = (float(balloon_bbox[1]) + float(balloon_bbox[3])) / 2.0
    by = (float(balloon_bbox[0]) + float(balloon_bbox[2])) / 2.0
    anchor = _actor_head_anchor(clipped, camera_distance)
    if _point_in_bbox(anchor, balloon_bbox):
        anchor = (
            (float(clipped[1]) + float(clipped[3])) / 2.0,
            (float(clipped[0]) + float(clipped[2])) / 2.0,
        )
    dx = anchor[0] - bx
    dy = anchor[1] - by
    if math.hypot(dx, dy) < 16.0:
        return fallback
    angle = math.degrees(math.atan2(dy, dx))
    return _TAIL_COMPASS[int(math.floor((angle + 202.5) / 45.0)) % 8]


def _actor_sex(noun: str) -> str:
    last_word = noun.split()[-1]
    return "female" if last_word in _FEMALE_NOUNS else "male" if last_word in _MALE_NOUNS else ""


def _opens_clause(text: str, start: int) -> bool:
    """Return whether the noun at ``start`` heads a clause, as an actor does and "beside the man" does not."""
    before = text[:start]
    phrase_match = _NOUN_PHRASE_RE.search(before)
    if not phrase_match:
        return bool(_BARE_NOUN_PHRASE_RE.search(before))
    if re.search(r"\b(?:an)?other\b", phrase_match.group(0), re.IGNORECASE):
        return False
    lead = before[:phrase_match.start()].rstrip()
    return not lead or lead[-1] in ".!?;:," or bool(_ACTOR_LEAD_RE.search(lead))


def _own_noun_match(text: str):
    """Return the first gender noun that names the actor rather than someone near them."""
    return next((match for match in _ACTOR_NATURAL_GENDER_RE.finditer(text)
                 if _opens_clause(text, match.start())), None)


def _role_match(text: str):
    """Return the role noun ("forester", "knight") that is the subject of the opening sentence."""
    opening = re.split(r"[.!?;]", text, maxsplit=1)[0]
    return next((match for match in _ACTOR_ROLE_RE.finditer(opening)
                 if not _EARLIER_SUBJECT_RE.search(opening[:match.start()])
                 and not _NOT_A_ROLE_RE.fullmatch(match.group(2))
                 and not _ACTOR_NATURAL_GENDER_RE.fullmatch(match.group(2))), None)


def _pronoun_sex(text: str) -> str:
    """Return the actor's sex when the pronouns can only be the actor's own, else an empty string."""
    def sexes(pattern) -> set[str]:
        return {"male" if next(filter(None, match.groups())).lower() in ("he", "his", "himself") else "female"
                for match in pattern.finditer(text)}

    subject_sexes = sexes(_SUBJECT_PRONOUN_RE)
    if len(subject_sexes) == 1:
        return subject_sexes.pop()
    own_sexes = sexes(_OWN_PRONOUN_RE)
    others = {_actor_sex(match.group(1).lower()) for match in _ACTOR_NATURAL_GENDER_RE.finditer(text)}
    all_sexes = sexes(_NON_OBJECT_PRONOUN_RE)
    if len(all_sexes) != 1 or all_sexes & others:
        return ""
    # With only a man nearby, "her" cannot be his, so any "her" is the actor's.
    return all_sexes.pop() if own_sexes or others in ({"male"}, {"female"}) else ""


def _natural_actor_noun(text: str) -> tuple[str, int | None]:
    """Return the actor's noun in prose and where it stands; the noun is empty when unstated."""
    own_match, role_match = _own_noun_match(text), _role_match(text)
    if own_match and role_match and own_match.start() < role_match.start(2):
        role_match = None
    first_match = own_match or _ACTOR_NATURAL_GENDER_RE.search(text)
    first_noun = " ".join(first_match.group(1).lower().split()) if first_match else ""
    if own_match and not role_match:
        return first_noun, own_match.start()
    role = role_match.group(2) if role_match else ""
    gendered_role = _GENDERED_ROLE_RE.fullmatch(role)
    if gendered_role:
        sex = "female" if gendered_role.group(1) else "male"
    else:
        sex = _pronoun_sex(text[role_match.end(2):] if role_match else text)
    if own_match and sex in ("", _actor_sex(first_noun)):
        return first_noun, own_match.start()
    if sex:
        if not role_match:
            for match in _ACTOR_NATURAL_GENDER_RE.finditer(text):
                if _actor_sex(match.group(1).lower()) == sex:
                    return " ".join(match.group(1).lower().split()), match.start()
        young = bool(role_match and _CHILD_RE.search(role_match.group(0)))
        noun = ("girl" if young else "woman") if sex == "female" else ("boy" if young else "man")
        return noun, role_match.start(2) if role_match else None
    biological_match = _ACTOR_BIOLOGICAL_GENDER_RE.search(text)
    if role and not (biological_match and _opens_clause(text, biological_match.start())):
        return role, role_match.start(2)
    return first_noun, first_match.start() if first_match else None


def _belongs_to_another(text: str, start: int, noun: str) -> bool:
    """Return whether the phrase at ``start`` is possessed by someone other than the actor."""
    bearer_match = _BEARER_RE.search(text[:start])
    if bearer_match and not _opens_clause(text, bearer_match.start()) and (
        _actor_sex(bearer_match.group(1).lower()) != _actor_sex(noun) or _own_noun_match(text)
    ):
        return True
    owner_match = _ACTOR_OWNER_RE.search(text[:start])
    if not owner_match:
        return False
    owner = owner_match.group(1).lower()
    if owner in ("his", "her"):
        return _actor_sex(noun) == ("female" if owner == "his" else "male")
    return owner[:-2] != noun.split()[-1]


def _actor_noun_and_hair(instruction: str) -> tuple[str, str]:
    """Return the actor's gender noun and hair color; the color is empty when unstated."""
    text = str(instruction or "")
    noun = "character"
    noun_match = _ACTOR_GENDER_RE.search(text)
    noun_start = noun_match.start() if noun_match else None
    if noun_match:
        noun = _ACTOR_GENDER_NOUN.get(noun_match.group(1).lower(), "character")
    elif (natural := _natural_actor_noun(text))[0]:
        noun, noun_start = natural
    elif noun_match := _ACTOR_BIOLOGICAL_GENDER_RE.search(text):
        noun, noun_start = "woman" if noun_match.group(1).lower() == "female" else "man", noun_match.start()
    hair_match = _ACTOR_HAIRED_RE.search(text[:noun_start]) if noun_start is not None else None
    hair_match = hair_match or next(
        (match for match in _ACTOR_HAIR_RE.finditer(text)
         if not _belongs_to_another(text, match.start(), noun)),
        None,
    ) or _ACTOR_SPLIT_HAIR_RE.search(text)
    if not hair_match and not _ACTOR_HAIR_RE.search(text):
        hair_match = next(
            (match for match in _ACTOR_STRANDS_RE.finditer(text)
             if not any(_belongs_to_another(text, edge, noun) for edge in match.span())),
            None,
        )
    return noun, " ".join(hair_match.group(1).lower().split()) if hair_match else ""


def describe_actor_visual(instruction: str) -> str:
    """Extract a short visual noun phrase from an actor instruction without internal IDs."""
    noun, hair = _actor_noun_and_hair(instruction)
    return f"the {noun} with {hair} hair" if hair else f"the {noun}"


def _relative_actor_position(
    actor_bbox,
    other_bboxes: list,
    *,
    panel_bbox=None,
    camera_distance: str = "medium",
) -> str:
    """Return a concise relative screen-position phrase comparing one actor against others."""
    if not actor_bbox or not other_bboxes:
        return ""
    actor_x, actor_y = _actor_head_anchor(
        _clip_bbox_to_panel(actor_bbox, panel_bbox), camera_distance)
    other_points = [
        _actor_head_anchor(_clip_bbox_to_panel(box, panel_bbox), camera_distance)
        for box in other_bboxes
    ]
    if panel_bbox and len(panel_bbox) == 4:
        panel_w = max(1.0, float(panel_bbox[3]) - float(panel_bbox[1]))
        panel_h = max(1.0, float(panel_bbox[2]) - float(panel_bbox[0]))
        panel_cx = (float(panel_bbox[1]) + float(panel_bbox[3])) / 2.0
        panel_cy = (float(panel_bbox[0]) + float(panel_bbox[2])) / 2.0
    else:
        all_boxes = [actor_bbox, *other_bboxes]
        panel_w = max(1.0, max(float(b[3]) for b in all_boxes) - min(float(b[1]) for b in all_boxes))
        panel_h = max(1.0, max(float(b[2]) for b in all_boxes) - min(float(b[0]) for b in all_boxes))
        panel_cx = None
        panel_cy = None
    margin_x = max(32.0, 0.12 * panel_w)
    margin_y = max(32.0, 0.12 * panel_h)
    other_xs = [point[0] for point in other_points]
    other_ys = [point[1] for point in other_points]
    if actor_x < min(other_xs) - margin_x and (panel_cx is None or actor_x <= panel_cx):
        return "on the left"
    if actor_x > max(other_xs) + margin_x and (panel_cx is None or actor_x >= panel_cx):
        return "on the right"
    if (
        len(other_xs) >= 2
        and min(other_xs) + margin_x < actor_x < max(other_xs) - margin_x
        and (panel_cx is None or abs(actor_x - panel_cx) <= 0.25 * panel_w)
    ):
        return "in the center"
    if actor_y < min(other_ys) - margin_y and (panel_cy is None or actor_y <= panel_cy):
        return "at the top"
    if actor_y > max(other_ys) + margin_y and (panel_cy is None or actor_y >= panel_cy):
        return "at the bottom"
    return ""


def _stated_actor_position(instruction: str) -> str:
    match = _ACTOR_POSITION_RE.search(str(instruction or ""))
    return _ACTOR_POSITION_PHRASES[match.group(1).lower()] if match else ""


def _looks_alike(look: tuple[str, str], other_look: tuple[str, str]) -> bool:
    """Return whether an actor's noun and hair color leave it confusable with another actor."""
    (noun, hair), (other_noun, other_hair) = look, other_look
    if hair:
        # A hair color both share points at neither of them, even across genders.
        color, other_color = (
            value.replace("-", " ").split(" ")[-1]
            .replace("grey", "gray").replace("golden", "gold").removesuffix("e")
            for value in (hair, other_hair)
        )
        return color == other_color
    sex, other_sex = _actor_sex(noun), _actor_sex(other_noun)
    return not sex or not other_sex or sex == other_sex


def _extract_actor_garment_cue(instruction: str) -> str:
    text = str(instruction or "")
    noun, _hair = _actor_noun_and_hair(text)
    match = next(
        (match for match in _ACTOR_GARMENT_CUE_RE.finditer(text)
         if not _belongs_to_another(text, match.start(), noun)),
        None,
    )
    if not match:
        return ""
    cue = " ".join(match.group(1).lower().split())
    return cue if cue in _ACTOR_COVERAGE_CUES else f"in the {cue}"


def describe_distinct_actors(
    panel_actors: list[dict],
    *,
    panel_bbox=None,
    camera_distance: str = "medium",
) -> dict[str, str]:
    """Map actor names (casefolded) to collision-safe visual descriptions without internal IDs.

    Escalates from gender + hair color -> distinguishing garment/coverage cue ->
    screen position (from bboxes, else as the instruction states it) for every actor
    whose phrase would also fit another one. Actors nothing sets apart keep the short phrase.
    """
    actors: dict[str, dict] = {}
    for actor in panel_actors or []:
        if isinstance(actor, dict) and str(actor.get("name") or "").strip():
            actors.setdefault(str(actor["name"]).strip().casefold(), actor)
    instructions = {key: actor.get("instruction") or "" for key, actor in actors.items()}
    looks = {key: _actor_noun_and_hair(instruction) for key, instruction in instructions.items()}
    labels = {key: describe_actor_visual(instruction) for key, instruction in instructions.items()}
    for key, actor in actors.items():
        lookalikes = [other for other in actors if other != key and _looks_alike(looks[key], looks[other])]
        if not lookalikes:
            continue
        cue = _extract_actor_garment_cue(instructions[key])
        if cue and all(_extract_actor_garment_cue(instructions[other]) != cue for other in lookalikes):
            labels[key] += f" {cue}"
            continue
        position = _relative_actor_position(
            actor.get("bbox"),
            [other["bbox"] for other_key, other in actors.items() if other_key != key and other.get("bbox")],
            panel_bbox=panel_bbox,
            camera_distance=camera_distance,
        )
        if not position:
            position = _stated_actor_position(instructions[key])
            if any(_stated_actor_position(instructions[other]) == position for other in lookalikes):
                position = ""
        if position:
            labels[key] += f" {position}"
    return labels


def describe_speaker_target(
    speaker_actor: dict,
    panel_actors: list[dict],
    *,
    panel_bbox=None,
    camera_distance: str = "medium",
) -> str:
    """Describe the speaker so it fits no other panel actor, plus its relative position when boxed."""
    base = describe_distinct_actors(
        panel_actors, panel_bbox=panel_bbox, camera_distance=camera_distance,
    )[str(speaker_actor["name"]).strip().casefold()]
    speaker_bbox = speaker_actor.get("bbox")
    other_bboxes = [
        actor["bbox"] for actor in panel_actors
        if actor is not speaker_actor and actor.get("bbox")
    ]
    if not speaker_bbox or not other_bboxes:
        return base
    position = _relative_actor_position(
        speaker_bbox,
        other_bboxes,
        panel_bbox=panel_bbox,
        camera_distance=camera_distance,
    )
    return f"{base} {position}" if position and not base.endswith(position) else base


def balloon_caption(balloon: str, tail: str, *, target: str = "") -> str:
    """Compose the deterministic MOSS speech-balloon caption."""
    balloon = normalize_choice(balloon, BALLOON, "oval", "balloon")
    tail = normalize_choice(tail, BALLOON_TAIL, "none", "tail")
    caption = (BALLOON_PHRASES[balloon]
               + ", wider than tall, horizontal left-to-right text")
    direction = BALLOON_TAIL_PHRASES.get(tail, "")
    target_suffix = f" toward {target}" if target else ""
    if balloon in _TAILED_BALLOONS and direction:
        caption += f", tail pointing {direction}{target_suffix}"
    elif balloon == "thought" and direction:
        caption += f", circle trail pointing {direction}{target_suffix}"
    elif balloon == "narration" or not direction:
        caption += ", no tail"
    return caption + "."


def vocabulary() -> dict:
    """JSON-serializable enum snapshot for the prompt user message."""
    return {
        "page": {
            "hierarchy": list(PAGE_HIERARCHY),
            "flow": list(PAGE_FLOW),
            "boundaries": list(PAGE_BOUNDARIES),
        },
        "panel": {
            # A framed inset is a complete shot on a layered borderless page.
            "shape": [shape for shape in PANEL_SHAPE if shape not in LEGACY_PANEL_SHAPE],
            "frame_contour": list(PANEL_FRAME_CONTOUR),
            "slant_direction": list(PANEL_SLANT_DIRECTION),
            "camera_distance": list(PANEL_CAMERA_DISTANCE),
            "camera_angle": list(PANEL_CAMERA_ANGLE),
            "focus": list(PANEL_FOCUS),
            "edge": list(PANEL_EDGE),
        },
        "cross_panel": {"relation": list(ACTOR_PANEL_RELATION)},
        "balloon": {"shape": list(BALLOON), "tail": list(BALLOON_TAIL)},
    }
