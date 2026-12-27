import { memo, useCallback, useEffect, useId, useMemo, useRef, useState, type MutableRefObject, type RefObject, type UIEvent } from "react";
import DOMPurify from "dompurify";
import { marked } from "marked";
import {
  AlertCircle, BookOpen, Check, ChevronRight, GitBranch, History, ImagePlus, Images, LoaderCircle,
  PanelLeftClose, PanelLeftOpen, RefreshCw, RotateCcw, Search, Send, Settings, SlidersHorizontal,
  Sparkles, Square, Trash2, User, Wrench, X, ZoomIn,
} from "lucide-react";
import { Badge, Empty, Modal, SettingsTabs, Toggle } from "./components";
import { IllustrationFeedback, IllustrationLoading } from "./IllustBackups";
import { useOptionalIllustrationFlowHistory, type IllustrationFlowHistoryEntry } from "./IllustrationFlowHistory";
import { TagLabel } from "./TagTooltip";
import { enc, illustrationMedia, illustrationRequest, query, useIllustrationResource, type IllustrationData } from "./illustration";
import { isDecisionService, isDecisionSlot } from "./llm";
import { useBotApi, useBotResource, type BotApi } from "./BotApiScope";
import "./illust-bot-helper.css";

export const botHelperTitle = (botName: string) => `${botName} · 헬퍼`;

const MAX_UPLOAD_IMAGES = 6;
const MAX_FOCUS_BACKUPS = 6;
const MAX_UPLOAD_IMAGE_BYTES = 12 * 1024 * 1024;
const MAX_UPLOAD_TOTAL_BYTES = 36 * 1024 * 1024;
const ALLOWED_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const ALLOWED_IMAGE_EXT = /\.(png|jpe?g|webp)$/i;
const CHAR_PAGE_SIZE = 60;
const LORE_PAGE_SIZE = 80;
const BACKUP_PAGE_SIZE = 18;
const OP_PAGE_SIZE = 15;
const EMPTY_LIST: IllustrationData[] = [];
const EMPTY_STRING_LIST: string[] = [];

type CardSearchScope =
  | "all"
  | "positive"
  | "appearance"
  | "default_outfit"
  | "face_tags"
  | "eye_tags"
  | "absolute_tags"
  | "negative"
  | "meta";

const CARD_SEARCH_SCOPE_OPTIONS: { value: CardSearchScope; label: string; fields: string[]; promptScope?: string }[] = [
  { value: "all", label: "전체 (이름·카드 태그·정보)", fields: ["all"] },
  { value: "positive", label: "긍정 태그 전체", fields: ["positive"] },
  { value: "appearance", label: "외모 태그", fields: ["appearance"], promptScope: "외모 태그" },
  { value: "default_outfit", label: "기본 복장 태그", fields: ["default_outfit"], promptScope: "기본 복장 태그" },
  { value: "face_tags", label: "얼굴 태그", fields: ["face_tags"], promptScope: "얼굴 태그" },
  { value: "eye_tags", label: "눈 태그", fields: ["eye_tags"], promptScope: "눈 태그" },
  { value: "absolute_tags", label: "절대 태그", fields: ["absolute_tags"], promptScope: "절대 태그" },
  { value: "negative", label: "부정 태그 (카드·공통)", fields: ["negative"], promptScope: "부정 태그(카드·공통)" },
  { value: "meta", label: "카드 정보 (이름·별칭·기준)", fields: ["meta"], promptScope: "카드 정보" },
];

const CARD_FIELD_LABELS: Record<string, string> = {
  character: "캐릭터",
  appearance: "외모",
  default_outfit: "복장",
  face_tags: "얼굴",
  eye_tags: "눈",
  absolute_tags: "절대",
  character_negative: "부정",
  shared_character_negative: "공통부정",
  label: "카드명",
  gender_tag: "성별",
  aliases: "별칭",
  selection_guide: "기준",
  visual_context: "외형참고",
};

type CardSearchMatch = {
  character: string;
  profile_index: number;
  profile_id: string;
  label: string;
  matched_fields: Record<string, string[]>;
  matched_tags: string[];
};

type CardSearchTagCount = {
  tag: string;
  count: number;
  sub?: string;
  desc?: string;
};

type CardSearchState = {
  query: string;
  scope: CardSearchScope;
  totalCardsScanned: number;
  totalMatchedChars: number;
  totalMatchedCards: number;
  hasMore: boolean;
  matchedTagCounts: CardSearchTagCount[];
  byCharacter: Map<string, CardSearchMatch[]>;
};

type StagedUpload = { id: string; file: File; name: string; previewUrl: string };
type FocusLore = { source: string; entry_id: string; title: string };
type FocusBackup = { name: string; thumbnailUrl: string; imageUrl: string; characters: string[]; mtime?: number; botName?: string };
type SidebarTab = "characters" | "lore" | "rules" | "backups";
type TagOverrideMap = Record<string, Record<string, { exclude_add: string[]; exclude_remove: string[] }>>;
type MetaOverrideMap = Record<string, string[]>;

const ADD_PROFILE_EXCLUDABLE_META_FIELDS = new Set(["aliases", "selection_guide", "visual_context"]);
const TRACKED_EXCLUDABLE_META_FIELDS = new Set(["profile_id", "current_profile_id", "before_profile_id"]);

function isMetaDiffExcludable(opKind: string, md: IllustrationData): boolean {
  if (md?.excludable === false) return false;
  const field = String(md?.field || "");
  if (!field) return false;
  if (opKind === "update_character_card") return true;
  if (opKind === "add_character_profile") return ADD_PROFILE_EXCLUDABLE_META_FIELDS.has(field);
  if (opKind === "update_tracked_state") return TRACKED_EXCLUDABLE_META_FIELDS.has(field);
  return false;
}
type MentionCandidate =
  | { kind: "character"; key: string; label: string; sub: string; name: string }
  | { kind: "lore"; key: string; label: string; sub: string; lore: FocusLore };

type HelperStep = { id: string; tool: string; label: string; summary: string; status: "running" | "done" | "error" };
type HelperSnapshotMeta = {
  id: string; created_at: string; summary: string; rolled_back: boolean;
  characters: string[]; lore_characters: string[]; tracked_characters?: string[];
  only_tracked_states?: boolean; has_word_rules: boolean; has_positive_rules: boolean;
};

type CharacterRow = {
  name: string;
  profilesCount: number;
  firstCardId: string;
  thumbUrl: string;
  hasAppearance: boolean;
  hasOutfit: boolean;
  hasFace: boolean;
  hasGuide: boolean;
  loreCount: number;
};

type LoreEntryRow = {
  key: string;
  source: string;
  entry_id: string;
  title: string;
  keys: string[];
  linked: string[];
};

const QUICK_PROMPTS = [
  {
    label: "MOSS 자연어 태그 작성",
    prompt: "선택한 캐릭터의 대표 이미지와 로어북을 확인해서 MOSS 자연어 태그 작성 스킬 기준으로 외모·기본 복장·얼굴·눈 태그를 자연어 형태로 작성하고 수정안을 만들어줘.",
  },
  {
    label: "생성 검증으로 태그 수정",
    prompt: "선택한 캐릭터의 현재 태그와 대표 이미지를 대조한 뒤 테스트 이미지를 직접 생성해서 오류를 확인하고, 문제가 있으면 태그를 보완해 다시 생성·검증한 뒤 최종 수정안을 만들어줘.",
  },
  {
    label: "최근 백업 진단",
    prompt: "첨부한 삽화 백업(선택한 백업이 없으면 가장 최근 삽화 세션 백업)의 이미지와 생성 프롬프트를 확인해서 캐릭터 외형·복장·얼굴 태그, 최근 추적 상태(복장·머리·적용 프로필), 프로필 선택 기준, 로어북, 매칭 규칙 중 어긋나거나 빠진 원인을 진단하고 수정안을 만들어줘.",
  },
  {
    label: "추적 중인 복장 점검",
    prompt: "최근 채팅 히스토리에서 추적 중인 캐릭터별 복장·머리·적용 프로필 카드 상태를 확인하고, 불필요하게 남아 있거나 어긋난 태그가 있으면 최근 추적 상태 수정안을 만들어줘.",
  },
  {
    label: "로어북 연결·정리",
    prompt: "저장된 원본 파일에서 아직 연결되지 않았거나 관련된 로어북을 찾아 캐릭터에 연결하고, 불필요한 시스템 문구나 중복 내용을 깔끔하게 정리할 변경안을 만들어줘.",
  },
  {
    label: "로어북 기반 태그 보강",
    prompt: "연결된 로어북 내용을 확인해서 캐릭터 카드의 외모, 기본 복장, 작중 별칭, 자연어 선택 기준에서 빠지거나 어긋난 부분을 보강해줘.",
  },
  {
    label: "이미지 대조 태그 점검",
    prompt: "대표 이미지와 얼굴 이미지를 직접 확인해서 현재 저장된 외모, 얼굴, 눈, 기본 복장 태그에 틀리거나 누락된 부분이 있으면 수정안을 만들어줘.",
  },
  {
    label: "태그 중복·충돌 정리",
    prompt: "캐릭터 카드의 외모, 기본 복장, 얼굴, 눈, 절대, 부정 태그에서 중복되거나 서로 충돌하는 태그, Danbooru 표기 오류를 점검하고 정리해줘.",
  },
  {
    label: "매칭 기반 규칙 진단",
    prompt: "이 봇의 단어 기반 규칙과 POSITIVE 규칙을 점검하고, 최근 생성 프롬프트가 있다면 함께 확인해서 동작하지 않거나 충돌하는 규칙이 있는지 진단해줘.",
  },
];

const RULES_CHECK_PROMPT = "이 봇의 단어 기반 규칙과 POSITIVE 규칙 전체를 확인하고, 최근 생성 프롬프트가 있다면 함께 시뮬레이션해서 호출되지 않거나 충돌하는 규칙이 있는지 진단해줘.";

const WORD_RULE_TYPE_LABELS: Record<string, string> = {
  weight_clamp: "가중치 클램프",
  replace: "치환",
  remove: "제거",
  weight: "가중치 조정",
  insert: "삽입",
  character_alias: "캐릭터 찾기",
  char_eye_remove: "캐릭터 눈 제거",
  char_eye_replace: "캐릭터 눈 치환",
  char_face_remove: "캐릭터 얼굴 제거",
  char_face_replace: "캐릭터 얼굴 치환",
};

function isSupportedImageFile(file: File): boolean {
  if (file.type) return ALLOWED_IMAGE_TYPES.has(file.type.toLowerCase());
  return ALLOWED_IMAGE_EXT.test(file.name);
}

function withThumbnailParam(path: string): string {
  if (!path) return "";
  return `${path}${path.includes("?") ? "&" : "?"}thumbnail=1`;
}

function formatTime(iso?: string): string {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleString("ko-KR", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

function formatBackupMtime(mtime?: number): string {
  if (!mtime) return "";
  try {
    return new Date(mtime * 1000).toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

function extractBackupCharacters(item: IllustrationData): string[] {
  const info = item?.conversion_info || {};
  const seen = new Set<string>();
  const add = (value: unknown) => {
    const name = String(value || "").trim();
    if (name) seen.add(name);
  };
  if (info.illustration_visual_states && typeof info.illustration_visual_states === "object") {
    for (const key of Object.keys(info.illustration_visual_states)) add(key);
  }
  for (const name of (info.moss_mask_chars || [])) add(name);
  for (const pos of (info.conversion_info?.face_positions || [])) {
    if (pos && typeof pos === "object") add(pos.name);
  }
  for (const name of (info.characters || info.detected_characters || [])) add(name);
  return [...seen];
}

function toFocusBackup(item: IllustrationData): FocusBackup {
  const thumb = String(item.thumbnail_url || item.poster_url || item.image_url || "");
  const full = String(item.image_url || item.poster_url || item.thumbnail_url || "");
  return {
    name: String(item.name || ""),
    thumbnailUrl: illustrationMedia(thumb),
    imageUrl: illustrationMedia(full),
    characters: extractBackupCharacters(item),
    mtime: typeof item.mtime === "number" ? item.mtime : undefined,
    botName: String(item.conversion_info?.bot_name || ""),
  };
}

function renderMarkdownHtml(text: string): string {
  const rendered = marked.parse(String(text || ""), { breaks: true, async: false });
  return DOMPurify.sanitize(typeof rendered === "string" ? rendered : String(text || ""));
}

const HelperMarkdown = memo(function HelperMarkdown({ text }: { text: string }) {
  const html = useMemo(() => renderMarkdownHtml(text), [text]);
  return <div className="illust-helper-markdown" dangerouslySetInnerHTML={{ __html: html }} />;
});

function ProposalStatusBadge({ status }: { status?: string }) {
  if (status === "applied") return <Badge tone="green">적용됨</Badge>;
  if (status === "partial") return <Badge tone="lavender">일부 적용</Badge>;
  if (status === "rolled_back") return <Badge tone="neutral">되돌림</Badge>;
  return <Badge tone="rose">검토 대기</Badge>;
}

function isOpApplicable(op: IllustrationData | null | undefined, readOnly: boolean): boolean {
  return Boolean(op?.valid) && (!readOnly || op?.kind === "update_tracked_state");
}

function canRollbackSnapshot(snap: HelperSnapshotMeta | null | undefined, readOnly: boolean): boolean {
  return Boolean(snap && !snap.rolled_back && (!readOnly || snap.only_tracked_states));
}

const HelperSidebar = memo(function HelperSidebar({
  botName,
  api,
  readOnly,
  dataRevision,
  sidebarTab,
  onChangeSidebarTab,
  characterRows,
  allLoreEntries,
  wordRules,
  positiveWhitelistCount,
  positiveBlacklistCount,
  focusChars,
  focusLore,
  focusBackups,
  flowRuns,
  onReloadFlowHistory,
  disabled,
  onToggleFocusChar,
  onAddFocusChars,
  onClearFocusChars,
  onToggleFocusLore,
  onToggleFocusBackup,
  onAddFocusBackups,
  onClearFocusBackups,
  onPreviewImage,
  onOpenTagEditor,
  onRequestRulesCheck,
  onPrefillPrompt,
}: {
  botName: string;
  api: BotApi;
  readOnly: boolean;
  dataRevision: unknown;
  sidebarTab: SidebarTab;
  onChangeSidebarTab: (tab: SidebarTab) => void;
  characterRows: CharacterRow[];
  allLoreEntries: LoreEntryRow[];
  wordRules: IllustrationData[];
  positiveWhitelistCount: number;
  positiveBlacklistCount: number;
  focusChars: string[];
  focusLore: FocusLore[];
  focusBackups: FocusBackup[];
  flowRuns: IllustrationFlowHistoryEntry[];
  onReloadFlowHistory?: () => void;
  disabled: boolean;
  onToggleFocusChar: (name: string) => void;
  onAddFocusChars: (names: string[]) => void;
  onClearFocusChars: () => void;
  onToggleFocusLore: (lore: FocusLore) => void;
  onToggleFocusBackup: (backup: FocusBackup) => void;
  onAddFocusBackups: (backups: FocusBackup[]) => void;
  onClearFocusBackups: () => void;
  onPreviewImage: (preview: { src: string; title: string }) => void;
  onOpenTagEditor?: (characterName: string, cardId?: string) => void;
  onRequestRulesCheck: () => void;
  onPrefillPrompt: (text: string, selectRange?: [number, number]) => void;
}) {
  const [charFilter, setCharFilter] = useState<"all" | "no_lore" | "no_appearance" | "no_face" | "no_guide">("all");
  const [charSearch, setCharSearch] = useState("");
  const [charSearchQuery, setCharSearchQuery] = useState("");
  const [charSearchScope, setCharSearchScope] = useState<CardSearchScope>("all");
  const [cardSearch, setCardSearch] = useState<CardSearchState | null>(null);
  const [cardSearchLoading, setCardSearchLoading] = useState(false);
  const [cardSearchError, setCardSearchError] = useState("");
  const [loreSearch, setLoreSearch] = useState("");
  const [unlinkedLoreOnly, setUnlinkedLoreOnly] = useState(false);
  const [charVisibleCount, setCharVisibleCount] = useState(CHAR_PAGE_SIZE);
  const [loreVisibleCount, setLoreVisibleCount] = useState(LORE_PAGE_SIZE);

  // Recent backups browser state (lazily fetched when backups tab is opened)
  const botBackupFilter = `bot:${botName}`;
  const [backupFilter, setBackupFilter] = useState(botBackupFilter);
  const [backupSearch, setBackupSearch] = useState("");
  const [backupSearchQuery, setBackupSearchQuery] = useState("");
  const [backupItems, setBackupItems] = useState<FocusBackup[]>([]);
  const [backupTotal, setBackupTotal] = useState(0);
  const [backupHasMore, setBackupHasMore] = useState(false);
  const [backupNextOffset, setBackupNextOffset] = useState(0);
  const [backupLoading, setBackupLoading] = useState(false);
  const [backupError, setBackupError] = useState("");
  const [backupRevision, setBackupRevision] = useState(0);
  const [backupsActivated, setBackupsActivated] = useState(false);
  const backupFetchController = useRef<AbortController | null>(null);

  useEffect(() => { setBackupFilter(`bot:${botName}`); }, [botName]);
  useEffect(() => { if (sidebarTab === "backups") setBackupsActivated(true); }, [sidebarTab]);
  useEffect(() => {
    const timer = window.setTimeout(() => setBackupSearchQuery(backupSearch.trim()), 250);
    return () => window.clearTimeout(timer);
  }, [backupSearch]);

  const recentSessions = useMemo(
    () => flowRuns.filter(run => Number(run.backup_count) > 0),
    [flowRuns],
  );

  useEffect(() => {
    if (backupFilter.startsWith("flow:") && flowRuns.length && !recentSessions.some(run => `flow:${run.id}` === backupFilter)) {
      setBackupFilter(botBackupFilter);
    }
  }, [backupFilter, flowRuns.length, recentSessions, botBackupFilter]);

  const loadBackupsPage = useCallback(async (offset: number, signal: AbortSignal) => {
    setBackupLoading(true);
    setBackupError("");
    try {
      const result = await illustrationRequest(
        `backups?${query({
          filter: backupFilter,
          search: backupSearchQuery,
          offset,
          limit: BACKUP_PAGE_SIZE,
          scope: "illust",
          view: "gallery",
          omit_mask: "1",
        })}`,
        undefined,
        signal,
      );
      if (signal.aborted) return;
      const incoming = ((result.backups || []) as IllustrationData[]).map(toFocusBackup);
      setBackupItems(prev => {
        if (!offset) return incoming;
        const existing = new Set(prev.map(item => item.name));
        return [...prev, ...incoming.filter(item => !existing.has(item.name))];
      });
      setBackupTotal(Number(result.total || incoming.length));
      setBackupHasMore(Boolean(result.has_more));
      setBackupNextOffset(Number(result.offset || 0) + incoming.length);
    } catch (err) {
      if (!signal.aborted) setBackupError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!signal.aborted) setBackupLoading(false);
    }
  }, [backupFilter, backupSearchQuery]);

  useEffect(() => {
    if (!backupsActivated) return;
    backupFetchController.current?.abort();
    const controller = new AbortController();
    backupFetchController.current = controller;
    setBackupItems([]);
    setBackupHasMore(false);
    setBackupNextOffset(0);
    void loadBackupsPage(0, controller.signal);
    return () => controller.abort();
  }, [backupsActivated, backupFilter, backupSearchQuery, backupRevision, loadBackupsPage]);

  useEffect(() => {
    const timer = window.setTimeout(() => setCharSearchQuery(charSearch.trim()), 220);
    return () => window.clearTimeout(timer);
  }, [charSearch]);

  useEffect(() => {
    if (!charSearchQuery) {
      setCardSearch(null);
      setCardSearchLoading(false);
      setCardSearchError("");
      return;
    }
    const controller = new AbortController();
    const scopeOption = CARD_SEARCH_SCOPE_OPTIONS.find(item => item.value === charSearchScope) || CARD_SEARCH_SCOPE_OPTIONS[0];
    setCardSearchLoading(true);
    setCardSearchError("");
    void api.request(
      "bot_mode/helper/search_cards",
      {
        bot_name: botName,
        query: charSearchQuery,
        fields: scopeOption.fields,
        include_character_name: charSearchScope === "all",
        limit: 300,
      },
      controller.signal,
    ).then(result => {
      if (controller.signal.aborted) return;
      const byCharacter = new Map<string, CardSearchMatch[]>();
      for (const raw of (result.matches || []) as CardSearchMatch[]) {
        const list = byCharacter.get(raw.character) || [];
        list.push(raw);
        byCharacter.set(raw.character, list);
      }
      setCardSearch({
        query: charSearchQuery,
        scope: charSearchScope,
        totalCardsScanned: Number(result.total_cards_scanned || 0),
        totalMatchedChars: Number(result.total_matched_characters || byCharacter.size),
        totalMatchedCards: Number(result.total_matched_cards || 0),
        hasMore: Boolean(result.has_more),
        matchedTagCounts: ((result.matched_tag_counts || []) as CardSearchTagCount[]).slice(0, 8),
        byCharacter,
      });
      setCardSearchLoading(false);
    }).catch(err => {
      if (controller.signal.aborted) return;
      setCardSearch(null);
      setCardSearchLoading(false);
      setCardSearchError(err instanceof Error ? err.message : String(err));
    });
    return () => controller.abort();
  }, [api, botName, charSearchQuery, charSearchScope, dataRevision]);

  useEffect(() => { setCharVisibleCount(CHAR_PAGE_SIZE); }, [charSearch, charSearchScope, charFilter]);
  useEffect(() => { setLoreVisibleCount(LORE_PAGE_SIZE); }, [loreSearch, unlinkedLoreOnly]);

  const focusCharSet = useMemo(() => new Set(focusChars), [focusChars]);
  const focusLoreKeySet = useMemo(
    () => new Set(focusLore.map(item => `${item.source}:${item.entry_id}`)),
    [focusLore],
  );
  const focusBackupSet = useMemo(() => new Set(focusBackups.map(item => item.name)), [focusBackups]);

  const activeCardSearch = cardSearch && cardSearch.query === charSearchQuery && cardSearch.scope === charSearchScope ? cardSearch : null;

  const filteredCharacters = useMemo(() => {
    const q = charSearch.trim().toLowerCase();
    return characterRows.filter(row => {
      if (charSearchQuery && activeCardSearch) {
        if (!activeCardSearch.byCharacter.has(row.name)) return false;
      } else if (q && !row.name.toLowerCase().includes(q)) {
        return false;
      }
      if (charFilter === "no_lore") return row.loreCount === 0;
      if (charFilter === "no_appearance") return !row.hasAppearance;
      if (charFilter === "no_face") return !row.hasFace;
      if (charFilter === "no_guide") return !row.hasGuide;
      return true;
    });
  }, [characterRows, charSearch, charSearchQuery, activeCardSearch, charFilter]);

  const matchedFilteredCardCount = useMemo(() => {
    if (!activeCardSearch) return 0;
    let total = 0;
    for (const row of filteredCharacters) {
      total += (activeCardSearch.byCharacter.get(row.name) || []).length;
    }
    return total;
  }, [activeCardSearch, filteredCharacters]);

  const visibleCharacters = useMemo(
    () => filteredCharacters.slice(0, charVisibleCount),
    [filteredCharacters, charVisibleCount],
  );
  const remainingCharacters = filteredCharacters.length - visibleCharacters.length;

  const unlinkedLoreCount = useMemo(
    () => allLoreEntries.filter(item => !item.linked.length).length,
    [allLoreEntries],
  );

  const filteredLoreEntries = useMemo(() => {
    const q = loreSearch.trim().toLowerCase();
    return allLoreEntries.filter(item => {
      if (unlinkedLoreOnly && item.linked.length > 0) return false;
      if (!q) return true;
      return `${item.title} ${item.source} ${item.keys.join(" ")} ${item.linked.join(" ")}`.toLowerCase().includes(q);
    });
  }, [allLoreEntries, loreSearch, unlinkedLoreOnly]);

  const visibleLoreEntries = useMemo(
    () => filteredLoreEntries.slice(0, loreVisibleCount),
    [filteredLoreEntries, loreVisibleCount],
  );
  const remainingLoreEntries = filteredLoreEntries.length - visibleLoreEntries.length;

  const activeWordRulesCount = useMemo(
    () => wordRules.filter(rule => rule.enabled !== false).length,
    [wordRules],
  );

  const handleCharListScroll = useCallback((event: UIEvent<HTMLDivElement>) => {
    if (remainingCharacters <= 0) return;
    const el = event.currentTarget;
    if (el.scrollHeight - el.scrollTop - el.clientHeight < 220) {
      setCharVisibleCount(count => Math.min(filteredCharacters.length, count + CHAR_PAGE_SIZE));
    }
  }, [remainingCharacters, filteredCharacters.length]);

  const handleLoreListScroll = useCallback((event: UIEvent<HTMLDivElement>) => {
    if (remainingLoreEntries <= 0) return;
    const el = event.currentTarget;
    if (el.scrollHeight - el.scrollTop - el.clientHeight < 220) {
      setLoreVisibleCount(count => Math.min(filteredLoreEntries.length, count + LORE_PAGE_SIZE));
    }
  }, [remainingLoreEntries, filteredLoreEntries.length]);

  return (
    <aside className="illust-helper-sidebar" aria-label="헬퍼 작업 컨텍스트">
      <div className="illust-helper-sidebar-tabs" role="tablist" aria-label="컨텍스트 분류">
        <button type="button" role="tab" aria-selected={sidebarTab === "characters"} onClick={() => onChangeSidebarTab("characters")}><User size={13} /><span>캐릭터</span><small>{characterRows.length}</small></button>
        <button type="button" role="tab" aria-selected={sidebarTab === "lore"} onClick={() => onChangeSidebarTab("lore")}><BookOpen size={13} /><span>로어북</span><small>{allLoreEntries.length}</small></button>
        <button type="button" role="tab" aria-selected={sidebarTab === "rules"} onClick={() => onChangeSidebarTab("rules")}><SlidersHorizontal size={13} /><span>규칙</span><small>{wordRules.length}</small></button>
        <button type="button" role="tab" aria-selected={sidebarTab === "backups"} onClick={() => onChangeSidebarTab("backups")}><Images size={13} /><span>백업</span>{focusBackups.length > 0 && <small>{focusBackups.length}</small>}</button>
      </div>

      {sidebarTab === "characters" && <>
        <div className="illust-helper-sidebar-controls">
          <div className="illust-helper-card-search-inputs">
            <input
              type="search"
              value={charSearch}
              placeholder="이름·태그·키워드 탐색 (예: petite, 쁘띠)"
              aria-label="캐릭터 및 카드 일괄 탐색"
              onChange={event => setCharSearch(event.target.value)}
            />
            <select
              aria-label="카드 탐색 범위"
              value={charSearchScope}
              onChange={event => setCharSearchScope(event.target.value as CardSearchScope)}
            >
              {CARD_SEARCH_SCOPE_OPTIONS.map(opt => (
                <option key={opt.value} value={opt.value}>{opt.label}</option>
              ))}
            </select>
          </div>
          {charSearchQuery && (
            <div className="illust-helper-search-summary" role="status" aria-live="polite">
              {cardSearchLoading ? (
                <span className="illust-helper-search-status"><LoaderCircle size={12} className="illust-helper-spin" />전체 카드 탐색 중…</span>
              ) : cardSearchError ? (
                <span className="field-error" style={{ margin: 0 }}>{cardSearchError}</span>
              ) : activeCardSearch ? (
                <>
                  <div className="illust-helper-search-summary-head">
                    <strong>
                      {filteredCharacters.length}명 · {charFilter === "all" ? activeCardSearch.totalMatchedCards : matchedFilteredCardCount}개 카드 일치
                      {charFilter !== "all" && activeCardSearch.hasMore ? "+" : ""}
                    </strong>
                    <small>총 {activeCardSearch.totalCardsScanned}개 탐색</small>
                  </div>
                  {activeCardSearch.matchedTagCounts.length > 0 && (
                    <div className="illust-helper-search-tags" aria-label="일치한 태그">
                      {activeCardSearch.matchedTagCounts.slice(0, 6).map(item => (
                        <button
                          key={item.tag}
                          type="button"
                          className="illust-helper-search-tag-pill"
                          title={`'${item.tag}' 태그로 좁혀서 탐색 (${item.count}개 카드)`}
                          onClick={() => setCharSearch(item.tag)}
                        >
                          <TagLabel tag={item.tag} sub={item.sub} description={item.desc} descriptions />
                          <span>{item.count}</span>
                        </button>
                      ))}
                    </div>
                  )}
                  {filteredCharacters.length > 0 && (
                    <div className="illust-helper-search-actions">
                      {!readOnly && activeCardSearch.matchedTagCounts.length > 0 && (
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={disabled}
                          onClick={() => {
                            const topTag = activeCardSearch.matchedTagCounts[0].tag;
                            const scopeOpt = CARD_SEARCH_SCOPE_OPTIONS.find(opt => opt.value === charSearchScope);
                            const scopeText = scopeOpt?.promptScope ? `${scopeOpt.promptScope}에서 ` : "";
                            onPrefillPrompt(`전체 캐릭터 카드의 ${scopeText}'${topTag}' 태그를 일괄 탐색해서 제거해줘.`);
                          }}
                        >
                          <Search size={11} />'{activeCardSearch.matchedTagCounts[0].tag}' 제거 지시
                        </button>
                      )}
                      <button
                        type="button"
                        className="button small"
                        disabled={disabled}
                        onClick={() => {
                          const scopeOpt = CARD_SEARCH_SCOPE_OPTIONS.find(opt => opt.value === charSearchScope);
                          const scopeText = scopeOpt?.promptScope ? `${scopeOpt.promptScope}에서 ` : "";
                          onPrefillPrompt(`전체 캐릭터 카드의 ${scopeText}'${charSearchQuery}' 조건에 맞는 카드를 일괄 탐색해서 정리해줘.`);
                        }}
                      >
                        헬퍼에 질의 입력
                      </button>
                    </div>
                  )}
                </>
              ) : null}
            </div>
          )}
          <div className="illust-helper-filter-pills" role="group" aria-label="캐릭터 상태 필터">
            {([
              ["all", "전체"],
              ["no_lore", "로어북 없음"],
              ["no_appearance", "외모 없음"],
              ["no_face", "얼굴 없음"],
              ["no_guide", "기준 없음"],
            ] as const).map(([key, label]) => (
              <button key={key} type="button" aria-pressed={charFilter === key} onClick={() => setCharFilter(key)}>{label}</button>
            ))}
          </div>
          <div className="illust-helper-sidebar-bulk">
            <span>{focusChars.length}명 집중 선택</span>
            <div>
              <button type="button" className="button secondary small" disabled={!filteredCharacters.length} onClick={() => onAddFocusChars(filteredCharacters.map(r => r.name))}>표시 선택</button>
              <button type="button" className="button small" disabled={!focusChars.length} onClick={onClearFocusChars}>해제</button>
            </div>
          </div>
        </div>
        <div className="illust-helper-sidebar-list" onScroll={handleCharListScroll}>
          {!filteredCharacters.length && <p className="field-help" style={{ padding: 8 }}>조건에 맞는 캐릭터나 카드가 없습니다.</p>}
          {visibleCharacters.map(row => {
            const selected = focusCharSet.has(row.name);
            const matchedCards = activeCardSearch?.byCharacter.get(row.name) || EMPTY_LIST;
            const firstMatchedCardId = (matchedCards[0] as CardSearchMatch | undefined)?.profile_id || row.firstCardId;
            return (
              <div key={row.name} className={`illust-helper-char-row${selected ? " selected" : ""}`}>
                <button
                  type="button"
                  className="illust-helper-char-toggle"
                  aria-pressed={selected}
                  onClick={() => onToggleFocusChar(row.name)}
                >
                  <div className="illust-helper-char-thumb">
                    {row.thumbUrl ? <img src={row.thumbUrl} alt="" width={36} height={36} loading="lazy" decoding="async" /> : <User size={15} />}
                  </div>
                  <div className="illust-helper-char-info">
                    <div className="illust-helper-char-name">
                      <span>{row.name}</span>
                      <Badge>{matchedCards.length ? `${matchedCards.length}/${row.profilesCount}` : row.profilesCount}</Badge>
                    </div>
                    <div className="illust-helper-char-meta">
                      <span className={`illust-helper-dot ${row.hasAppearance ? "ok" : "warn"}`}>외모</span>
                      <span className={`illust-helper-dot ${row.hasOutfit ? "ok" : "warn"}`}>복장</span>
                      <span className={`illust-helper-dot ${row.hasFace ? "ok" : "warn"}`}>얼굴</span>
                      <span className={`illust-helper-dot ${row.loreCount ? "ok" : "warn"}`}>로어 {row.loreCount}</span>
                    </div>
                    {matchedCards.length > 0 && (
                      <div className="illust-helper-char-matches">
                        {(matchedCards as CardSearchMatch[]).slice(0, 2).map(mc => {
                          const fieldSummary = Object.entries(mc.matched_fields || {})
                            .filter(([key]) => key !== "character")
                            .slice(0, 2)
                            .map(([key, vals]) => `${CARD_FIELD_LABELS[key] || key}: ${(vals || []).slice(0, 2).join(", ")}`)
                            .join(" · ");
                          return (
                            <span key={mc.profile_id || mc.profile_index} className="illust-helper-char-match-line">
                              <strong>{mc.label}</strong>{fieldSummary ? ` · ${fieldSummary}` : ""}
                            </span>
                          );
                        })}
                        {matchedCards.length > 2 && (
                          <span className="illust-helper-char-match-more">+{matchedCards.length - 2}개 카드 더 일치</span>
                        )}
                      </div>
                    )}
                  </div>
                </button>
                {onOpenTagEditor && (
                  <button
                    type="button"
                    className="icon-button"
                    title={`${row.name} 캐릭터 태그 편집 열기`}
                    aria-label={`${row.name} 캐릭터 태그 편집 열기`}
                    onClick={() => onOpenTagEditor(row.name, firstMatchedCardId)}
                  >
                    <Settings size={14} />
                  </button>
                )}
              </div>
            );
          })}
          {remainingCharacters > 0 && (
            <button
              type="button"
              className="button secondary small illust-helper-list-more"
              onClick={() => setCharVisibleCount(count => Math.min(filteredCharacters.length, count + CHAR_PAGE_SIZE))}
            >
              더 보기 ({remainingCharacters}명 남음)
            </button>
          )}
        </div>
      </>}

      {sidebarTab === "lore" && <>
        <div className="illust-helper-sidebar-controls">
          <input type="search" value={loreSearch} placeholder="로어북 제목, 키, 파일명 검색" onChange={event => setLoreSearch(event.target.value)} />
          <label className="illust-check" style={{ fontSize: 12 }}>
            <input type="checkbox" checked={unlinkedLoreOnly} onChange={event => setUnlinkedLoreOnly(event.target.checked)} />
            미연결 로어북만 보기 ({unlinkedLoreCount}개)
          </label>
        </div>
        <div className="illust-helper-sidebar-list" onScroll={handleLoreListScroll}>
          {!filteredLoreEntries.length && <p className="field-help" style={{ padding: 8 }}>표시할 로어북이 없습니다.</p>}
          {visibleLoreEntries.map(entry => {
            const selected = focusLoreKeySet.has(entry.key);
            return (
              <button
                key={entry.key}
                type="button"
                className={`illust-helper-lore-row${selected ? " selected" : ""}`}
                aria-pressed={selected}
                onClick={() => onToggleFocusLore({ source: entry.source, entry_id: entry.entry_id, title: entry.title })}
              >
                <strong>{entry.title}</strong>
                <small>{entry.source} · {entry.linked.length ? `연결: ${entry.linked.join(", ")}` : "미연결"}</small>
              </button>
            );
          })}
          {remainingLoreEntries > 0 && (
            <button
              type="button"
              className="button secondary small illust-helper-list-more"
              onClick={() => setLoreVisibleCount(count => Math.min(filteredLoreEntries.length, count + LORE_PAGE_SIZE))}
            >
              더 보기 ({remainingLoreEntries}개 남음)
            </button>
          )}
        </div>
      </>}

      {sidebarTab === "rules" && (
        <div className="illust-helper-rules-summary">
          <div className="illust-actions">
            <Badge>{activeWordRulesCount} / {wordRules.length} 활성</Badge>
            <Badge tone="lavender">POSITIVE W:{positiveWhitelistCount} / B:{positiveBlacklistCount}</Badge>
          </div>
          <button
            type="button"
            className="button secondary small"
            disabled={disabled}
            onClick={onRequestRulesCheck}
          >
            <Wrench size={13} />규칙 전체 점검 요청
          </button>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {wordRules.map((rule, idx) => (
              <div key={rule.id || idx} className={`illust-helper-rule-item${rule.enabled === false ? " disabled" : ""}`}>
                <strong>{WORD_RULE_TYPE_LABELS[rule.type] || rule.type}</strong>
                {rule.single_character_only && <> · <small>1인 전용</small></>}
                <div>
                  {rule.type === "weight_clamp" && `최대 가중치 ±${rule.clamp_value}`}
                  {rule.type === "replace" && `'${rule.source || ""}' → '${rule.target || ""}'`}
                  {rule.type === "remove" && `${rule.trigger ? `감지 '${rule.trigger}' → ` : ""}패턴 '${rule.pattern || ""}'`}
                  {rule.type === "weight" && `'${rule.source || ""}' → ${rule.remove_weight ? "가중치 제거" : rule.weight}`}
                  {rule.type === "insert" && `'${rule.word || rule.source || ""}' 삽입`}
                  {rule.type === "character_alias" && `'${rule.source || ""}' → '${rule.target || ""}'`}
                  {String(rule.type || "").startsWith("char_") && `감지 '${rule.trigger || ""}'${rule.target ? ` → '${rule.target}'` : ""}`}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
      {sidebarTab === "backups" && <>
        <div className="illust-helper-sidebar-controls">
          <div className="illust-helper-backup-filter-row">
            <select
              aria-label="백업 모아보기"
              value={backupFilter}
              onChange={event => setBackupFilter(event.target.value)}
            >
              <option value={botBackupFilter}>이 봇 최근 백업 ({botName})</option>
              <option value="all">전체 최근 백업</option>
              {!!recentSessions.length && (
                <optgroup label="최근 흐름 임시 그룹">
                  {recentSessions.map(run => (
                    <option key={run.id} value={`flow:${run.id}`}>
                      {run.group_label} · {formatBackupMtime(run.created_at)} ({run.backup_count}장)
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
            <button
              type="button"
              className="icon-button"
              title="최근 삽화 백업 새로고침"
              aria-label="최근 삽화 백업 새로고침"
              disabled={backupLoading}
              onClick={() => { onReloadFlowHistory?.(); setBackupRevision(v => v + 1); }}
            >
              <RefreshCw size={14} />
            </button>
          </div>

          {!!recentSessions.length && (
            <div className="illust-helper-filter-pills" role="group" aria-label="최근 흐름 세션 바로가기">
              {recentSessions.slice(0, 4).map(run => {
                const value = `flow:${run.id}`;
                const active = backupFilter === value;
                return (
                  <button
                    key={run.id}
                    type="button"
                    aria-pressed={active}
                    title={run.label}
                    onClick={() => setBackupFilter(active ? botBackupFilter : value)}
                  >
                    <GitBranch size={10} /> {run.group_label} ({run.backup_count})
                  </button>
                );
              })}
            </div>
          )}

          <input
            type="search"
            value={backupSearch}
            placeholder="백업 파일명 검색"
            onChange={event => setBackupSearch(event.target.value)}
          />

          <div className="illust-helper-sidebar-bulk">
            <span>{focusBackups.length} / {MAX_FOCUS_BACKUPS}장 선택{backupTotal > 0 ? ` · 총 ${backupTotal.toLocaleString()}장` : ""}</span>
            <div>
              <button
                type="button"
                className="button secondary small"
                disabled={!backupItems.length || focusBackups.length >= MAX_FOCUS_BACKUPS}
                onClick={() => onAddFocusBackups(backupItems)}
              >
                최신 선택
              </button>
              <button
                type="button"
                className="button small"
                disabled={!focusBackups.length}
                onClick={onClearFocusBackups}
              >
                해제
              </button>
            </div>
          </div>
        </div>

        <div className="illust-helper-sidebar-list">
          {backupError && <p className="field-error" style={{ margin: 0 }}>{backupError}</p>}
          {backupLoading && !backupItems.length && <p className="field-help" style={{ padding: 8 }} role="status">최근 삽화 백업을 불러오는 중…</p>}
          {!backupLoading && !backupError && !backupItems.length && (
            <div style={{ padding: 8 }}>
              <p className="field-help" style={{ margin: "0 0 8px" }}>
                {backupFilter === botBackupFilter
                  ? `'${botName}' 봇으로 기록된 최근 백업이 없습니다.`
                  : "조건에 맞는 최근 삽화 백업이 없습니다."}
              </p>
              {backupFilter !== "all" && (
                <button type="button" className="button secondary small" onClick={() => setBackupFilter("all")}>
                  전체 최근 백업 보기
                </button>
              )}
            </div>
          )}
          {!!backupItems.length && (
            <div className="illust-helper-backup-grid">
              {backupItems.map(item => {
                const selected = focusBackupSet.has(item.name);
                const limitReached = !selected && focusBackups.length >= MAX_FOCUS_BACKUPS;
                const charLabel = item.characters.length
                  ? (item.characters.length > 1 ? `${item.characters[0]} +${item.characters.length - 1}` : item.characters[0])
                  : (item.botName || item.name);
                return (
                  <div key={item.name} className={`illust-helper-backup-card${selected ? " selected" : ""}`}>
                    <button
                      type="button"
                      className="illust-helper-backup-select"
                      aria-pressed={selected}
                      disabled={limitReached}
                      title={limitReached ? `백업은 한 번에 최대 ${MAX_FOCUS_BACKUPS}장까지 선택할 수 있습니다.` : `${item.name}${item.characters.length ? ` · ${item.characters.join(", ")}` : ""}`}
                      onClick={() => onToggleFocusBackup(item)}
                    >
                      <div className="illust-helper-backup-thumb">
                        <img src={item.thumbnailUrl || item.imageUrl} alt={item.name} loading="lazy" decoding="async" />
                        {selected && <span className="illust-helper-backup-check" aria-hidden="true"><Check size={12} /></span>}
                      </div>
                      <div className="illust-helper-backup-meta">
                        <strong>{charLabel}</strong>
                        <small>{formatBackupMtime(item.mtime) || item.name}</small>
                      </div>
                    </button>
                    <button
                      type="button"
                      className="illust-helper-backup-zoom"
                      aria-label={`${item.name} 이미지 크게 보기`}
                      title="이미지 크게 보기"
                      onClick={() => onPreviewImage({ src: item.imageUrl || item.thumbnailUrl, title: `${item.name}${item.characters.length ? ` · ${item.characters.join(", ")}` : ""}` })}
                    >
                      <ZoomIn size={12} />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
          {backupHasMore && (
            <button
              type="button"
              className="button secondary small illust-helper-list-more"
              disabled={backupLoading}
              onClick={() => {
                backupFetchController.current?.abort();
                const controller = new AbortController();
                backupFetchController.current = controller;
                void loadBackupsPage(backupNextOffset, controller.signal);
              }}
            >
              {backupLoading ? "불러오는 중…" : "더 불러오기"}
            </button>
          )}
        </div>
      </>}
    </aside>
  );
});

function operationMatchesFilter(op: IllustrationData, needle: string): boolean {
  if (!needle) return true;
  const preview = op.preview || {};
  const parts: string[] = [
    String(op.title || ""),
    String(op.badge || ""),
    String(op.reason || ""),
    String(preview.character || ""),
    String(preview.profile_label || ""),
  ];
  if (preview.tag_diffs && typeof preview.tag_diffs === "object") {
    for (const diff of Object.values(preview.tag_diffs as Record<string, IllustrationData>)) {
      parts.push(String(diff.label || ""));
      for (const entry of (diff.added || []) as IllustrationData[]) parts.push(String(entry.tag || ""), String(entry.desc || ""));
      for (const entry of (diff.removed || []) as IllustrationData[]) parts.push(String(entry.tag || ""), String(entry.desc || ""));
    }
  }
  return parts.join(" ").toLowerCase().includes(needle);
}

const ProposalOperationsSection = memo(function ProposalOperationsSection({
  prop,
  checkedIds,
  tagOverrides,
  metaOverrides,
  readOnly,
  busy,
  running,
  isApplied,
  api,
  onSelectProposalOps,
  onToggleProposalOp,
  onToggleTagOverride,
  onToggleMetaOverride,
  onOpenTagEditor,
}: {
  prop: IllustrationData;
  checkedIds: string[];
  tagOverrides: TagOverrideMap;
  metaOverrides: MetaOverrideMap;
  readOnly: boolean;
  busy: boolean;
  running: boolean;
  isApplied: boolean;
  api: BotApi;
  onSelectProposalOps: (proposalId: string, opIds: string[]) => void;
  onToggleProposalOp: (proposalId: string, opId: string, checked: boolean) => void;
  onToggleTagOverride: (proposalId: string, opId: string, field: string, mode: "add" | "remove", tag: string) => void;
  onToggleMetaOverride: (proposalId: string, opId: string, field: string) => void;
  onOpenTagEditor?: (characterName: string, cardId?: string) => void;
}) {
  const allOps: IllustrationData[] = Array.isArray(prop.operations) ? prop.operations : EMPTY_LIST;
  const isLarge = allOps.length > 8;
  const [opSearch, setOpSearch] = useState("");
  const [visibleCount, setVisibleCount] = useState(OP_PAGE_SIZE);

  useEffect(() => { setVisibleCount(OP_PAGE_SIZE); }, [opSearch, prop.id]);

  const needle = opSearch.trim().toLowerCase();
  const filteredOps = useMemo(
    () => (needle ? allOps.filter(op => operationMatchesFilter(op, needle)) : allOps),
    [allOps, needle],
  );
  const displayedOps = isLarge ? filteredOps.slice(0, visibleCount) : filteredOps;
  const remainingCount = filteredOps.length - displayedOps.length;
  const appliedIdSet = useMemo(() => new Set<string>(prop.applied_ids || []), [prop.applied_ids]);
  const filteredApplicableIds = useMemo(
    () => filteredOps.filter(op => isOpApplicable(op, readOnly) && !appliedIdSet.has(op.id)).map(op => op.id),
    [filteredOps, readOnly, appliedIdSet],
  );

  return <>
    {isLarge && (
      <div className="illust-helper-proposal-filter">
        <input
          type="search"
          value={opSearch}
          placeholder="변경 카드 필터 (캐릭터·카드명·태그)"
          aria-label="변경 제안 내 카드 검색"
          onChange={event => setOpSearch(event.target.value)}
        />
        <span className="field-help">
          {needle ? `검색 ${filteredOps.length} / ${allOps.length}건` : `전체 ${allOps.length}건`}
        </span>
        {needle && !isApplied && filteredApplicableIds.length > 0 && (
          <div className="illust-actions">
            <button
              type="button"
              className="button secondary small"
              disabled={busy || running}
              onClick={() => onSelectProposalOps(prop.id, [...new Set([...checkedIds, ...filteredApplicableIds])])}
            >
              표시 선택
            </button>
            <button
              type="button"
              className="button small"
              disabled={busy || running}
              onClick={() => {
                const visibleSet = new Set(filteredApplicableIds);
                onSelectProposalOps(prop.id, checkedIds.filter(id => !visibleSet.has(id)));
              }}
            >
              표시 해제
            </button>
          </div>
        )}
      </div>
    )}

    <div className="illust-helper-op-list">
      {!displayedOps.length && <p className="field-help" style={{ margin: 0 }}>필터 조건에 맞는 변경 항목이 없습니다.</p>}
      {displayedOps.map((op: IllustrationData) => {
        const opApplicable = isOpApplicable(op, readOnly);
        const checked = opApplicable && checkedIds.includes(op.id);
        const opApplied = appliedIdSet.has(op.id);
        const composite = `${prop.id}:${op.id}`;
        const opOv = tagOverrides[composite] || {};
        const excludedMetaFields = metaOverrides[composite] || EMPTY_STRING_LIST;
        const preview = op.preview || {};

        return (
          <div key={op.id} className={`illust-helper-op-card${op.valid ? "" : " invalid"}`}>
            <div className="illust-helper-op-head">
              <label className="illust-helper-op-title">
                {opApplicable && !opApplied && !isApplied && (
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={busy || running}
                    onChange={event => onToggleProposalOp(prop.id, op.id, event.target.checked)}
                  />
                )}
                {op.thumbnail_url && (
                  <span className="illust-helper-char-thumb" style={{ width: 28, height: 28 }}>
                    <img src={api.media(withThumbnailParam(op.thumbnail_url))} alt="" width={28} height={28} loading="lazy" decoding="async" />
                  </span>
                )}
                <Badge tone={op.valid ? "lavender" : "rose"}>{op.badge || op.kind}</Badge>
                <strong>{op.title}</strong>
                {opApplied && <Badge tone="green">반영됨</Badge>}
              </label>
              {onOpenTagEditor && preview.character && ["update_character_card", "update_character_shared_negative", "add_character_profile"].includes(op.kind) && (
                <button type="button" className="button secondary small" onClick={() => onOpenTagEditor(preview.character, preview.profile_id)}>
                  <Settings size={12} />태그 편집
                </button>
              )}
            </div>

            {op.reason && <p className="illust-helper-op-reason">{op.reason}</p>}
            {op.kind === "update_tracked_state" && (preview.history_title || preview.target_label) && (
              <div className="illust-helper-op-context">
                {preview.history_title && <span title={preview.history_id || preview.history_title}>채팅: {preview.history_title}</span>}
                {preview.target_label && <span>대상: {preview.target_label}</span>}
              </div>
            )}
            {op.valid && readOnly && !opApplicable && !opApplied && (
              <p className="field-help" style={{ margin: 0 }}>배포 봇 읽기 전용 항목으로 적용할 수 없습니다. 최근 추적 상태 변경안만 적용할 수 있습니다.</p>
            )}
            {!!op.warnings?.length && op.warnings.map((w: string, i: number) => <p key={i} className="field-error" style={{ margin: 0 }}>{w}</p>)}

            {/* Tag Diff Chips */}
            {preview.tag_diffs && Object.entries(preview.tag_diffs as Record<string, IllustrationData>).map(([fieldKey, diff]) => {
              const fOv = opOv[fieldKey] || { exclude_add: [], exclude_remove: [] };
              const interactive = !opApplied && !isApplied && opApplicable && op.kind !== "add_character_profile";
              return (
                <div key={fieldKey} className="illust-helper-tag-diff-row">
                  <div className="illust-helper-tag-diff-label">
                    <span>{diff.label || fieldKey}</span>
                    <span>유지 {diff.kept_count}개 · +{diff.added.length} / -{diff.removed.length}{interactive ? " (칩 클릭 시 제외)" : ""}</span>
                  </div>
                  <div className="illust-helper-tag-diff-chips">
                    {(diff.added as IllustrationData[]).map(entry => {
                      const excluded = fOv.exclude_add.includes(entry.tag);
                      return (
                        <button
                          key={`+${entry.tag}`}
                          type="button"
                          disabled={!interactive}
                          className={`illust-helper-diff-chip add${excluded ? " excluded" : ""}`}
                          onClick={() => onToggleTagOverride(prop.id, op.id, fieldKey, "add", entry.tag)}
                          title={interactive ? (excluded ? "클릭하여 추가에 다시 포함" : "클릭하여 이 추가 태그 제외") : undefined}
                        >
                          + <TagLabel tag={entry.tag} sub={entry.sub} description={entry.desc} descriptions />
                        </button>
                      );
                    })}
                    {(diff.removed as IllustrationData[]).map(entry => {
                      const excluded = fOv.exclude_remove.includes(entry.tag);
                      return (
                        <button
                          key={`-${entry.tag}`}
                          type="button"
                          disabled={!interactive}
                          className={`illust-helper-diff-chip remove${excluded ? " excluded" : ""}`}
                          onClick={() => onToggleTagOverride(prop.id, op.id, fieldKey, "remove", entry.tag)}
                          title={interactive ? (excluded ? "클릭하여 삭제에 다시 포함" : "클릭하여 이 태그 유지") : undefined}
                        >
                          - <TagLabel tag={entry.tag} sub={entry.sub} description={entry.desc} descriptions />
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}

            {/* Metadata Diffs */}
            {Array.isArray(preview.meta_diffs) && preview.meta_diffs.map((md: IllustrationData) => {
              const fieldKey = String(md.field || "");
              const metaExcludable = isMetaDiffExcludable(String(op.kind || ""), md);
              const metaInteractive = !opApplied && !isApplied && opApplicable && metaExcludable;
              const metaExcluded = metaExcludable && excludedMetaFields.includes(fieldKey);
              return (
                <div key={md.field} className={`illust-helper-meta-diff${metaExcluded ? " excluded" : ""}`}>
                  <div className="illust-helper-meta-diff-head">
                    <span className="illust-helper-meta-diff-title">
                      <strong>{md.label}</strong>
                      {metaExcluded && <Badge tone="neutral">제외됨</Badge>}
                    </span>
                    {metaInteractive && (
                      <button
                        type="button"
                        className={`illust-helper-meta-toggle${metaExcluded ? " excluded" : ""}`}
                        aria-pressed={metaExcluded}
                        onClick={() => onToggleMetaOverride(prop.id, op.id, fieldKey)}
                        title={metaExcluded ? "클릭하여 이 항목 변경 다시 포함" : "클릭하여 이 항목 변경 제외"}
                      >
                        {metaExcluded ? <><RotateCcw size={11} />다시 포함</> : <><X size={11} />적용 제외</>}
                      </button>
                    )}
                  </div>
                  <div className="illust-helper-diff-pane before">{md.before || "(비어 있음)"}</div>
                  <div className="illust-helper-diff-pane after">{md.after || "(비어 있음)"}</div>
                </div>
              );
            })}

            {/* Lore Link/Unlink Preview */}
            {Array.isArray(preview.entries) && preview.entries.length > 0 && (
              <ul className="illust-helper-rule-diff-list">
                {preview.entries.map((entry: IllustrationData) => (
                  <li key={`${entry.source}:${entry.entry_id}`} className={op.kind === "link_character_lore" ? "add" : "remove"}>
                    <strong>{op.kind === "link_character_lore" ? "+" : "-"} {entry.title}</strong>
                    <small>({entry.source}{entry.keys?.length ? ` · 키: ${entry.keys.join(", ")}` : ""})</small>
                  </li>
                ))}
              </ul>
            )}

            {/* Lore Upsert Content Diff */}
            {op.kind === "upsert_character_lore" && preview.after && (
              <div className="illust-helper-meta-diff">
                <strong>{preview.after.title} · 활성화키: {(preview.after.keys || []).join(", ") || "없음"}</strong>
                <div className="illust-helper-diff-pane before">{preview.before ? preview.before.content || "(본문 없음)" : "(신규 항목)"}</div>
                <div className="illust-helper-diff-pane after">{preview.after.content || "(본문 없음)"}</div>
              </div>
            )}

            {/* Word Rules Diff */}
            {op.kind === "update_word_rules" && Array.isArray(preview.changes) && (
              <ul className="illust-helper-rule-diff-list">
                {preview.changes.map((chg: IllustrationData, idx: number) => (
                  <li key={idx} className={chg.action === "add" ? "add" : chg.action === "remove" ? "remove" : ""}>
                    <Badge>{chg.action === "add" ? "추가" : chg.action === "remove" ? "삭제" : "수정"}</Badge>
                    <span>{chg.summary}</span>
                  </li>
                ))}
              </ul>
            )}

            {/* Positive Rules Diff */}
            {op.kind === "update_positive_rules" && (
              <div className="illust-helper-tag-diff-row">
                <div className="illust-helper-tag-diff-label">
                  <span>모든 봇 공통 POSITIVE 규칙</span>
                </div>
                <div className="illust-helper-tag-diff-chips">
                  {(preview.whitelist_added || []).map((t: string) => <span key={`wa:${t}`} className="illust-helper-diff-chip add">+ 화이트: {t}</span>)}
                  {(preview.whitelist_removed || []).map((t: string) => <span key={`wr:${t}`} className="illust-helper-diff-chip remove">- 화이트: {t}</span>)}
                  {(preview.blacklist_added || []).map((t: string) => <span key={`ba:${t}`} className="illust-helper-diff-chip add">+ 블랙: {t}</span>)}
                  {(preview.blacklist_removed || []).map((t: string) => <span key={`br:${t}`} className="illust-helper-diff-chip remove">- 블랙: {t}</span>)}
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>

    {isLarge && remainingCount > 0 && (
      <div className="illust-helper-proposal-more">
        <button
          type="button"
          className="button secondary small"
          onClick={() => setVisibleCount(count => Math.min(filteredOps.length, count + OP_PAGE_SIZE))}
        >
          더 보기 ({remainingCount}건 남음)
        </button>
        <button
          type="button"
          className="button small"
          onClick={() => setVisibleCount(filteredOps.length)}
        >
          모두 보기
        </button>
      </div>
    )}
  </>;
});

const HelperGeneratedPreviews = memo(function HelperGeneratedPreviews({
  previews,
  api,
  live = false,
  disabled = false,
  onPreviewImage,
  onPrefillPrompt,
}: {
  previews: IllustrationData[];
  api: BotApi;
  live?: boolean;
  disabled?: boolean;
  onPreviewImage: (preview: { src: string; title: string }) => void;
  onPrefillPrompt?: (text: string) => void;
}) {
  if (!Array.isArray(previews) || !previews.length) return null;
  return (
    <section className="illust-helper-previews" aria-label="캐릭터 테스트 생성 이미지">
      <div className="illust-helper-previews-head">
        <strong><Images size={13} />테스트 생성 결과 ({previews.length}장)</strong>
        {live && <span className="field-help">생성 완료 즉시 표시됩니다.</span>}
      </div>
      <div className="illust-helper-preview-grid">
        {previews.map((pv, idx) => {
          const src = pv.url ? api.media(pv.url) : "";
          const attemptLabel = `시도 #${pv.attempt || idx + 1}`;
          const modelLabel = String(pv.model_family || "").toUpperCase() || "MODEL";
          const styleLabel = pv.prompt_style === "moss_natural" ? "자연어" : "태그";
          const refLabel = pv.use_reference ? "레퍼런스 포함" : "태그 단독";
          const framingLabel = String(pv.framing_label || pv.framing || "");
          const warnings: string[] = Array.isArray(pv.lint_warnings) ? pv.lint_warnings : [];
          return (
            <article key={pv.id || idx} className="illust-helper-preview-card">
              <button
                type="button"
                className="illust-helper-preview-thumb"
                disabled={!src}
                title={`${pv.character || ""} · ${attemptLabel} 크게 보기`}
                onClick={() => src && onPreviewImage({
                  src,
                  title: `${pv.character || "캐릭터"} · ${attemptLabel} (${modelLabel} · ${styleLabel} · Seed ${pv.seed ?? "-"})`,
                })}
              >
                {src ? <img src={src} alt={`${pv.character || "캐릭터"} ${attemptLabel}`} loading="lazy" decoding="async" /> : <Images size={20} />}
              </button>
              <div className="illust-helper-preview-meta">
                <div className="illust-helper-preview-badges">
                  <Badge tone="lavender">{attemptLabel}</Badge>
                  <Badge>{modelLabel}</Badge>
                  <Badge>{styleLabel}</Badge>
                  <Badge>{refLabel}</Badge>
                  {framingLabel && <Badge>{framingLabel}</Badge>}
                </div>
                <small className="illust-helper-preview-seed">
                  {pv.character || ""}{pv.profile_label ? ` · ${pv.profile_label}` : ""}{pv.seed != null ? ` · Seed ${pv.seed}` : ""}
                </small>
                {warnings.length > 0 && (
                  <p className="field-error" style={{ margin: 0, fontSize: 11 }}>
                    자연어 태그 점검 경고 {warnings.length}건
                  </p>
                )}
                {pv.rendered_prompt && (
                  <details className="illust-helper-preview-prompt">
                    <summary>테스트 프롬프트 확인</summary>
                    <pre>{pv.rendered_prompt}</pre>
                    {warnings.length > 0 && (
                      <ul className="illust-helper-preview-warnings">
                        {warnings.map((w, wi) => <li key={wi}>{w}</li>)}
                      </ul>
                    )}
                  </details>
                )}
                {!live && onPrefillPrompt && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={disabled}
                    onClick={() => onPrefillPrompt(`${pv.character || "캐릭터"} 테스트 생성 #${pv.attempt || idx + 1} (${pv.id}) 이미지 피드백: `)}
                  >
                    <RefreshCw size={11} />피드백 후 재생성
                  </button>
                )}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
});

const HelperFeed = memo(function HelperFeed({
  feedRef,
  onScroll,
  messages,
  pending,
  snapshots,
  selectedOps,
  tagOverrides,
  metaOverrides,
  readOnly,
  busy,
  running,
  api,
  onRollbackSnapshot,
  onApplyProposal,
  onCancelRun,
  onSelectProposalOps,
  onToggleProposalOp,
  onToggleTagOverride,
  onToggleMetaOverride,
  onPreviewImage,
  onPrefillPrompt,
  onOpenTagEditor,
}: {
  feedRef: RefObject<HTMLDivElement | null>;
  onScroll: (event: UIEvent<HTMLDivElement>) => void;
  messages: IllustrationData[];
  pending: IllustrationData | null | undefined;
  snapshots: HelperSnapshotMeta[];
  selectedOps: Record<string, string[]>;
  tagOverrides: TagOverrideMap;
  metaOverrides: MetaOverrideMap;
  readOnly: boolean;
  busy: boolean;
  running: boolean;
  api: BotApi;
  onRollbackSnapshot: (snapshotId: string) => void;
  onApplyProposal: (proposalId: string) => void;
  onCancelRun: () => void;
  onSelectProposalOps: (proposalId: string, opIds: string[]) => void;
  onToggleProposalOp: (proposalId: string, opId: string, checked: boolean) => void;
  onToggleTagOverride: (proposalId: string, opId: string, field: string, mode: "add" | "remove", tag: string) => void;
  onToggleMetaOverride: (proposalId: string, opId: string, field: string) => void;
  onPreviewImage: (preview: { src: string; title: string }) => void;
  onPrefillPrompt: (text: string) => void;
  onOpenTagEditor?: (characterName: string, cardId?: string) => void;
}) {
  const snapshotsById = useMemo(
    () => new Map(snapshots.map(snap => [snap.id, snap])),
    [snapshots],
  );

  return (
    <div
      className="illust-helper-feed"
      ref={feedRef}
      role="log"
      aria-label="헬퍼 대화 기록"
      onScroll={onScroll}
    >
      {!messages.length && !pending && (
        <div className="illust-helper-welcome">
          <Sparkles size={26} />
          <h3>무엇을 도와드릴까요?</h3>
          <p>
            왼쪽에서 캐릭터·카드 태그·로어북·최근 삽화 백업을 탐색·선택하거나 <code>@이름</code>으로 지목해서 편하게 지시해 보세요.<br />
            필요할 때 헬퍼가 알아서 전체 카드 일괄 탐색·백업 이미지·프롬프트·최근 추적 상태·로어북·매칭 규칙·대표 이미지를 확인하고 변경 전/후 카드로 정리해 드립니다.
          </p>
          <div className="illust-helper-welcome-caps">
            <Badge>MOSS 자연어 태그 작성</Badge>
            <Badge>테스트 생성·피드백 재생성</Badge>
            <Badge>전체 카드 일괄 탐색·수정</Badge>
            <Badge>최근 추적 상태(복장·머리·프로필) 수정</Badge>
            <Badge>최근 삽화 백업 불러오기·진단</Badge>
            <Badge>태그 추가·정리 (한글 툴팁)</Badge>
            <Badge>로어북 검색·연결·요약</Badge>
            <Badge>필요 시 이미지 자동 확인</Badge>
            <Badge>매칭 규칙 미호출 진단</Badge>
            <Badge>1클릭 되돌리기</Badge>
          </div>
        </div>
      )}

      {messages.map(msg => {
        if (msg.role === "event") {
          const snap = msg.snapshot_id ? snapshotsById.get(msg.snapshot_id) : undefined;
          return (
            <div key={msg.id} className="illust-helper-event">
              <span><Check size={13} style={{ verticalAlign: "-2px", marginRight: 5 }} />{msg.text}</span>
              <div className="illust-actions">
                <time>{formatTime(msg.created_at)}</time>
                {msg.kind === "apply" && canRollbackSnapshot(snap, readOnly) && snap && (
                  <button type="button" className="button secondary small" disabled={busy || running} onClick={() => onRollbackSnapshot(snap.id)}>
                    <RotateCcw size={12} />되돌리기
                  </button>
                )}
              </div>
            </div>
          );
        }

        if (msg.role === "user") {
          return (
            <article key={msg.id} className="illust-helper-msg user">
              <div className="illust-helper-msg-head">
                <div><strong>나</strong></div>
                <time>{formatTime(msg.created_at)}</time>
              </div>
              {!!msg.mentions?.length && (
                <div className="illust-helper-mentions">
                  {msg.mentions.map((m: string, idx: number) => <Badge key={`${m}:${idx}`} tone="lavender">@{m}</Badge>)}
                </div>
              )}
              {(!!msg.uploaded_images?.length || !!msg.attached_backups?.length) && (
                <div className="illust-helper-uploads">
                  {(msg.attached_backups || []).map((bk: IllustrationData) => {
                    const thumbSrc = illustrationMedia(bk.thumbnail_url || bk.image_url || "");
                    const fullSrc = illustrationMedia(bk.image_url || bk.thumbnail_url || "");
                    const chars = Array.isArray(bk.characters) && bk.characters.length ? ` · ${bk.characters.join(", ")}` : "";
                    return (
                      <button
                        key={`bk:${bk.name}`}
                        type="button"
                        className="illust-helper-upload-thumb illust-helper-msg-backup"
                        style={{ padding: 0, cursor: "zoom-in" }}
                        title={`삽화 백업: ${bk.name}${chars}`}
                        onClick={() => onPreviewImage({ src: fullSrc, title: `삽화 백업 · ${bk.name}${chars}` })}
                      >
                        <img src={thumbSrc} alt={bk.name || "삽화 백업"} loading="lazy" decoding="async" />
                        <span className="illust-helper-msg-backup-tag">백업</span>
                      </button>
                    );
                  })}
                  {(msg.uploaded_images || []).map((img: IllustrationData) => (
                    <button
                      key={img.id}
                      type="button"
                      className="illust-helper-upload-thumb"
                      style={{ padding: 0, cursor: "zoom-in" }}
                      onClick={() => onPreviewImage({ src: api.media(img.url), title: img.name || "첨부 이미지" })}
                    >
                      <img src={api.media(img.url)} alt={img.name || "첨부 이미지"} loading="lazy" decoding="async" />
                    </button>
                  ))}
                </div>
              )}
              <p className="illust-helper-user-text">{msg.text}</p>
            </article>
          );
        }

        const prop = msg.proposal;
        const steps: HelperStep[] = msg.steps || [];
        const checkedIds = prop ? (selectedOps[prop.id] || []) : [];
        const appliedIdSet = new Set<string>(prop?.applied_ids || []);
        const validOps: IllustrationData[] = prop ? (prop.operations || []).filter((op: IllustrationData) => op.valid) : [];
        const applicableOps: IllustrationData[] = validOps.filter((op: IllustrationData) => isOpApplicable(op, readOnly) && !appliedIdSet.has(op.id));
        const checkedApplicableIds = checkedIds.filter(id => applicableOps.some((op: IllustrationData) => op.id === id));
        const isApplied = prop?.status === "applied" || prop?.status === "rolled_back";
        const snapForProp = prop?.rollback_snapshot_id ? snapshotsById.get(prop.rollback_snapshot_id) || null : null;

        const cacheStats = msg.cache_stats;
        const cachePct = cacheStats && Number(cacheStats.prompt_tokens) > 0 && Number(cacheStats.cached_tokens) > 0
          ? Math.min(100, Math.round((Number(cacheStats.cached_tokens) / Number(cacheStats.prompt_tokens)) * 100))
          : 0;
        const generatedPreviews: IllustrationData[] = Array.isArray(msg.generated_previews) ? msg.generated_previews : EMPTY_LIST;

        return (
          <article key={msg.id} className="illust-helper-msg assistant">
            <div className="illust-helper-msg-head">
              <div>
                <strong>AI 헬퍼</strong>
                {msg.slot_used && <Badge tone="neutral">{String(msg.slot_used).toUpperCase()}{msg.model_used ? ` · ${msg.model_used}` : ""}</Badge>}
                {cachePct > 0 && (
                  <Badge tone="green">
                    캐시 {cachePct}%
                  </Badge>
                )}
              </div>
              <time>{formatTime(msg.created_at)}</time>
            </div>

            {!!steps.length && (
              <details className="illust-helper-steps">
                <summary><ChevronRight size={14} />실행한 스킬 {steps.length}건 확인</summary>
                <ul className="illust-helper-steps-list">
                  {steps.map(step => (
                    <li key={step.id} className={step.status}>
                      {step.status === "error" ? <AlertCircle size={12} /> : <Check size={12} />}
                      <strong>{step.label}</strong>
                      <span>· {step.summary}</span>
                    </li>
                  ))}
                </ul>
              </details>
            )}

            <HelperMarkdown text={msg.text} />

            {generatedPreviews.length > 0 && (
              <HelperGeneratedPreviews
                previews={generatedPreviews}
                api={api}
                disabled={busy || running}
                onPreviewImage={onPreviewImage}
                onPrefillPrompt={onPrefillPrompt}
              />
            )}

            {prop && Array.isArray(prop.operations) && prop.operations.length > 0 && (
              <section className="illust-helper-proposal" aria-label="변경 제안 검토">
                <div className="illust-helper-proposal-head">
                  <h4><Sparkles size={14} />{prop.summary || "변경 제안"} <ProposalStatusBadge status={prop.status} /></h4>
                  {!isApplied && applicableOps.length > 1 && (
                    <div className="illust-actions">
                      <button type="button" className="button secondary small" disabled={busy || running} onClick={() => onSelectProposalOps(prop.id, applicableOps.map(o => o.id))}>모두 선택</button>
                      <button type="button" className="button small" disabled={busy || running} onClick={() => onSelectProposalOps(prop.id, [])}>선택 해제</button>
                    </div>
                  )}
                </div>

                <ProposalOperationsSection
                  prop={prop}
                  checkedIds={checkedIds}
                  tagOverrides={tagOverrides}
                  metaOverrides={metaOverrides}
                  readOnly={readOnly}
                  busy={busy}
                  running={running}
                  isApplied={isApplied}
                  api={api}
                  onSelectProposalOps={onSelectProposalOps}
                  onToggleProposalOp={onToggleProposalOp}
                  onToggleTagOverride={onToggleTagOverride}
                  onToggleMetaOverride={onToggleMetaOverride}
                  onOpenTagEditor={onOpenTagEditor}
                />

                {!!prop.apply_errors?.length && (
                  <IllustrationFeedback error={prop.apply_errors.join("\n")} />
                )}

                <div className="illust-helper-proposal-footer">
                  <span className="field-help">
                    {isApplied
                      ? prop.status === "rolled_back" ? "이 변경안은 되돌려졌습니다." : "변경안이 저장되었습니다."
                      : readOnly
                        ? applicableOps.length
                          ? `적용 가능한 추적 상태 ${applicableOps.length}건 중 ${checkedApplicableIds.length}건 선택됨`
                          : appliedIdSet.size > 0
                            ? "적용 가능한 추적 상태가 반영되었습니다. (배포 봇 읽기 전용 항목 제외)"
                            : "배포 봇 읽기 전용 상태에서는 적용할 수 없습니다."
                        : `유효한 항목 ${validOps.length}건 중 ${checkedApplicableIds.length}건 선택됨`}
                  </span>
                  <div className="illust-actions">
                    {!isApplied && (
                      <button
                        type="button"
                        className="button primary"
                        disabled={busy || running || !checkedApplicableIds.length}
                        onClick={() => onApplyProposal(prop.id)}
                      >
                        <Check size={14} />선택 항목 적용 ({checkedApplicableIds.length}건)
                      </button>
                    )}
                    {canRollbackSnapshot(snapForProp, readOnly) && snapForProp && (
                      <button
                        type="button"
                        className="button secondary"
                        disabled={busy || running}
                        onClick={() => onRollbackSnapshot(snapForProp.id)}
                      >
                        <RotateCcw size={12} />이 적용 되돌리기
                      </button>
                    )}
                  </div>
                </div>
              </section>
            )}
          </article>
        );
      })}

      {/* Live Agent Execution Card */}
      {pending && (
        <div className="illust-helper-pending" role="status" aria-live="polite">
          <div className="illust-helper-pending-head">
            <div className="illust-actions">
              <LoaderCircle size={15} className="illust-helper-spin" />
              <strong>{pending.stage_label || "헬퍼가 작업 중입니다…"}</strong>
            </div>
            <button type="button" className="button danger small" disabled={busy} onClick={onCancelRun}>
              <Square size={12} />중지
            </button>
          </div>
          {!!pending.steps?.length && (
            <ul className="illust-helper-steps-list">
              {(pending.steps as HelperStep[]).map(step => (
                <li key={step.id} className={step.status}>
                  {step.status === "running" ? <LoaderCircle size={12} className="illust-helper-spin" /> : step.status === "error" ? <AlertCircle size={12} /> : <Check size={12} />}
                  <strong>{step.label}</strong>
                  <span>· {step.summary}</span>
                </li>
              ))}
            </ul>
          )}
          {!!pending.generated_previews?.length && (
            <HelperGeneratedPreviews
              previews={pending.generated_previews as IllustrationData[]}
              api={api}
              live
              disabled
              onPreviewImage={onPreviewImage}
            />
          )}
          <span className="field-help">모달을 최소화해도 백그라운드에서 작업이 계속 진행됩니다.</span>
        </div>
      )}
    </div>
  );
});

const HelperComposer = memo(function HelperComposer({
  characterRows,
  allLoreEntries,
  focusChars,
  focusLore,
  focusBackups,
  disabled,
  uploadsRef,
  clearUploadsRef,
  prefillRef,
  onAddFocusChar,
  onRemoveFocusChar,
  onAddFocusLore,
  onRemoveFocusLore,
  onRemoveFocusBackup,
  onClearFocus,
  onOpenBackups,
  onPreviewImage,
  onSendMessage,
}: {
  characterRows: CharacterRow[];
  allLoreEntries: LoreEntryRow[];
  focusChars: string[];
  focusLore: FocusLore[];
  focusBackups: FocusBackup[];
  disabled: boolean;
  uploadsRef: MutableRefObject<StagedUpload[]>;
  clearUploadsRef: MutableRefObject<() => void>;
  prefillRef: MutableRefObject<((text: string, selectRange?: [number, number]) => void) | null>;
  onAddFocusChar: (name: string) => void;
  onRemoveFocusChar: (name: string) => void;
  onAddFocusLore: (lore: FocusLore) => void;
  onRemoveFocusLore: (lore: FocusLore) => void;
  onRemoveFocusBackup: (name: string) => void;
  onClearFocus: () => void;
  onOpenBackups: () => void;
  onPreviewImage: (preview: { src: string; title: string }) => void;
  onSendMessage: (text: string) => Promise<boolean>;
}) {
  const [inputText, setInputText] = useState("");
  const [composing, setComposing] = useState(false);
  const [uploads, setUploads] = useState<StagedUpload[]>([]);
  const [uploadError, setUploadError] = useState("");
  const [dragging, setDragging] = useState(false);
  const [mentionIndex, setMentionIndex] = useState(0);
  const [mentionDismissed, setMentionDismissed] = useState(false);
  const [cursorPos, setCursorPos] = useState(0);

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  uploadsRef.current = uploads;
  clearUploadsRef.current = () => {
    const current = uploadsRef.current;
    if (current.length) {
      current.forEach(item => URL.revokeObjectURL(item.previewUrl));
      setUploads([]);
    }
    setUploadError("");
  };
  prefillRef.current = (text: string, selectRange?: [number, number]) => {
    setInputText(text);
    setMentionDismissed(true);
    const endPos = selectRange ? selectRange[1] : text.length;
    setCursorPos(endPos);
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (!el) return;
      el.focus();
      if (selectRange) el.setSelectionRange(selectRange[0], selectRange[1]);
      else el.setSelectionRange(text.length, text.length);
    });
  };

  useEffect(() => () => {
    uploadsRef.current.forEach(item => URL.revokeObjectURL(item.previewUrl));
  }, [uploadsRef]);

  const activeMention = useMemo(() => {
    if (mentionDismissed || !inputText.includes("@")) return null;
    const before = inputText.slice(0, cursorPos);
    const match = before.match(/(?:^|\s)@([^\s@]*)$/);
    if (!match) return null;
    return { query: match[1].toLowerCase(), start: before.length - match[1].length - 1, end: cursorPos };
  }, [inputText, cursorPos, mentionDismissed]);

  const mentionCandidates: MentionCandidate[] = useMemo(() => {
    if (!activeMention) return [];
    const q = activeMention.query;
    const out: MentionCandidate[] = [];
    for (const ch of characterRows) {
      if (!q || ch.name.toLowerCase().includes(q)) {
        out.push({ kind: "character", key: `c:${ch.name}`, label: ch.name, sub: `캐릭터 · 프로필 ${ch.profilesCount}개`, name: ch.name });
      }
      if (out.length >= 8) break;
    }
    for (const l of allLoreEntries) {
      if (!q || l.title.toLowerCase().includes(q) || l.keys.some(k => k.toLowerCase().includes(q))) {
        out.push({ kind: "lore", key: `l:${l.key}`, label: l.title, sub: `로어북 · ${l.source}`, lore: { source: l.source, entry_id: l.entry_id, title: l.title } });
      }
      if (out.length >= 12) break;
    }
    return out;
  }, [activeMention, characterRows, allLoreEntries]);

  useEffect(() => { setMentionIndex(0); }, [activeMention?.query]);

  function applyMention(candidate: MentionCandidate) {
    if (!activeMention) return;
    const inserted = `@${candidate.label} `;
    const next = inputText.slice(0, activeMention.start) + inserted + inputText.slice(activeMention.end);
    setInputText(next);
    const nextPos = activeMention.start + inserted.length;
    setCursorPos(nextPos);
    setMentionDismissed(true);
    if (candidate.kind === "character") {
      onAddFocusChar(candidate.name);
    } else {
      onAddFocusLore(candidate.lore);
    }
    requestAnimationFrame(() => {
      textareaRef.current?.focus();
      textareaRef.current?.setSelectionRange(nextPos, nextPos);
    });
  }

  function addUploadFiles(files: File[]) {
    if (disabled || !files.length) return;
    if (files.some(f => !isSupportedImageFile(f))) { setUploadError("PNG, JPEG, WebP 이미지 파일을 선택하세요."); return; }
    if (files.some(f => !f.size)) { setUploadError("비어 있는 이미지 파일은 첨부할 수 없습니다."); return; }
    const existing = uploadsRef.current;
    if (existing.length + files.length > MAX_UPLOAD_IMAGES) { setUploadError(`이미지는 한 번에 최대 ${MAX_UPLOAD_IMAGES}장까지 첨부할 수 있습니다.`); return; }
    if (files.some(f => f.size > MAX_UPLOAD_IMAGE_BYTES)) { setUploadError("이미지 한 장은 12MB를 넘을 수 없습니다."); return; }
    const total = existing.reduce((sum, x) => sum + x.file.size, 0) + files.reduce((sum, f) => sum + f.size, 0);
    if (total > MAX_UPLOAD_TOTAL_BYTES) { setUploadError("첨부 이미지 전체 크기는 36MB를 넘을 수 없습니다."); return; }
    const added = files.map((file, idx) => ({
      id: crypto.randomUUID(),
      file,
      name: file.name.trim() || `clipboard-${existing.length + idx + 1}.png`,
      previewUrl: URL.createObjectURL(file),
    }));
    setUploads(cur => [...cur, ...added]);
    setUploadError("");
  }

  function removeUpload(id: string) {
    setUploads(cur => {
      const target = cur.find(item => item.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return cur.filter(item => item.id !== id);
    });
  }

  async function submitInput() {
    const trimmed = inputText.trim();
    if (!trimmed || disabled) return;
    setUploadError("");
    const sent = await onSendMessage(trimmed);
    if (sent) {
      setInputText("");
      setCursorPos(0);
      textareaRef.current?.focus();
    }
  }

  return (
    <form
      className={`illust-helper-composer${dragging ? " is-dragging" : ""}`}
      onSubmit={event => { event.preventDefault(); void submitInput(); }}
      onDragOver={event => {
        if (!Array.from(event.dataTransfer.types).includes("Files")) return;
        event.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={event => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
      }}
      onDrop={event => {
        if (!Array.from(event.dataTransfer.types).includes("Files")) return;
        event.preventDefault();
        setDragging(false);
        addUploadFiles(Array.from(event.dataTransfer.files || []));
      }}
    >
      {activeMention && mentionCandidates.length > 0 && (
        <div className="illust-helper-mention-popup" role="listbox" aria-label="캐릭터·로어북 멘션 추천">
          {mentionCandidates.map((item, idx) => (
            <button
              key={item.key}
              type="button"
              role="option"
              aria-selected={idx === mentionIndex}
              className={`illust-helper-mention-item${idx === mentionIndex ? " active" : ""}`}
              onMouseDown={event => { event.preventDefault(); applyMention(item); }}
            >
              <strong>@{item.label}</strong>
              <small>{item.sub}</small>
            </button>
          ))}
        </div>
      )}

      {(focusChars.length > 0 || focusLore.length > 0 || focusBackups.length > 0) && (
        <div className="illust-helper-focus-chips">
          {focusBackups.map(bk => {
            const label = bk.characters.length ? `${bk.characters[0]}${bk.characters.length > 1 ? ` +${bk.characters.length - 1}` : ""}` : bk.name;
            return (
              <span key={`fb:${bk.name}`} className="illust-helper-focus-chip backup">
                <button
                  type="button"
                  className="illust-helper-focus-chip-preview"
                  title={`삽화 백업 크게 보기: ${bk.name}${bk.characters.length ? ` (${bk.characters.join(", ")})` : ""}`}
                  onClick={() => onPreviewImage({ src: bk.imageUrl || bk.thumbnailUrl, title: `삽화 백업 · ${bk.name}` })}
                >
                  {bk.thumbnailUrl ? <img src={bk.thumbnailUrl} alt="" width={18} height={18} decoding="async" /> : <Images size={11} />}
                  <span>백업: {label}</span>
                </button>
                <button type="button" aria-label={`${bk.name} 백업 집중 해제`} onClick={() => onRemoveFocusBackup(bk.name)}><X size={11} /></button>
              </span>
            );
          })}
          {focusChars.map(name => (
            <span key={`fc:${name}`} className="illust-helper-focus-chip">
              <User size={11} />{name}
              <button type="button" aria-label={`${name} 집중 해제`} onClick={() => onRemoveFocusChar(name)}><X size={11} /></button>
            </span>
          ))}
          {focusLore.map(item => (
            <span key={`fl:${item.source}:${item.entry_id}`} className="illust-helper-focus-chip">
              <BookOpen size={11} />{item.title}
              <button type="button" aria-label={`${item.title} 집중 해제`} onClick={() => onRemoveFocusLore(item)}><X size={11} /></button>
            </span>
          ))}
          <button type="button" className="button small" onClick={onClearFocus}>모두 해제</button>
        </div>
      )}

      {uploads.length > 0 && (
        <div className="illust-helper-uploads">
          {uploads.map(item => (
            <div key={item.id} className="illust-helper-upload-thumb">
              <img src={item.previewUrl} alt={item.name} />
              <button type="button" className="illust-helper-upload-remove" aria-label={`${item.name} 첨부 제거`} onClick={() => removeUpload(item.id)}><X size={11} /></button>
            </div>
          ))}
        </div>
      )}
      {uploadError && <p className="field-error" style={{ margin: 0 }}>{uploadError}</p>}

      <div className="illust-helper-input-row">
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          multiple
          hidden
          onChange={event => {
            const files = Array.from(event.target.files || []);
            event.target.value = "";
            addUploadFiles(files);
          }}
        />
        <button
          type="button"
          className="button secondary"
          disabled={disabled}
          title="참고 이미지 첨부 (Ctrl+V 붙여넣기 및 드래그 가능)"
          aria-label="참고 이미지 첨부"
          onClick={() => fileInputRef.current?.click()}
        >
          <ImagePlus size={16} />
        </button>
        <button
          type="button"
          className={`button secondary${focusBackups.length ? " illust-helper-backup-trigger-active" : ""}`}
          disabled={disabled}
          title="최근 삽화 백업 불러오기"
          aria-label="최근 삽화 백업 불러오기"
          onClick={onOpenBackups}
        >
          <Images size={16} />
        </button>
        <textarea
          ref={textareaRef}
          rows={2}
          value={inputText}
          disabled={disabled}
          placeholder="@캐릭터 또는 @로어북으로 지목하거나 자유롭게 지시하세요. (Enter 전송 · Shift+Enter 줄바꿈 · 이미지 Ctrl+V 가능)"
          onCompositionStart={() => setComposing(true)}
          onCompositionEnd={() => setComposing(false)}
          onChange={event => {
            const nextVal = event.target.value;
            setInputText(nextVal);
            if (nextVal.includes("@")) {
              setCursorPos(event.target.selectionStart || 0);
              setMentionDismissed(false);
            }
          }}
          onClick={event => {
            if (inputText.includes("@")) setCursorPos((event.target as HTMLTextAreaElement).selectionStart || 0);
          }}
          onKeyUp={event => {
            if (inputText.includes("@")) setCursorPos((event.target as HTMLTextAreaElement).selectionStart || 0);
          }}
          onPaste={event => {
            const imageFiles = Array.from(event.clipboardData?.items || [])
              .filter(item => item.kind === "file" && item.type.startsWith("image/"))
              .map(item => item.getAsFile())
              .filter((f): f is File => Boolean(f));
            if (imageFiles.length) {
              event.preventDefault();
              addUploadFiles(imageFiles);
            }
          }}
          onKeyDown={event => {
            if (activeMention && mentionCandidates.length > 0) {
              if (event.key === "ArrowDown") {
                event.preventDefault();
                setMentionIndex(i => (i + 1) % mentionCandidates.length);
                return;
              }
              if (event.key === "ArrowUp") {
                event.preventDefault();
                setMentionIndex(i => (i - 1 + mentionCandidates.length) % mentionCandidates.length);
                return;
              }
              if (event.key === "Enter" || event.key === "Tab") {
                event.preventDefault();
                applyMention(mentionCandidates[mentionIndex] || mentionCandidates[0]);
                return;
              }
              if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                setMentionDismissed(true);
                return;
              }
            }
            if (event.key === "Enter" && !event.shiftKey && !composing && !event.nativeEvent.isComposing) {
              event.preventDefault();
              void submitInput();
            }
          }}
        />
        <button type="submit" className="button primary" disabled={disabled || !inputText.trim()}>
          <Send size={15} />보내기
        </button>
      </div>
      <div className="illust-helper-composer-hint">
        <span>헬퍼는 캐릭터 카드·태그·최근 추적 상태·로어북·매칭 기반 규칙만 조회/수정하며 소스 코드는 건드리지 않습니다.</span>
        <span>필요 시 MOSS 자연어 태그 가이드와 테스트 생성 검증을 자동으로 활용합니다.</span>
      </div>
    </form>
  );
});

export function IllustBotHelper({
  botName,
  characters,
  readOnly,
  onClose,
  onChanged,
  onOpenTagEditor,
}: {
  botName: string;
  characters: IllustrationData[];
  readOnly: boolean;
  onClose: () => void;
  onChanged: () => void;
  onOpenTagEditor?: (characterName: string, cardId?: string) => void;
}) {
  const api = useBotApi();
  const title = botHelperTitle(botName);
  const mobileTabsId = useId();

  // Resources
  const [session, setSession] = useState<IllustrationData | null>(null);
  const [sessionError, setSessionError] = useState("");
  const [notice, setNotice] = useState("");
  const [actionError, setActionError] = useState("");
  const [busy, setBusy] = useState(false);

  const connections = useIllustrationResource("illustration/thinking-connections", true);
  const loreRes = useBotResource(`bot_mode/lore?${query({ bot_name: botName, summary: "1" })}`, true);
  const wordRulesRes = useBotResource(`bot_mode/word_replacements?${query({ bot: botName })}`, true);
  const positiveRulesRes = useBotResource("bot_mode/positive_rules", true);
  const flowHistory = useOptionalIllustrationFlowHistory();

  // Layout & shared focus state
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>("characters");
  const [mobilePane, setMobilePane] = useState<"chat" | "context">("chat");
  const [focusChars, setFocusChars] = useState<string[]>([]);
  const [focusLore, setFocusLore] = useState<FocusLore[]>([]);
  const [focusBackups, setFocusBackups] = useState<FocusBackup[]>([]);

  // Proposal review selection & inline tag/metadata exclusions
  const [selectedOps, setSelectedOps] = useState<Record<string, string[]>>({});
  const [tagOverrides, setTagOverrides] = useState<TagOverrideMap>({});
  const [metaOverrides, setMetaOverrides] = useState<MetaOverrideMap>({});
  const [snapshotsOpen, setSnapshotsOpen] = useState(false);
  const [resetConfirmOpen, setResetConfirmOpen] = useState(false);
  const [modeConfirmed, setModeConfirmed] = useState(false);
  const [tagModePromptOpen, setTagModePromptOpen] = useState(false);
  const [draftTagMode, setDraftTagMode] = useState<"auto" | "anima" | "moss" | null>(null);
  const [imagePreview, setImagePreview] = useState<{ src: string; title: string } | null>(null);

  useEffect(() => {
    setModeConfirmed(false);
    setTagModePromptOpen(false);
    setDraftTagMode(null);
  }, [botName]);

  const feedRef = useRef<HTMLDivElement>(null);
  const followBottom = useRef(true);
  const uploadsRef = useRef<StagedUpload[]>([]);
  const clearUploadsRef = useRef<() => void>(() => {});
  const prefillComposerRef = useRef<((text: string, selectRange?: [number, number]) => void) | null>(null);
  const previousPendingId = useRef("");
  const lastSessionSignature = useRef("");
  const sessionRef = useRef<IllustrationData | null>(null);
  sessionRef.current = session;
  const focusCharsRef = useRef(focusChars);
  focusCharsRef.current = focusChars;
  const focusLoreRef = useRef(focusLore);
  focusLoreRef.current = focusLore;
  const focusBackupsRef = useRef(focusBackups);
  focusBackupsRef.current = focusBackups;
  const busyRef = useRef(busy);
  busyRef.current = busy;
  const readOnlyRef = useRef(readOnly);
  readOnlyRef.current = readOnly;
  const selectedOpsRef = useRef(selectedOps);
  selectedOpsRef.current = selectedOps;
  const tagOverridesRef = useRef(tagOverrides);
  tagOverridesRef.current = tagOverrides;
  const metaOverridesRef = useRef(metaOverrides);
  metaOverridesRef.current = metaOverrides;
  const onOpenTagEditorRef = useRef(onOpenTagEditor);
  onOpenTagEditorRef.current = onOpenTagEditor;
  const hasOpenTagEditor = Boolean(onOpenTagEditor);

  const stableOpenTagEditor = useMemo(
    () => (hasOpenTagEditor ? (characterName: string, cardId?: string) => onOpenTagEditorRef.current?.(characterName, cardId) : undefined),
    [hasOpenTagEditor],
  );

  const applySessionState = useCallback((data: IllustrationData) => {
    const signature = JSON.stringify(data);
    if (signature === lastSessionSignature.current) return;
    lastSessionSignature.current = signature;
    setSession(data);
  }, []);

  const loadSession = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.request(`bot_mode/helper/session?${query({ bot_name: botName })}`, undefined, signal);
      if (signal?.aborted) return;
      const prevPending = previousPendingId.current;
      const nextPending = data.pending?.id || "";
      previousPendingId.current = nextPending;
      applySessionState(data);
      setSessionError("");
      // If a pending run just completed (and may have auto-applied), refresh bot data & sidebars
      if (prevPending && !nextPending) {
        onChanged();
        loreRes.reload();
        wordRulesRes.reload();
        positiveRulesRes.reload();
      }
    } catch (err) {
      if (!signal?.aborted) setSessionError(err instanceof Error ? err.message : String(err));
    }
  }, [api, botName, onChanged, loreRes.reload, wordRulesRes.reload, positiveRulesRes.reload, applySessionState]);

  useEffect(() => {
    const controller = new AbortController();
    previousPendingId.current = "";
    lastSessionSignature.current = "";
    void loadSession(controller.signal);
    return () => controller.abort();
  }, [botName, loadSession]);

  const running = Boolean(session?.pending);

  // Poll live agent steps sequentially while running, pausing in hidden tabs
  useEffect(() => {
    if (!running) return;
    const controller = new AbortController();
    let timer: number | undefined;
    let active = true;
    const schedule = (delay = 700) => {
      window.clearTimeout(timer);
      if (!active || controller.signal.aborted || document.hidden) return;
      timer = window.setTimeout(() => { void tick(); }, delay);
    };
    const tick = async () => {
      if (!active || controller.signal.aborted || document.hidden) return;
      await loadSession(controller.signal);
      schedule(700);
    };
    const onVisibility = () => {
      if (document.hidden) window.clearTimeout(timer);
      else void tick();
    };
    document.addEventListener("visibilitychange", onVisibility);
    schedule(700);
    return () => {
      active = false;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
      controller.abort();
    };
  }, [running, loadSession]);

  // Initialize default checked operations whenever new proposals arrive
  useEffect(() => {
    const messages: IllustrationData[] = session?.messages || EMPTY_LIST;
    setSelectedOps(current => {
      let changed = false;
      const next = { ...current };
      for (const msg of messages) {
        const prop = msg.proposal;
        if (!prop?.id || next[prop.id]) continue;
        next[prop.id] = (prop.operations || []).filter((op: IllustrationData) => isOpApplicable(op, readOnly)).map((op: IllustrationData) => op.id);
        changed = true;
      }
      return changed ? next : current;
    });
  }, [session?.messages, readOnly]);

  // Auto-scroll conversation log when following bottom
  useEffect(() => {
    const el = feedRef.current;
    if (el && followBottom.current) el.scrollTop = el.scrollHeight;
  }, [session?.messages?.length, session?.pending?.id, session?.pending?.stage_label, session?.pending?.steps?.length]);

  // Derived sidebar data
  const loreCountByChar = useMemo(() => {
    const map = new Map<string, number>();
    for (const item of (loreRes.data?.characters || EMPTY_LIST) as IllustrationData[]) {
      map.set(String(item.name || ""), Array.isArray(item.entries) ? item.entries.length : 0);
    }
    return map;
  }, [loreRes.data]);

  const characterRows: CharacterRow[] = useMemo(() => {
    return (characters || EMPTY_LIST).map(ch => {
      const card = ch.card_data?.character;
      const profiles: IllustrationData[] = card?.profiles || EMPTY_LIST;
      const first = profiles[0] || {};
      const ro = first.render_overrides || {};
      const repFile = (ro.rep_images || [])[0] || "";
      const thumbUrl = repFile
        ? api.media(withThumbnailParam(`/api/bot_mode/image/${enc(botName)}/${enc(ch.name)}/${enc(repFile)}`))
        : "";
      const hasAppearance = profiles.some(p => (p.appearance || []).some((t: IllustrationData) => String(t.tag || "").trim()));
      const hasOutfit = profiles.some(p => (p.default_outfit || []).some((t: IllustrationData) => String(t.tag || "").trim()));
      const hasFace = profiles.some(p => String(p.render_overrides?.face_tags || "").trim());
      const hasGuide = profiles.some(p => String(p.selection_guide || "").trim());
      const loreCount = loreCountByChar.has(ch.name) ? loreCountByChar.get(ch.name)! : Number(card?.imported_lore_count || 0);
      return {
        name: String(ch.name || ""),
        profilesCount: profiles.length,
        firstCardId: first.id || "",
        thumbUrl,
        hasAppearance,
        hasOutfit,
        hasFace,
        hasGuide,
        loreCount,
      };
    });
  }, [characters, botName, api, loreCountByChar]);

  const allLoreEntries: LoreEntryRow[] = useMemo(() => {
    const linkedById = new Map<string, string[]>();
    const map = new Map<string, IllustrationData>();
    for (const arc of (loreRes.data?.archives || EMPTY_LIST) as IllustrationData[]) {
      for (const e of (arc.lore_entries || EMPTY_LIST) as IllustrationData[]) {
        const key = `${e.source}:${e.entry_id}`;
        if (!map.has(key)) map.set(key, e);
      }
    }
    for (const ch of (loreRes.data?.characters || EMPTY_LIST) as IllustrationData[]) {
      for (const e of (ch.entries || EMPTY_LIST) as IllustrationData[]) {
        const key = `${e.source}:${e.entry_id}`;
        if (!map.has(key)) map.set(key, e);
        const list = linkedById.get(key) || [];
        if (!list.includes(ch.name)) list.push(ch.name);
        linkedById.set(key, list);
      }
    }
    return [...map.entries()].map(([key, entry]) => ({
      key,
      source: String(entry.source || ""),
      entry_id: String(entry.entry_id || ""),
      title: String(entry.title || "(제목 없음)"),
      keys: (entry.keys || []) as string[],
      linked: linkedById.get(key) || [],
    }));
  }, [loreRes.data]);

  // Available LLM slots
  const slotOptions = useMemo(() => {
    const slots = (connections.data?.slots || {}) as Record<string, { model?: string; alias?: string; service?: string }>;
    return Object.entries(slots)
      .filter(([id, info]) => !isDecisionSlot(id) && !isDecisionService(info?.service) && Boolean(String(info?.model || "").trim()))
      .sort(([a], [b]) => a.localeCompare(b, "en", { numeric: true }))
      .map(([id, info]) => ({
        id,
        label: `${id.toUpperCase()} · ${info.alias && info.alias !== info.model ? `${info.alias} (${info.model})` : info.model}`,
      }));
  }, [connections.data]);

  const routedDefaultLabel = useMemo(() => {
    const routed = session?.routed_primary || connections.data?.routes?.bot_helper?.primary || "";
    const found = slotOptions.find(opt => opt.id === routed);
    return found ? `LLM 라우팅 기본값 (${found.label})` : "LLM 라우팅 기본값";
  }, [session?.routed_primary, connections.data, slotOptions]);

  // Stable focus callbacks
  const handleToggleFocusChar = useCallback((name: string) => {
    setFocusChars(cur => cur.includes(name) ? cur.filter(n => n !== name) : [...cur, name]);
  }, []);
  const handleAddFocusChar = useCallback((name: string) => {
    setFocusChars(cur => cur.includes(name) ? cur : [...cur, name]);
  }, []);
  const handleRemoveFocusChar = useCallback((name: string) => {
    setFocusChars(cur => cur.filter(n => n !== name));
  }, []);
  const handleAddFocusChars = useCallback((names: string[]) => {
    setFocusChars(cur => [...new Set([...cur, ...names])]);
  }, []);
  const handleClearFocusChars = useCallback(() => setFocusChars([]), []);
  const handleToggleFocusLore = useCallback((lore: FocusLore) => {
    setFocusLore(cur => cur.some(x => x.source === lore.source && x.entry_id === lore.entry_id)
      ? cur.filter(x => !(x.source === lore.source && x.entry_id === lore.entry_id))
      : [...cur, lore]);
  }, []);
  const handleAddFocusLore = useCallback((lore: FocusLore) => {
    setFocusLore(cur => cur.some(x => x.source === lore.source && x.entry_id === lore.entry_id) ? cur : [...cur, lore]);
  }, []);
  const handleRemoveFocusLore = useCallback((lore: FocusLore) => {
    setFocusLore(cur => cur.filter(x => !(x.source === lore.source && x.entry_id === lore.entry_id)));
  }, []);
  const handleToggleFocusBackup = useCallback((backup: FocusBackup) => {
    setFocusBackups(cur => {
      if (cur.some(item => item.name === backup.name)) {
        return cur.filter(item => item.name !== backup.name);
      }
      if (cur.length >= MAX_FOCUS_BACKUPS) return cur;
      return [...cur, backup];
    });
  }, []);
  const handleAddFocusBackups = useCallback((backups: FocusBackup[]) => {
    setFocusBackups(cur => {
      const next = [...cur];
      const existing = new Set(cur.map(item => item.name));
      for (const item of backups) {
        if (next.length >= MAX_FOCUS_BACKUPS) break;
        if (!item.name || existing.has(item.name)) continue;
        existing.add(item.name);
        next.push(item);
      }
      return next;
    });
  }, []);
  const handleRemoveFocusBackup = useCallback((name: string) => {
    setFocusBackups(cur => cur.filter(item => item.name !== name));
  }, []);
  const handleClearFocusBackups = useCallback(() => setFocusBackups([]), []);
  const handleClearFocus = useCallback(() => {
    setFocusChars([]);
    setFocusLore([]);
    setFocusBackups([]);
  }, []);
  const handleOpenBackups = useCallback(() => {
    setSidebarOpen(true);
    setSidebarTab("backups");
    setMobilePane("context");
  }, []);
  const handlePrefillPrompt = useCallback((text: string, selectRange?: [number, number]) => {
    setMobilePane("chat");
    prefillComposerRef.current?.(text, selectRange);
  }, []);
  const handleStartCardSearchPrompt = useCallback(() => {
    const placeholder = "찾을 태그";
    const template = `전체 캐릭터 카드에서 '${placeholder}' 태그를 일괄 탐색해서 제거해줘.`;
    const start = template.indexOf(placeholder);
    handlePrefillPrompt(template, [start, start + placeholder.length]);
  }, [handlePrefillPrompt]);

  async function updateHelperSettings(changes: { slot?: string; auto_apply?: boolean; tag_mode?: "auto" | "anima" | "moss" }): Promise<boolean> {
    setActionError("");
    try {
      const data = await api.request("bot_mode/helper/settings", { bot_name: botName, ...changes });
      applySessionState(data);
      return true;
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
      return false;
    }
  }

  async function confirmTagMode(mode: "auto" | "anima" | "moss") {
    setBusy(true);
    try {
      const ok = await updateHelperSettings({ tag_mode: mode });
      if (ok) {
        setModeConfirmed(true);
        setTagModePromptOpen(false);
        setDraftTagMode(null);
      }
    } finally {
      setBusy(false);
    }
  }

  const sendMessage = useCallback(async (rawText: string): Promise<boolean> => {
    const text = rawText.trim();
    if (!text || Boolean(sessionRef.current?.pending) || busyRef.current) return false;
    setBusy(true); setActionError(""); setNotice("");
    followBottom.current = true;
    const staged = uploadsRef.current;
    try {
      const payload = {
        bot_name: botName,
        message: text,
        slot: sessionRef.current?.slot || "",
        auto_apply: !readOnlyRef.current && Boolean(sessionRef.current?.auto_apply),
        tag_mode: sessionRef.current?.tag_mode || "auto",
        focus: {
          characters: focusCharsRef.current,
          lore: focusLoreRef.current,
          backups: focusBackupsRef.current.map(item => ({
            name: item.name,
            characters: item.characters,
          })),
        },
      };
      let result: IllustrationData;
      if (staged.length) {
        const form = new FormData();
        form.set("payload", JSON.stringify(payload));
        for (const item of staged) form.append("files", item.file, item.name);
        result = await api.request("bot_mode/helper/chat", form);
      } else {
        result = await api.request("bot_mode/helper/chat", payload);
      }
      previousPendingId.current = result.pending?.id || "";
      applySessionState(result);
      if (staged.length) clearUploadsRef.current();
      if (focusBackupsRef.current.length) setFocusBackups([]);
      setMobilePane("chat");
      return true;
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
      return false;
    } finally {
      setBusy(false);
    }
  }, [api, botName, applySessionState]);

  const handleRequestRulesCheck = useCallback(() => {
    void sendMessage(RULES_CHECK_PROMPT);
  }, [sendMessage]);

  const cancelRun = useCallback(async () => {
    setBusy(true); setActionError("");
    try {
      const data = await api.request("bot_mode/helper/cancel", { bot_name: botName });
      previousPendingId.current = "";
      applySessionState(data);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }, [api, botName, applySessionState]);

  const applyProposal = useCallback(async (proposalId: string) => {
    if (Boolean(sessionRef.current?.pending) || busyRef.current) return;
    const rawIds = selectedOpsRef.current[proposalId] || [];
    const targetMsg = ((sessionRef.current?.messages || EMPTY_LIST) as IllustrationData[]).find(
      msg => msg?.proposal?.id === proposalId,
    );
    const propOps: IllustrationData[] = targetMsg?.proposal?.operations || EMPTY_LIST;
    const appliedSet = new Set<string>(targetMsg?.proposal?.applied_ids || []);
    const applicableSet = new Set(
      propOps
        .filter(op => isOpApplicable(op, readOnlyRef.current) && !appliedSet.has(String(op.id || "")))
        .map(op => String(op.id || "")),
    );
    const ids = rawIds.filter(id => applicableSet.has(id));
    if (!ids.length) return;
    setBusy(true); setActionError(""); setNotice("");
    try {
      const overridesForProposal: Record<string, Record<string, { exclude_add: string[]; exclude_remove: string[] }>> = {};
      const metaOverridesForProposal: Record<string, string[]> = {};
      for (const opId of ids) {
        const key = `${proposalId}:${opId}`;
        if (tagOverridesRef.current[key]) overridesForProposal[opId] = tagOverridesRef.current[key];
        if (metaOverridesRef.current[key]?.length) metaOverridesForProposal[opId] = metaOverridesRef.current[key];
      }
      const result = await api.request("bot_mode/helper/apply", {
        bot_name: botName,
        proposal_id: proposalId,
        operation_ids: ids,
        tag_overrides: overridesForProposal,
        meta_overrides: metaOverridesForProposal,
      });
      applySessionState(result);
      setNotice(`변경안 ${result.applied_count || 0}건을 적용했습니다.${result.errors?.length ? ` (${result.errors.length}건 실패)` : ""}`);
      onChanged();
      loreRes.reload();
      wordRulesRes.reload();
      positiveRulesRes.reload();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }, [api, botName, onChanged, loreRes.reload, wordRulesRes.reload, positiveRulesRes.reload, applySessionState]);

  const rollbackSnapshot = useCallback(async (snapshotId: string) => {
    if (Boolean(sessionRef.current?.pending) || busyRef.current) return;
    const targetSnap = ((sessionRef.current?.snapshots || EMPTY_LIST) as HelperSnapshotMeta[]).find(
      item => item.id === snapshotId,
    );
    if (!canRollbackSnapshot(targetSnap, readOnlyRef.current)) return;
    setBusy(true); setActionError(""); setNotice("");
    try {
      const result = await api.request("bot_mode/helper/rollback", { bot_name: botName, snapshot_id: snapshotId });
      applySessionState(result);
      setSnapshotsOpen(false);
      setNotice(`스냅샷으로 되돌렸습니다 (${(result.restored || []).join(", ") || "완료"}).`);
      onChanged();
      loreRes.reload();
      wordRulesRes.reload();
      positiveRulesRes.reload();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }, [api, botName, onChanged, loreRes.reload, wordRulesRes.reload, positiveRulesRes.reload, applySessionState]);

  async function resetSession() {
    if (running || busy) return;
    setBusy(true); setActionError(""); setNotice("");
    try {
      const result = await api.request("bot_mode/helper/reset", { bot_name: botName });
      applySessionState(result);
      setSelectedOps({});
      setTagOverrides({});
      setMetaOverrides({});
      setResetConfirmOpen(false);
      setNotice("대화 이력을 초기화했습니다.");
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const handleSelectProposalOps = useCallback((proposalId: string, opIds: string[]) => {
    setSelectedOps(cur => ({ ...cur, [proposalId]: opIds }));
  }, []);

  const handleToggleProposalOp = useCallback((proposalId: string, opId: string, on: boolean) => {
    setSelectedOps(cur => {
      const prev = cur[proposalId] || [];
      return { ...cur, [proposalId]: on ? [...new Set([...prev, opId])] : prev.filter(id => id !== opId) };
    });
  }, []);

  const toggleTagOverride = useCallback((proposalId: string, opId: string, field: string, mode: "add" | "remove", tag: string) => {
    const composite = `${proposalId}:${opId}`;
    const listKey = mode === "add" ? "exclude_add" : "exclude_remove";
    setTagOverrides(current => {
      const opEntry = current[composite] || {};
      const fieldEntry = opEntry[field] || { exclude_add: [], exclude_remove: [] };
      const existing = fieldEntry[listKey];
      const nextList = existing.includes(tag) ? existing.filter(t => t !== tag) : [...existing, tag];
      return {
        ...current,
        [composite]: {
          ...opEntry,
          [field]: { ...fieldEntry, [listKey]: nextList },
        },
      };
    });
  }, []);

  const toggleMetaOverride = useCallback((proposalId: string, opId: string, field: string) => {
    const composite = `${proposalId}:${opId}`;
    setMetaOverrides(current => {
      const prev = current[composite] || [];
      const next = prev.includes(field) ? prev.filter(item => item !== field) : [...prev, field];
      return { ...current, [composite]: next };
    });
  }, []);

  const handleFeedScroll = useCallback((event: UIEvent<HTMLDivElement>) => {
    const el = event.currentTarget;
    followBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 90;
  }, []);

  const handleCancelRun = useCallback(() => { void cancelRun(); }, [cancelRun]);
  const handleApplyProposal = useCallback((proposalId: string) => { void applyProposal(proposalId); }, [applyProposal]);
  const handleRollbackSnapshot = useCallback((snapshotId: string) => { void rollbackSnapshot(snapshotId); }, [rollbackSnapshot]);

  const messages: IllustrationData[] = session?.messages || EMPTY_LIST;
  const snapshots: HelperSnapshotMeta[] = session?.snapshots || EMPTY_LIST;
  const activeSnapshots = useMemo(() => snapshots.filter(s => !s.rolled_back), [snapshots]);
  const wordRules: IllustrationData[] = wordRulesRes.data?.rules || EMPTY_LIST;
  const positiveWhitelistCount = (positiveRulesRes.data?.positive_whitelist || EMPTY_LIST).length;
  const positiveBlacklistCount = (positiveRulesRes.data?.positive_blacklist || EMPTY_LIST).length;
  const activeFamily =
    session?.active_model_family === "moss"
      ? "moss"
      : session?.active_model_family === "anima"
        ? "anima"
        : "";
  const savedTagMode: "auto" | "anima" | "moss" =
    session?.tag_mode === "anima"
      ? "anima"
      : session?.tag_mode === "moss"
        ? "moss"
        : "auto";
  const selectedDraftMode: "auto" | "anima" | "moss" = draftTagMode ?? savedTagMode;
  const highlightedCard =
    selectedDraftMode === "auto" ? activeFamily || "anima" : selectedDraftMode;
  const tagModeButtonLabel =
    savedTagMode === "anima"
      ? "ANIMA · 단부루"
      : savedTagMode === "moss"
        ? "MOSS · 자연어"
        : activeFamily === "moss"
          ? "MOSS · 자동"
          : activeFamily === "anima"
            ? "ANIMA · 자동"
            : "태그 모드";
  const activeModelSummary =
    activeFamily === "moss"
      ? session?.active_moss_detail_mode === "natural"
        ? "MOSS (자연어)"
        : "MOSS (태그)"
      : activeFamily === "anima"
        ? "ANIMA (단부루)"
        : "확인 중";

  const renderTagModeModal = (isGate: boolean) => {
    const closePicker = isGate
      ? onClose
      : () => {
          setDraftTagMode(null);
          setTagModePromptOpen(false);
        };
    return (
      <Modal
        key={isGate ? "helper-mode-gate" : "helper-mode-switch"}
        title={`${botName} · 태그 모드 선택`}
        onClose={closePicker}
        backgroundable={false}
        className="illust-helper-mode-modal"
      >
        <div className="illust-form">
          <p className="field-help" style={{ margin: 0 }}>
            {isGate
              ? "이번 작업에서 사용할 캐릭터 태그 작성 기준을 선택한 뒤 시작하세요."
              : "이번 헬퍼 작업에서 사용할 캐릭터 태그 작성 기준을 선택하세요."}
            {" "}(현재 그림 모델 설정: <strong>{activeModelSummary}</strong>)
          </p>
          {(sessionError || actionError) && (
            <IllustrationFeedback error={sessionError || actionError} />
          )}
          <div className="illust-helper-mode-grid">
            <button
              type="button"
              aria-pressed={selectedDraftMode === "anima"}
              className={`illust-helper-mode-card${highlightedCard === "anima" ? " selected" : ""}`}
              disabled={running || busy}
              onClick={() => setDraftTagMode("anima")}
            >
              <div className="illust-helper-mode-card-head">
                <strong>ANIMA (단부루 태그)</strong>
                {activeFamily === "anima" && <Badge tone="lavender">현재 모델</Badge>}
                {selectedDraftMode === "anima" && <Badge tone="rose">선택됨</Badge>}
                {selectedDraftMode === "auto" && activeFamily === "anima" && <Badge tone="rose">자동 적용</Badge>}
              </div>
              <p>짧은 영문 Danbooru 태그 기준으로 캐릭터 태그를 작성·수정합니다.</p>
            </button>
            <button
              type="button"
              aria-pressed={selectedDraftMode === "moss"}
              className={`illust-helper-mode-card${highlightedCard === "moss" ? " selected" : ""}`}
              disabled={running || busy}
              onClick={() => setDraftTagMode("moss")}
            >
              <div className="illust-helper-mode-card-head">
                <strong>MOSS (자연어 태그)</strong>
                {activeFamily === "moss" && <Badge tone="lavender">현재 모델</Badge>}
                {selectedDraftMode === "moss" && <Badge tone="rose">선택됨</Badge>}
                {selectedDraftMode === "auto" && activeFamily === "moss" && <Badge tone="rose">자동 적용</Badge>}
              </div>
              <p>MOSS 자연어 태그 스킬 기준으로 쉼표 없는 영문 자연어 구문을 작성·수정합니다.</p>
            </button>
          </div>
          <div className="modal-actions illust-helper-mode-actions">
            <button
              type="button"
              aria-pressed={selectedDraftMode === "auto"}
              className={`button secondary illust-helper-mode-auto-btn${selectedDraftMode === "auto" ? " selected" : ""}`}
              disabled={running || busy}
              onClick={() => setDraftTagMode("auto")}
            >
              자동 (그림 모델 설정 따름)
            </button>
            <div className="illust-helper-mode-actions-right">
              <button
                type="button"
                className="button"
                disabled={busy}
                onClick={closePicker}
              >
                취소
              </button>
              <button
                type="button"
                className="button primary"
                disabled={running || busy}
                onClick={() => void confirmTagMode(selectedDraftMode)}
              >
                {isGate ? "헬퍼 시작하기" : "적용"}
              </button>
            </div>
          </div>
        </div>
      </Modal>
    );
  };

  if (!modeConfirmed) {
    return renderTagModeModal(true);
  }

  return <>
    <Modal key="helper-main" title={title} onClose={onClose} closeDisabled={false} working={running} className="illust-helper-modal">
      <div className="illust-helper-toolbar">
        <div className="illust-helper-toolbar-group">
          <button type="button" className="button secondary small illust-helper-sidebar-toggle" onClick={() => setSidebarOpen(v => !v)} title={sidebarOpen ? "컨텍스트 패널 접기" : "컨텍스트 패널 펼치기"}>
            {sidebarOpen ? <PanelLeftClose size={14} /> : <PanelLeftOpen size={14} />}
            컨텍스트
          </button>
          <label className="illust-helper-slot-field">
            <span>LLM</span>
            <select
              aria-label="헬퍼 LLM 슬롯"
              value={session?.slot || ""}
              disabled={running || busy || !session}
              onChange={event => void updateHelperSettings({ slot: event.target.value })}
            >
              <option value="">{routedDefaultLabel}</option>
              {slotOptions.map(opt => <option key={opt.id} value={opt.id}>{opt.label}</option>)}
            </select>
          </label>
          <button
            type="button"
            className="button secondary small illust-helper-mode-btn"
            disabled={running || busy || !session}
            title="캐릭터 태그 작성 모드(ANIMA 단부루 / MOSS 자연어)를 선택합니다."
            onClick={() => {
              setDraftTagMode(null);
              setTagModePromptOpen(true);
            }}
          >
            <SlidersHorizontal size={13} />
            {tagModeButtonLabel}
          </button>
          <div className={`illust-helper-auto-toggle${!readOnly && session?.auto_apply ? " active" : ""}`} title="켜면 헬퍼가 제안한 변경안을 자동 백업 후 바로 적용합니다.">
            <span>자동 적용</span>
            <Toggle
              checked={!readOnly && Boolean(session?.auto_apply)}
              disabled={readOnly || running || busy || !session}
              label="변경안 자동 적용"
              onChange={value => void updateHelperSettings({ auto_apply: value })}
            />
          </div>
          {readOnly && <Badge tone="lavender">배포 봇 · 읽기 전용 (최근 추적 상태만 적용 가능)</Badge>}
        </div>
        <div className="illust-helper-toolbar-group">
          <button type="button" className="button secondary small" disabled={busy || running || !snapshots.length} onClick={() => setSnapshotsOpen(true)}>
            <History size={14} />되돌리기 이력{activeSnapshots.length > 0 && ` · ${activeSnapshots.length}`}
          </button>
          <button type="button" className="button secondary small" disabled={busy} onClick={() => { void loadSession(); loreRes.reload(); wordRulesRes.reload(); positiveRulesRes.reload(); onChanged(); }}>
            <RefreshCw size={14} />새로고침
          </button>
          <button type="button" className="button danger small" disabled={busy || running || !messages.length} onClick={() => setResetConfirmOpen(true)}>
            <Trash2 size={14} />대화 초기화
          </button>
        </div>
      </div>

      {(sessionError || actionError || session?.error || notice) && (
        <div style={{ marginTop: 8, flexShrink: 0 }}>
          <IllustrationFeedback error={sessionError || actionError || session?.error || ""} message={notice} />
        </div>
      )}

      <div className="illust-helper-mobile-tabs">
        <SettingsTabs
          id={mobileTabsId}
          label="헬퍼 보기 전환"
          values={{ chat: "대화 · 변경안", context: `컨텍스트 (${focusChars.length + focusLore.length + focusBackups.length})` }}
          value={mobilePane}
          onChange={v => setMobilePane(v as "chat" | "context")}
        />
      </div>

      {!session && !sessionError ? (
        <div style={{ padding: 24 }}><IllustrationLoading error={sessionError} retry={() => void loadSession()} /></div>
      ) : (
        <div className={`illust-helper-body${sidebarOpen ? "" : " sidebar-collapsed"}`} data-mobile-pane={mobilePane}>
          {/* Left Context Sidebar */}
          <HelperSidebar
            botName={botName}
            api={api}
            readOnly={readOnly}
            dataRevision={characters}
            sidebarTab={sidebarTab}
            onChangeSidebarTab={setSidebarTab}
            characterRows={characterRows}
            allLoreEntries={allLoreEntries}
            wordRules={wordRules}
            positiveWhitelistCount={positiveWhitelistCount}
            positiveBlacklistCount={positiveBlacklistCount}
            focusChars={focusChars}
            focusLore={focusLore}
            focusBackups={focusBackups}
            flowRuns={flowHistory.history}
            onReloadFlowHistory={flowHistory.reload}
            disabled={running || busy}
            onToggleFocusChar={handleToggleFocusChar}
            onAddFocusChars={handleAddFocusChars}
            onClearFocusChars={handleClearFocusChars}
            onToggleFocusLore={handleToggleFocusLore}
            onToggleFocusBackup={handleToggleFocusBackup}
            onAddFocusBackups={handleAddFocusBackups}
            onClearFocusBackups={handleClearFocusBackups}
            onPreviewImage={setImagePreview}
            onOpenTagEditor={stableOpenTagEditor}
            onRequestRulesCheck={handleRequestRulesCheck}
            onPrefillPrompt={handlePrefillPrompt}
          />

          {/* Right Main Chat & Visual Diff Workspace */}
          <section className="illust-helper-main" aria-label="헬퍼 대화 및 변경안">
            <div className="illust-helper-quickbar">
              <span className="illust-helper-quickbar-label">빠른 작업</span>
              <button
                type="button"
                className="illust-helper-quickchip illust-helper-quickchip-search"
                disabled={running || busy}
                title="입력창에 전체 카드 일괄 탐색 지시문을 채웁니다."
                onClick={handleStartCardSearchPrompt}
              >
                <Search size={11} />카드 일괄 탐색
              </button>
              {QUICK_PROMPTS.map(item => (
                <button
                  key={item.label}
                  type="button"
                  className="illust-helper-quickchip"
                  disabled={running || busy}
                  onClick={() => void sendMessage(item.prompt)}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <HelperFeed
              feedRef={feedRef}
              onScroll={handleFeedScroll}
              messages={messages}
              pending={session?.pending}
              snapshots={snapshots}
              selectedOps={selectedOps}
              tagOverrides={tagOverrides}
              metaOverrides={metaOverrides}
              readOnly={readOnly}
              busy={busy}
              running={running}
              api={api}
              onRollbackSnapshot={handleRollbackSnapshot}
              onApplyProposal={handleApplyProposal}
              onCancelRun={handleCancelRun}
              onSelectProposalOps={handleSelectProposalOps}
              onToggleProposalOp={handleToggleProposalOp}
              onToggleTagOverride={toggleTagOverride}
              onToggleMetaOverride={toggleMetaOverride}
              onPreviewImage={setImagePreview}
              onPrefillPrompt={handlePrefillPrompt}
              onOpenTagEditor={stableOpenTagEditor}
            />

            {/* Smart Composer with @mentions & Image Paste/Drop */}
            <HelperComposer
              characterRows={characterRows}
              allLoreEntries={allLoreEntries}
              focusChars={focusChars}
              focusLore={focusLore}
              focusBackups={focusBackups}
              disabled={running || busy}
              uploadsRef={uploadsRef}
              clearUploadsRef={clearUploadsRef}
              prefillRef={prefillComposerRef}
              onAddFocusChar={handleAddFocusChar}
              onRemoveFocusChar={handleRemoveFocusChar}
              onAddFocusLore={handleAddFocusLore}
              onRemoveFocusLore={handleRemoveFocusLore}
              onRemoveFocusBackup={handleRemoveFocusBackup}
              onClearFocus={handleClearFocus}
              onOpenBackups={handleOpenBackups}
              onPreviewImage={setImagePreview}
              onSendMessage={sendMessage}
            />
          </section>
        </div>
      )}
    </Modal>

    {/* Tag Mode Switch Modal (re-opened from toolbar button) */}
    {tagModePromptOpen && renderTagModeModal(false)}

    {/* Rollback History Modal */}
    {snapshotsOpen && (
      <Modal title={`${botName} · 되돌리기 이력`} onClose={() => setSnapshotsOpen(false)} backgroundable={false}>
        <div className="illust-form">
          <p className="field-help">헬퍼가 변경을 적용할 때마다 이전 상태가 자동 보관됩니다. 원하는 시점으로 되돌릴 수 있습니다.</p>
          {!snapshots.length ? (
            <Empty title="보관된 스냅샷이 없습니다">변경안을 적용하면 여기에 되돌리기 이력이 쌓입니다.</Empty>
          ) : (
            <div className="illust-helper-snapshot-list">
              {[...snapshots].reverse().map(snap => (
                <div key={snap.id} className="illust-helper-snapshot-item">
                  <div>
                    <strong>{snap.summary || "적용 스냅샷"}</strong> {snap.rolled_back && <Badge>되돌림 완료</Badge>}
                    <div className="field-help">
                      {formatTime(snap.created_at)}
                      {snap.characters.length > 0 && ` · 캐릭터: ${snap.characters.join(", ")}`}
                      {(snap.tracked_characters?.length || 0) > 0 && ` · 최근 추적 상태: ${snap.tracked_characters!.join(", ")}`}
                      {snap.lore_characters.length > 0 && ` · 로어북: ${snap.lore_characters.join(", ")}`}
                      {snap.has_word_rules && " · 단어 기반 규칙"}
                      {snap.has_positive_rules && " · POSITIVE 규칙"}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={busy || running || !canRollbackSnapshot(snap, readOnly)}
                    onClick={() => void rollbackSnapshot(snap.id)}
                  >
                    <RotateCcw size={12} />이 시점으로 되돌리기
                  </button>
                </div>
              ))}
            </div>
          )}
          <div className="modal-actions"><button type="button" className="button" onClick={() => setSnapshotsOpen(false)}>닫기</button></div>
        </div>
      </Modal>
    )}

    {/* Reset Confirmation Modal */}
    {resetConfirmOpen && (
      <Modal title="헬퍼 대화 초기화" onClose={() => setResetConfirmOpen(false)} backgroundable={false}>
        <div className="illust-form">
          <p><strong>{botName}</strong>의 헬퍼 대화 이력과 되돌리기 스냅샷을 초기화할까요? 이미 봇에 저장된 캐릭터·로어북·규칙 설정은 유지됩니다.</p>
          <div className="modal-actions">
            <button type="button" className="button" onClick={() => setResetConfirmOpen(false)}>취소</button>
            <button type="button" className="button danger" disabled={busy} onClick={() => void resetSession()}>초기화</button>
          </div>
        </div>
      </Modal>
    )}

    {/* Uploaded Image Preview Modal */}
    {imagePreview && (
      <Modal title={imagePreview.title} onClose={() => setImagePreview(null)} backgroundable={false} className="illust-character-modal">
        <img className="illust-asset-preview" src={imagePreview.src} alt={imagePreview.title} />
      </Modal>
    )}
  </>;
}
