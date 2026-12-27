import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  Check,
  ChevronLeft,
  ChevronRight,
  Contrast,
  ImagePlus,
  LoaderCircle,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  Sparkles,
  Square,
  Trash2,
  WandSparkles,
  X,
  ZoomIn,
} from "lucide-react";
import { Badge, Empty, Modal, Panel, SettingsTabs } from "./components";
import { AssetGroupedOptions } from "./AssetScopeControls";
import { SearchableSelect } from "./SearchableSelect";
import { TagTextarea } from "./TagTextarea";
import {
  useAssetEmotionPresetStudio,
  type StudioItem,
  type StudioMode,
  type StudioModelFamily,
  type StudioCommitPreview,
  type StudioPendingMessage,
} from "./useAssetEmotionPresetStudio";
import type { AssetRecord } from "./asset";
import "./asset-emotion-studio.css";

const ALLOWED_EXTENSIONS = /\.(png|jpe?g|webp)$/i;
const NAME_LIST_IMAGE_EXTENSIONS = /\.(png|jpe?g|webp|avif|gif|bmp)$/i;
const TRAILING_IMAGE_EXT_RE = /(?:\.(?:png|jpe?g|webp|avif|gif|bmp))+$/i;
const MAX_REFERENCE_IMAGE_NAMES = 300;
const MAX_REFERENCE_IMAGE_NAME_LEN = 160;
const MAX_DROP_DIR_DEPTH = 4;
const MAX_DROP_SCAN_ENTRIES = 1000;

function readDirectoryBatch(entry: FileSystemDirectoryEntry): Promise<FileSystemEntry[]> {
  const reader = entry.createReader();
  return new Promise(resolve => {
    const collected: FileSystemEntry[] = [];
    const step = () => {
      try {
        reader.readEntries(
          batch => {
            if (!batch.length) {
              resolve(collected);
              return;
            }
            collected.push(...batch);
            if (collected.length >= MAX_DROP_SCAN_ENTRIES) {
              resolve(collected.slice(0, MAX_DROP_SCAN_ENTRIES));
              return;
            }
            step();
          },
          () => resolve(collected),
        );
      } catch {
        resolve(collected);
      }
    };
    step();
  });
}

async function collectDroppedNameEntries(dataTransfer: DataTransfer): Promise<Array<{ name: string; type?: string }>> {
  const fallbackFiles = Array.from(dataTransfer.files || []).map(file => ({
    name: file.name,
    type: file.type,
  }));
  const rawEntries = Array.from(dataTransfer.items || [])
    .map(item => (typeof item.webkitGetAsEntry === "function" ? item.webkitGetAsEntry() : null))
    .filter((entry): entry is FileSystemEntry => entry !== null);

  if (!rawEntries.some(entry => entry.isDirectory)) {
    return fallbackFiles;
  }

  const collected: Array<{ name: string; type?: string }> = [];
  const walk = async (entry: FileSystemEntry, depth: number): Promise<void> => {
    if (collected.length >= MAX_DROP_SCAN_ENTRIES) return;
    if (entry.isFile) {
      collected.push({ name: entry.name });
      return;
    }
    if (entry.isDirectory && depth < MAX_DROP_DIR_DEPTH) {
      const children = await readDirectoryBatch(entry as FileSystemDirectoryEntry);
      for (const child of children) {
        if (collected.length >= MAX_DROP_SCAN_ENTRIES) break;
        await walk(child, depth + 1);
      }
    }
  };
  for (const entry of rawEntries) {
    if (collected.length >= MAX_DROP_SCAN_ENTRIES) break;
    await walk(entry, 0);
  }
  return collected;
}

function extractReferenceImageNames(entries: Array<{ name: string; type?: string }>): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const entry of entries) {
    if (!NAME_LIST_IMAGE_EXTENSIONS.test(entry.name) && !(entry.type || "").startsWith("image/")) {
      continue;
    }
    const basename = entry.name.replace(/\\/g, "/").split("/").pop() || "";
    const cleaned = stripImageExtensions(basename).replace(/\s+/g, " ").trim().slice(0, MAX_REFERENCE_IMAGE_NAME_LEN);
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
  }
  return out;
}

function mergeReferenceImageNames(existing: string[], incoming: string[]): {
  next: string[];
  addedCount: number;
  skippedDuplicates: number;
  truncatedCount: number;
} {
  const seen = new Set(existing.map(name => name.toLowerCase()));
  const next = [...existing];
  let addedCount = 0;
  let skippedDuplicates = 0;
  let truncatedCount = 0;
  for (const name of incoming) {
    const key = name.toLowerCase();
    if (seen.has(key)) {
      skippedDuplicates += 1;
      continue;
    }
    if (next.length >= MAX_REFERENCE_IMAGE_NAMES) {
      truncatedCount += 1;
      continue;
    }
    seen.add(key);
    next.push(name);
    addedCount += 1;
  }
  return { next, addedCount, skippedDuplicates, truncatedCount };
}

const statusLabels: Record<string, string> = {
  draft: "초안",
  drafting: "초안 중",
  generating: "생성 중",
  inspecting: "검수 중",
  refining: "보정 중",
  ready: "완료",
  error: "오류",
};

const ACTIVE_STATUSES = new Set(["drafting", "generating", "inspecting", "refining"]);

const modelFamilyLabels: Record<StudioModelFamily, string> = {
  anima: "Anima (태그 + 자연어)",
  moss: "MOSS (영어 자연어)",
};

type SlotField = "name" | "label" | "intent" | "framing" | "tags" | "text";
type SlotDrafts = Record<string, Partial<Record<SlotField, string>>>;

function slotDraftKey(sessionId: string, itemId: string): string {
  return `${sessionId}:${itemId}`;
}

function slotFieldValue(item: StudioItem, field: SlotField): string {
  return field === "tags" ? item.tags.join(", ") : item[field];
}


function dropSlotFieldDrafts(drafts: SlotDrafts, key: string, fields: SlotField[]): SlotDrafts {
  if (!fields.some(field => drafts[key]?.[field] !== undefined)) return drafts;
  const slot = { ...drafts[key] };
  for (const field of fields) delete slot[field];
  const next = { ...drafts, [key]: slot };
  if (!Object.keys(slot).length) delete next[key];
  return next;
}

function stripImageExtensions(text: string): string {
  return text.trim().replace(TRAILING_IMAGE_EXT_RE, "").trim();
}

function presetNameSummary(entries: Array<{ name: string; group: string }>, withGroup: boolean): string {
  const shown = entries.slice(0, 5).map(entry => withGroup ? `${entry.name} (${entry.group || "비배포"})` : entry.name);
  return `${shown.join(", ")}${entries.length > shown.length ? ` 외 ${entries.length - shown.length}개` : ""}`;
}

function PendingMessages({ messages, label, className, disabled, onCancel }: {
  messages: StudioPendingMessage[];
  label: string;
  className: string;
  disabled: boolean;
  onCancel: (message: StudioPendingMessage) => void;
}) {
  if (!messages.length) return null;
  return <div className={className} role="group" aria-label={`${label} 대기 중인 요청`}>
    {messages.map(message => {
      const text = message.kind === "regenerate" ? "현재 프롬프트로 재생성" : message.instruction;
      return <span key={message.id} className="emotion-studio-note-chip is-pending" title={text}>
        <strong>{message.paused ? "대기 (일시 중지)" : "대기"}</strong>
        <span>{text}</span>
        <button
          type="button"
          className="emotion-studio-note-remove"
          aria-label={`대기 요청 취소: ${text}`}
          title="대기 요청 취소"
          disabled={disabled}
          onClick={() => onCancel(message)}
        >
          <X size={11} />
        </button>
      </span>;
    })}
  </div>;
}

export function AssetEmotionPresetStudio({
  active,
  tags,
  initialCharacter = "",
  initialStylePresetId = "",
  stylePresets,
  activeModelFamily,
  onNotify,
  onReloadTags,
  onReloadChains,
  onReloadGallery,
  onOpenQueue,
  onFlushPendingPresets,
}: {
  active: boolean;
  tags: AssetRecord;
  initialCharacter?: string;
  initialStylePresetId?: string;
  stylePresets: AssetRecord[];
  activeModelFamily: StudioModelFamily;
  onNotify: (message: string) => void;
  onReloadTags: () => void;
  onReloadChains: () => void;
  onReloadGallery: () => void;
  onOpenQueue: () => void;
  onFlushPendingPresets?: (stylePresetId: string, character: string) => Promise<void>;
}) {
  const studio = useAssetEmotionPresetStudio({ active, onNotify, onFlushPendingPresets });
  const { session } = studio;
  const [view, setView] = useState<"board" | "compare">("board");
  const [filter, setFilter] = useState<"all" | "approved" | "rejected" | "pending" | "dirty">("all");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [activeItemId, setActiveItemId] = useState("");
  const [baselineItemId, setBaselineItemId] = useState("");
  const [promptDraft, setPromptDraft] = useState("");
  const [planRequestDraft, setPlanRequestDraft] = useState("");
  const [showBaselineCompare, setShowBaselineCompare] = useState(false);
  const [slotDrafts, setSlotDrafts] = useState<SlotDrafts>({});
  const [modelFamilyTarget, setModelFamilyTarget] = useState<StudioModelFamily | null>(null);
  const [cardSize, setCardSize] = useState<"compact" | "large" | "xlarge">(() => {
    try {
      const saved = localStorage.getItem("comfy-emotion-studio-card-size");
      return saved === "compact" || saved === "xlarge" ? saved : "large";
    } catch {
      return "large";
    }
  });
  const [cardInstructions, setCardInstructions] = useState<Record<string, string>>({});
  const [dragging, setDragging] = useState(false);
  const [darkChecker, setDarkChecker] = useState(false);
  const [zoomImage, setZoomImage] = useState<{ src: string; title: string } | null>(null);
  const [createOpen, setCreateOpen] = useState(false);
  const [createStep, setCreateStep] = useState<1 | 2>(1);
  const [newSessionName, setNewSessionName] = useState("");
  const [newSessionGroup, setNewSessionGroup] = useState("");
  const [newSessionGroupTouched, setNewSessionGroupTouched] = useState(false);
  const [newSessionMode, setNewSessionMode] = useState<StudioMode>("reference");
  const [addSlotOpen, setAddSlotOpen] = useState(false);
  const [newSlotName, setNewSlotName] = useState("");
  const [newSlotLabel, setNewSlotLabel] = useState("");
  const [newSlotIntent, setNewSlotIntent] = useState("");
  const [commitOpen, setCommitOpen] = useState(false);
  const [commitGroup, setCommitGroup] = useState("");
  const [commitPrefix, setCommitPrefix] = useState("");
  const [commitPreview, setCommitPreview] = useState<{ key: string; data: StudioCommitPreview | null; error: string } | null>(null);
  const [commitMode, setCommitMode] = useState<"approved" | "selected" | "all">("approved");
  const [commitOverwrite, setCommitOverwrite] = useState(true);
  const [createChain, setCreateChain] = useState(false);
  const [chainName, setChainName] = useState("");
  const [resetOpen, setResetOpen] = useState(false);
  const [resetScope, setResetScope] = useState<"results_and_drafts" | "generated_only">("results_and_drafts");
  const [resetTargetIds, setResetTargetIds] = useState<string[] | null>(null);
  const [resetKeepApproved, setResetKeepApproved] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const nameListFileInputRef = useRef<HTMLInputElement>(null);
  const stageRef = useRef<HTMLElement>(null);
  const boardScroll = useRef<number | null>(null);
  const shownView = useRef(view);
  const running = !!session?.run_state?.running;
  const missingTarget = !!session && (!session.character || !session.style_preset_id);
  // Only for starting another run and for settings the running job reads.
  const locked = studio.busy || running;
  const hasExplicitActiveIds = Array.isArray(session?.run_state?.active_item_ids);
  const activeRunIds = useMemo(
    () => new Set(session?.run_state?.active_item_ids || []),
    [session?.run_state?.active_item_ids],
  );

  function isItemLocked(item: StudioItem | null): boolean {
    if (!item) return running;
    if (studio.isItemBusy(item.id)) return true;
    if (ACTIVE_STATUSES.has(item.status) || activeRunIds.has(item.id)) return true;
    if (running && !hasExplicitActiveIds) {
      return session?.run_state?.current_item_id ? session.run_state.current_item_id === item.id : true;
    }
    return false;
  }

  // While a run is active the request is queued on the server, so only this card's own request blocks it.
  function isEditBlocked(itemId: string): boolean {
    return missingTarget || studio.isItemBusy(itemId) || (!running && studio.busy);
  }

  useEffect(() => {
    setPromptDraft(session?.user_prompt || "");
  }, [session?.id, session?.user_prompt]);

  useEffect(() => {
    try {
      localStorage.setItem("comfy-emotion-studio-card-size", cardSize);
    } catch { /* ignore storage errors */ }
  }, [cardSize]);

  useEffect(() => {
    setPlanRequestDraft("");
    setShowBaselineCompare(false);
    setCardInstructions({});
  }, [session?.id]);

  useLayoutEffect(() => { boardScroll.current = null; }, [session?.id]);
  // The board is unmounted in the compare view, so restore the page position in the frame it returns.
  useLayoutEffect(() => {
    if (shownView.current === view) return;
    shownView.current = view;
    if (view === "compare") stageRef.current?.scrollIntoView({ block: "start" });
    else if (boardScroll.current !== null) window.scrollTo(0, boardScroll.current);
  }, [view]);

  const pendingMessages = session?.pending_messages || [];
  const pausedMessageCount = pendingMessages.filter(message => message.paused).length;

  const studioMode: StudioMode = session?.studio_mode === "prompt" ? "prompt" : "reference";
  const isPromptMode = studioMode === "prompt";
  const compareViewLabel = isPromptMode ? "상세 검수" : "나란히 비교";
  const compareShortLabel = isPromptMode ? "상세" : "비교";
  const referenceImageNames = session?.reference_image_names || [];
  const canPlanFromPrompt = !!planRequestDraft.trim() || referenceImageNames.length > 0;

  const items = session?.items || [];
  const imageCount = useMemo(() => items.filter(item => !!item.original_image).length, [items]);
  const approvedCount = useMemo(() => items.filter(item => item.approval === "approved").length, [items]);
  const rejectedCount = useMemo(() => items.filter(item => item.approval === "rejected").length, [items]);
  const pendingCount = useMemo(() => items.filter(item => item.approval === "pending").length, [items]);
  const dirtyCount = useMemo(() => items.filter(item => item.prompt_dirty).length, [items]);

  const filteredItems = useMemo(() => items.filter(item => {
    if (filter === "approved") return item.approval === "approved";
    if (filter === "rejected") return item.approval === "rejected";
    if (filter === "pending") return item.approval === "pending";
    if (filter === "dirty") return item.prompt_dirty;
    return true;
  }), [items, filter]);

  const activeItem = useMemo(
    () => items.find(item => item.id === activeItemId) || filteredItems[0] || items[0] || null,
    [items, filteredItems, activeItemId],
  );
  const activeIndex = activeItem ? filteredItems.findIndex(item => item.id === activeItem.id) : -1;
  const activeItemLocked = isItemLocked(activeItem);

  useEffect(() => {
    if (activeItem) setActiveItemId(activeItem.id);
  }, [activeItem?.id]);

  // Forget drafts of deleted slots and workrooms, and drafts the server value has caught up with.
  useEffect(() => {
    if (!session) return;
    const sessionIds = new Set([session.id, ...studio.sessions.map(entry => entry.id)]);
    setSlotDrafts(prev => {
      let next = prev;
      for (const [key, slot] of Object.entries(prev)) {
        const [sessionId, itemId] = key.split(":");
        const fields = Object.keys(slot) as SlotField[];
        if (!sessionIds.has(sessionId)) {
          next = dropSlotFieldDrafts(next, key, fields);
        } else if (sessionId === session.id) {
          const item = session.items.find(entry => entry.id === itemId);
          next = dropSlotFieldDrafts(next, key, fields.filter(field => !item || slot[field] === slotFieldValue(item, field)));
        }
      }
      return next;
    });
  }, [session, studio.sessions]);

  function slotValue(field: SlotField, item: StudioItem | null = activeItem): string {
    if (!item || !session) return "";
    return slotDrafts[slotDraftKey(session.id, item.id)]?.[field] ?? slotFieldValue(item, field);
  }

  function editSlotField(field: SlotField, value: string) {
    if (!activeItem || !session) return;
    const key = slotDraftKey(session.id, activeItem.id);
    const serverValue = slotFieldValue(activeItem, field);
    setSlotDrafts(prev => value === serverValue
      ? dropSlotFieldDrafts(prev, key, [field])
      : { ...prev, [key]: { ...prev[key], [field]: value } });
  }

  function clearSlotDrafts(sessionId: string, itemIds: string[], fields: SlotField[]) {
    setSlotDrafts(prev => itemIds.reduce((next, itemId) => dropSlotFieldDrafts(next, slotDraftKey(sessionId, itemId), fields), prev));
  }

  useEffect(() => {
    if (!active || view !== "compare" || !activeItem || !session || zoomImage || modelFamilyTarget) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT" || target.isContentEditable)) {
        return;
      }
      if (event.key === "ArrowLeft" && activeIndex > 0) {
        event.preventDefault();
        setActiveItemId(filteredItems[activeIndex - 1].id);
      } else if (event.key === "ArrowRight" && activeIndex >= 0 && activeIndex < filteredItems.length - 1) {
        event.preventDefault();
        setActiveItemId(filteredItems[activeIndex + 1].id);
      } else if ((event.key === "o" || event.key === "O") && !activeItemLocked) {
        event.preventDefault();
        void studio.setApproval([activeItem.id], "approved");
      } else if ((event.key === "x" || event.key === "X") && !activeItemLocked) {
        event.preventDefault();
        void studio.setApproval([activeItem.id], "rejected");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [active, view, activeItem, activeIndex, filteredItems, activeItemLocked, session, studio, zoomImage, modelFamilyTarget]);

  function activeHistoryOf(item: StudioItem | null) {
    if (!item?.history?.length) return null;
    return item.history.find(h => h.id === item.active_history_id) || item.history[item.history.length - 1];
  }

  const activeHistory = activeHistoryOf(activeItem);
  const baselineCandidates = items.filter(item => item.id !== activeItem?.id && activeHistoryOf(item));
  const fallbackBaseline = baselineCandidates.find(item => item.id === baselineItemId)
    || baselineCandidates.find(item => item.approval === "approved")
    || baselineCandidates[0]
    || null;
  const fallbackBaselineImage = activeHistoryOf(fallbackBaseline)?.image_url || "";

  const selectableFilteredIds = filteredItems.filter(item => !isItemLocked(item)).map(item => item.id);
  const selectedUnlockedIds = selectedIds.filter(id => {
    const target = items.find(item => item.id === id);
    return !!target && !isItemLocked(target);
  });
  const allFilteredSelected = selectableFilteredIds.length > 0 && selectableFilteredIds.every(id => selectedIds.includes(id));
  const activeDisplayName = activeItem ? activeItem.emotion_name : "";
  const hasOriginalStageImage = !isPromptMode && !!activeItem?.original_image?.url;
  const leftStageImageUrl = hasOriginalStageImage ? activeItem!.original_image!.url : fallbackBaselineImage;
  const leftStageImageAlt = hasOriginalStageImage ? `${activeDisplayName} 원본` : "비교 기준 이미지";
  const leftStageZoomTitle = hasOriginalStageImage ? `${activeDisplayName} · 원본` : `${activeDisplayName} · 비교 기준`;

  function changeView(next: "board" | "compare") {
    if (next === view) return;
    if (view === "board") boardScroll.current = window.scrollY;
    setView(next);
  }

  function openCompareView(itemId: string) {
    setActiveItemId(itemId);
    changeView("compare");
  }

  function openZoomImage(src: string, title: string) {
    setZoomImage({ src, title });
  }

  async function handleFiles(fileList: FileList | File[]) {
    const files = Array.from(fileList).filter(file => ALLOWED_EXTENSIONS.test(file.name) || file.type.startsWith("image/"));
    if (!files.length) {
      studio.setError("PNG, JPEG, WebP 이미지 파일을 선택하세요.");
      return;
    }
    if (!session) {
      setCreateOpen(true);
      return;
    }
    await studio.uploadOriginals(files);
  }

  async function saveReferenceImageNames(nextNames: string[]): Promise<boolean> {
    if (!session) return false;
    const updated = await studio.updateSession({ reference_image_names: nextNames });
    if (!updated) return false;
    if (!Array.isArray(updated.reference_image_names)) {
      studio.setError("서버가 최신 코드로 재시작되지 않아 이름 리스트를 저장하지 못했습니다. 서버를 재시작한 뒤 다시 시도해 주세요.");
      return false;
    }
    return true;
  }

  async function handleReferenceNameEntries(entries: Array<{ name: string; type?: string }>) {
    if (!session) {
      setCreateOpen(true);
      return;
    }
    const incoming = extractReferenceImageNames(entries);
    if (!incoming.length) {
      studio.setError("이름을 추출할 이미지 파일(PNG, JPEG, WebP, AVIF, GIF)을 선택하세요.");
      return;
    }
    const { next, addedCount, skippedDuplicates, truncatedCount } = mergeReferenceImageNames(referenceImageNames, incoming);
    if (addedCount === 0) {
      if (truncatedCount > 0) {
        onNotify(`참조 이름 리스트가 최대 ${MAX_REFERENCE_IMAGE_NAMES}개에 도달해 더 추가할 수 없습니다.`);
      } else {
        onNotify("이미 목록에 있는 이름만 포함되어 추가된 항목이 없습니다.");
      }
      return;
    }
    const saved = await saveReferenceImageNames(next);
    if (!saved) return;
    const notes: string[] = [];
    if (skippedDuplicates > 0) notes.push(`중복 ${skippedDuplicates}개 제외`);
    if (truncatedCount > 0) notes.push(`최대 ${MAX_REFERENCE_IMAGE_NAMES}개 제한으로 ${truncatedCount}개 생략`);
    onNotify(`이미지 이름 ${addedCount}개를 추가했습니다. (이름 리스트만 사용${notes.length ? ` · ${notes.join(", ")}` : ""})`);
  }

  async function handleRemoveReferenceName(targetName: string) {
    const next = referenceImageNames.filter(name => name !== targetName);
    await saveReferenceImageNames(next);
  }

  async function handleClearReferenceNames() {
    if (!referenceImageNames.length) return;
    const saved = await saveReferenceImageNames([]);
    if (saved) onNotify("참조 이름 리스트를 비웠습니다.");
  }

  function handleDrop(event: React.DragEvent) {
    event.preventDefault();
    setDragging(false);
    if (studio.busy) return;
    if (isPromptMode) {
      const pendingEntries = collectDroppedNameEntries(event.dataTransfer);
      void pendingEntries.then(entries => handleReferenceNameEntries(entries));
      return;
    }
    if (event.dataTransfer.files?.length) {
      void handleFiles(event.dataTransfer.files);
    }
  }

  async function handleCreateSession() {
    const name = newSessionName.trim() || "새 감정 프리셋 세트";
    const groupName = newSessionGroup.trim() || name;
    const created = await studio.createSession({
      name,
      groupName,
      character: initialCharacter || "",
      stylePresetId: initialStylePresetId || "",
      modelFamily: activeModelFamily,
      studioMode: newSessionMode,
      userPrompt: "",
      autoRefineRounds: 2,
    });
    if (created) {
      setCreateOpen(false);
      setCreateStep(1);
      setNewSessionName("");
      setNewSessionGroup("");
      setNewSessionGroupTouched(false);
      setNewSessionMode("reference");
    }
  }

  function openCreateModal() {
    setCreateStep(1);
    setNewSessionName("");
    setNewSessionGroup("");
    setNewSessionGroupTouched(false);
    setNewSessionMode("reference");
    setCreateOpen(true);
  }

  // Returns false only when unsaved edits could not be saved.
  async function saveSlotEdits(item: StudioItem): Promise<boolean> {
    if (!session) return false;
    const key = slotDraftKey(session.id, item.id);
    // Send edited fields only, so values changed on the server meanwhile are not overwritten.
    const submitted = dirtySlotFields(item).map(field => ({ field, value: slotValue(field, item) }));
    if (!submitted.length) return true;
    const res = await studio.updateItem(item.id, Object.fromEntries(submitted.map(({ field, value }) => [
      field,
      field === "tags" ? value.split(",").map(part => part.trim()).filter(Boolean) : value,
    ])));
    if (!res) return false;
    // Keep anything typed after the save was sent.
    setSlotDrafts(prev => dropSlotFieldDrafts(prev, key, submitted
      .filter(({ field, value }) => prev[key]?.[field] === value)
      .map(({ field }) => field)));
    onNotify("슬롯 표정·구도 내용을 저장했습니다.");
    return true;
  }

  async function restoreActiveItemHistory(historyId: string) {
    if (!activeItem || !session) return;
    const res = await studio.restoreHistory(activeItem.id, historyId);
    if (res) clearSlotDrafts(session.id, [activeItem.id], ["tags", "text", "framing"]);
  }

  async function redraftSlots() {
    if (!session) return;
    const res = await studio.runDraft({
      itemIds: selectedIds.length ? selectedIds : undefined,
      appendFromText: false,
      userPrompt: promptDraft,
    });
    if (!res) return;
    clearSlotDrafts(
      session.id,
      selectedIds.length ? selectedIds : items.map(item => item.id),
      session.model_family === "moss" ? ["text", "framing", "intent"] : ["tags", "text", "framing", "intent"],
    );
  }

  function changeModelFamily(next: StudioModelFamily) {
    if (items.some(item => item.tags.length > 0 || item.text.trim())) setModelFamilyTarget(next);
    else void studio.updateSession({ model_family: next });
  }

  function openCommitModal() {
    if (!session) return;
    const defaultGroup = session.group_name || session.name || "";
    setCommitGroup(defaultGroup);
    setCommitPrefix("");
    setCommitMode(approvedCount > 0 ? "approved" : selectedIds.length > 0 ? "selected" : "all");
    setCommitOverwrite(true);
    setCreateChain(false);
    setChainName(defaultGroup || session.name);
    setCommitOpen(true);
  }

  const commitOptions = {
    groupName: commitGroup.trim(),
    namePrefix: commitPrefix,
    targetMode: commitMode,
    itemIds: selectedIds,
    overwrite: commitOverwrite,
  };

  async function handleCommit() {
    const result = await studio.commitPresets({
      ...commitOptions,
      createChainPreset: createChain,
      chainName: chainName.trim() || commitGroup.trim(),
    });
    if (!result) return;
    setCommitOpen(false);
    onReloadTags();
    if (createChain) onReloadChains();
    onReloadGallery();
    const images = result.asset_images;
    let imageNote = "";
    if (images) {
      imageNote = ` 에셋 이미지: 추가 ${images.added}장 · 이미 있음 ${images.existing}장 · 실패 ${images.failed.length}장.`;
      if (images.representative_conflicts.length) {
        imageNote += ` 같은 폴더를 쓰는 슬롯이 있어 대표 이미지는 앞 슬롯 것으로 유지했습니다: ${images.representative_conflicts.join(", ")}.`;
      }
      if (images.failed.length) {
        const reasons = [...new Set(images.failed.map(entry => `${entry.name} — ${entry.error}`))];
        studio.setError(`에셋에 넣지 못한 이미지 ${images.failed.length}장: ${reasons.slice(0, 3).join(" / ")}${reasons.length > 3 ? " 외" : ""}`);
      }
    }
    if (result.chain_preset && !result.chain_preset.success) {
      onNotify(`표정·구도 ${result.saved_count}개를 저장했지만 체인 생성에 실패했습니다: ${result.chain_preset.error}${imageNote}`);
    } else {
      onNotify(`표정·구도 프리셋 ${result.saved_count}개를 ‘${result.group || "비배포 (기본)"}’ 그룹에 저장했습니다.${imageNote}`);
    }
  }

  const editableSlotFields: SlotField[] = session?.model_family === "moss"
    ? ["name", "label", "intent", "framing", "text"]
    : ["name", "label", "intent", "framing", "tags", "text"];
  const slotDirty = !!activeItem && dirtySlotFields(activeItem).length > 0;

  function dirtySlotFields(item: StudioItem): SlotField[] {
    return editableSlotFields.filter(field => slotValue(field, item) !== slotFieldValue(item, field));
  }

  const commitTargets = items.filter(item => {
    const hasPrompt = session?.model_family === "moss"
      ? !!item.text.trim()
      : (item.tags.length > 0 || !!item.text.trim());
    if (!hasPrompt) return false;
    if (commitMode === "approved") return item.approval === "approved";
    if (commitMode === "selected") return selectedIds.includes(item.id);
    return true;
  });
  const commitCount = commitTargets.length;
  const conflictingPresets = commitPreview?.data ? [...commitPreview.data.other_groups, ...commitPreview.data.same_group] : [];
  const commitPreviewKey = commitOpen && commitCount
    ? JSON.stringify([commitOptions, commitTargets.map(item => [item.id, item.emotion_name])])
    : "";
  // Saving waits for the preview, so an overwrite warning cannot be missed by clicking quickly.
  const commitPreviewPending = !!commitPreviewKey && commitPreview?.key !== commitPreviewKey;

  useEffect(() => {
    if (!commitPreviewKey) {
      setCommitPreview(null);
      return;
    }
    let current = true;
    const timer = window.setTimeout(() => {
      studio.previewCommit(commitOptions)
        .then(data => { if (current) setCommitPreview({ key: commitPreviewKey, data, error: "" }); })
        .catch(cause => {
          if (current) setCommitPreview({ key: commitPreviewKey, data: null, error: cause instanceof Error ? cause.message : String(cause) });
        });
    }, 200);
    return () => { current = false; window.clearTimeout(timer); };
  }, [commitPreviewKey]);

  function openResetModal(targetIds: string[] | null) {
    if (!session) return;
    setResetTargetIds(targetIds);
    setResetScope("results_and_drafts");
    setResetKeepApproved(targetIds === null && approvedCount > 0);
    setResetOpen(true);
  }

  const resetTargets = useMemo(() => {
    const pool = resetTargetIds ? items.filter(item => resetTargetIds.includes(item.id)) : items;
    return resetKeepApproved ? pool.filter(item => item.approval !== "approved") : pool;
  }, [items, resetTargetIds, resetKeepApproved]);
  const resetTargetCount = resetTargets.length;

  async function handleReset() {
    if (!session) return;
    const res = await studio.resetItems({
      scope: resetScope,
      itemIds: resetTargetIds || undefined,
      keepApproved: resetKeepApproved,
    });
    if (!res) return;
    if (resetScope === "results_and_drafts") clearSlotDrafts(session.id, resetTargets.map(item => item.id), ["tags", "text", "framing"]);
    setResetOpen(false);
    if (resetTargetIds) setSelectedIds([]);
  }

  function setCardInstruction(itemId: string, value: string) {
    setCardInstructions(prev => {
      if (!value) {
        if (!(itemId in prev)) return prev;
        const next = { ...prev };
        delete next[itemId];
        return next;
      }
      return { ...prev, [itemId]: value };
    });
  }

  // The AI rewrites the saved prompt, so unsaved edits of the slot are saved first.
  function requestAiEdit(item: StudioItem, instruction: string, options?: { recordNote?: boolean }) {
    return studio.aiEditItem(item.id, instruction, true, promptDraft, { ...options, beforeSend: () => saveSlotEdits(item) });
  }

  async function submitCardInstruction(item: StudioItem) {
    const text = (cardInstructions[item.id] || "").trim();
    if (!text || isEditBlocked(item.id)) return;
    const res = await requestAiEdit(item, text);
    if (res) clearSubmittedInstructions([{ item_id: item.id, instruction: text }]);
  }

  // Keep anything typed after the request was sent.
  function clearSubmittedInstructions(submitted: Array<{ item_id: string; instruction: string }>) {
    setCardInstructions(prev => {
      const next = { ...prev };
      for (const entry of submitted) {
        if ((next[entry.item_id] || "").trim() === entry.instruction) delete next[entry.item_id];
      }
      return next;
    });
  }

  function clearSubmittedPlan(submitted: string) {
    setPlanRequestDraft(current => current === submitted ? "" : current);
  }

  function reviewFixText(item: StudioItem): string {
    if (!item.ai_review) return "";
    return (item.ai_review.issues?.length ? item.ai_review.issues.join("; ") : item.ai_review.summary).trim();
  }

  function isRetryBlocked(item: StudioItem): boolean {
    const fixText = reviewFixText(item);
    return !fixText || isEditBlocked(item.id) || isItemLocked(item)
      || pendingMessages.some(message => message.item_id === item.id && message.instruction === fixText);
  }

  function retryReviewIssues(item: StudioItem) {
    if (isRetryBlocked(item)) return;
    void requestAiEdit(item, reviewFixText(item), { recordNote: false });
  }

  function isRegenerateBlocked(item: StudioItem): boolean {
    return isEditBlocked(item.id) || isItemLocked(item)
      || pendingMessages.some(message => message.item_id === item.id && message.kind === "regenerate");
  }

  async function regenerateActiveItem(item: StudioItem) {
    if (!await saveSlotEdits(item)) return;
    await studio.regenerateItem(item.id, promptDraft);
  }

  const pendingCardEdits = useMemo(
    () => items
      .map(item => ({ item_id: item.id, instruction: (cardInstructions[item.id] || "").trim() }))
      .filter(entry => !!entry.instruction),
    [items, cardInstructions],
  );

  const batchEditBlocked = pendingCardEdits.some(entry => isEditBlocked(entry.item_id));

  async function submitBatchCardInstructions() {
    if (!pendingCardEdits.length || batchEditBlocked) return;
    const res = await studio.batchAiEdit(pendingCardEdits, true, promptDraft);
    if (res) clearSubmittedInstructions(pendingCardEdits);
  }

  const activeAiInstruction = activeItem ? (cardInstructions[activeItem.id] || "") : "";

  const staleDirectiveCount = useMemo(() => {
    if (!session) return 0;
    const trimmedDraft = promptDraft.trim();
    if (!trimmedDraft) return 0;
    const savedPrompt = (session.user_prompt || "").trim();
    const draftedPending = items.filter(
      item => item.approval !== "approved" && (item.tags.length > 0 || item.text.trim().length > 0),
    );
    if (trimmedDraft !== savedPrompt) return draftedPending.length;
    if (!session.user_prompt_hash) return 0;
    return draftedPending.filter(
      item => (item.drafted_user_prompt_hash || "") !== session.user_prompt_hash,
    ).length;
  }, [session, items, promptDraft]);

  function cardStatusPill(item: StudioItem): { label: string; tone: string } | null {
    if (item.status === "error") return { label: "오류", tone: "rose" };
    if (ACTIVE_STATUSES.has(item.status)) return { label: statusLabels[item.status] || item.status, tone: "lavender" };
    if (item.approval === "approved") return { label: "승인", tone: "green" };
    if (item.approval === "rejected") return { label: "재생성 필요", tone: "rose" };
    return null;
  }

  return <div className={`emotion-studio${darkChecker ? " is-dark-checker" : ""}`}>
    {!session ? <>
      {studio.error && <div className="settings-feedback error" role="alert">
        <p>{studio.error}</p>
        <button type="button" className="button secondary small" onClick={() => studio.setError("")}>닫기</button>
      </div>}
      <Panel title="AI 감정 제작소 시작하기">
        <Empty title="작업실이 아직 없습니다">
          <span><strong>이미지 참조</strong>로 원본을 따라 만들거나, <strong>말로 만들기</strong>로 원하는 감정 세트를 한 번에 기획해 보세요.</span>
          <div className="asset-actions">
            <button type="button" className="button primary" onClick={openCreateModal}><Plus size={14} />새 작업실 만들기</button>
          </div>
        </Empty>
      </Panel>
    </> : (
      <div className="emotion-studio-layout">
        <aside className="emotion-studio-sidebar" aria-label="작업실 설정 및 감정 입력">
          <div className="emotion-studio-session-row">
            <select
              aria-label="작업실 선택"
              value={session.id}
              disabled={studio.busy || studio.loading}
              onChange={event => {
                setSelectedIds([]);
                setActiveItemId("");
                setFilter("all");
                void studio.selectSession(event.target.value);
              }}
            >
              {studio.sessions.map(entry => (
                <option key={entry.id} value={entry.id}>
                  {entry.name} ({entry.approved_count}/{entry.item_count}){entry.running ? " · 실행 중" : ""}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="icon-button"
              aria-label="새 작업실"
              title="새 작업실"
              disabled={studio.busy}
              onClick={openCreateModal}
            >
              <Plus size={15} />
            </button>
            <button
              type="button"
              className="icon-button"
              aria-label="작업실 목록 새로고침"
              title="작업실 목록 새로고침"
              disabled={studio.busy}
              onClick={() => void studio.loadSessions()}
            >
              <RefreshCw size={14} />
            </button>
            <button
              type="button"
              className="icon-button emotion-studio-danger-icon"
              aria-label="작업실 삭제"
              title="작업실 삭제"
              disabled={locked}
              onClick={() => {
                if (window.confirm(`작업실 ‘${session.name}’과 테스트 이미지를 삭제할까요?`)) {
                  void studio.deleteSession(session.id);
                }
              }}
            >
              <Trash2 size={14} />
            </button>
          </div>

          <div className="emotion-studio-mode-bar" role="group" aria-label="작업실 모드">
            <button
              type="button"
              className={`emotion-studio-mode-btn${!isPromptMode ? " is-active" : ""}`}
              aria-pressed={!isPromptMode}
              disabled={locked}
              onClick={() => { if (isPromptMode) void studio.updateSession({ studio_mode: "reference" }); }}
            >
              이미지 참조
            </button>
            <button
              type="button"
              className={`emotion-studio-mode-btn${isPromptMode ? " is-active" : ""}`}
              aria-pressed={isPromptMode}
              disabled={locked}
              onClick={() => { if (!isPromptMode) void studio.updateSession({ studio_mode: "prompt" }); }}
            >
              말로 만들기
            </button>
          </div>

          {studio.error && <div className="emotion-studio-inline-error" role="alert">
            <span>{studio.error}</span>
            <button type="button" className="icon-button" aria-label="오류 닫기" onClick={() => studio.setError("")}><X size={13} /></button>
          </div>}

          <section className="emotion-studio-step" aria-labelledby="emotion-step-target">
            <h2 id="emotion-step-target" className="emotion-studio-step-title">
              <span>1. 테스트 대상</span>
              {missingTarget && <Badge tone="rose">미설정</Badge>}
            </h2>
            <label className="field">테스트 그림체
              <SearchableSelect
                aria-label="테스트 그림체"
                value={session.style_preset_id}
                disabled={locked}
                onChange={event => void studio.updateSession({ style_preset_id: event.target.value })}
              >
                <option value="">그림체 선택</option>
                <AssetGroupedOptions items={stylePresets.map(style => ({ id: style.id, name: style.name, scope: style.scope }))} />
              </SearchableSelect>
            </label>
            <label className="field">테스트 캐릭터
              <SearchableSelect
                aria-label="테스트 캐릭터"
                value={session.character}
                disabled={locked}
                onChange={event => void studio.updateSession({ character: event.target.value })}
              >
                <option value="">캐릭터 선택</option>
                <AssetGroupedOptions items={Object.keys(tags.characters || {}).map(name => ({ id: name, name, scope: tags.preset_scopes?.characters?.[name] || "local" }))} />
              </SearchableSelect>
            </label>
            <div className="emotion-studio-pair-fields">
              <label className="field">모델 모드
                <select aria-label="모델 모드" value={session.model_family} disabled={locked} onChange={event => changeModelFamily(event.target.value as StudioModelFamily)}>
                  <option value="anima">{modelFamilyLabels.anima}</option>
                  <option value="moss">{modelFamilyLabels.moss}</option>
                </select>
              </label>
              <label className="field">자동 보정
                <select aria-label="자동 보정" value={session.auto_refine_rounds} disabled={locked} onChange={event => void studio.updateSession({ auto_refine_rounds: Number(event.target.value) })}>
                  <option value={0}>0회</option>
                  <option value={1}>1회</option>
                  <option value={2}>2회</option>
                  <option value={3}>3회</option>
                </select>
              </label>
            </div>
          </section>

          <section className="emotion-studio-step" aria-labelledby="emotion-step-input">
            <h2 id="emotion-step-input" className="emotion-studio-step-title">
              <span>{isPromptMode ? "2. 말로 감정 기획" : "2. 원본 이미지 & 추가 지시"}</span>
              {isPromptMode
                ? (referenceImageNames.length > 0 && <Badge tone="neutral">이름 {referenceImageNames.length}개</Badge>)
                : (imageCount > 0 && <Badge tone="neutral">{imageCount}장</Badge>)}
            </h2>
            {isPromptMode ? (
              <>
                <input
                  ref={nameListFileInputRef}
                  type="file"
                  multiple
                  accept="image/png,image/jpeg,image/webp,image/avif,image/gif,image/bmp,image/*"
                  hidden
                  onChange={event => {
                    const selected = Array.from(event.target.files || []).map(file => ({ name: file.name, type: file.type }));
                    event.target.value = "";
                    if (selected.length) void handleReferenceNameEntries(selected);
                  }}
                />
                <label className="field">감정 세트 / 추가 요청
                  <textarea
                    rows={3}
                    placeholder={
                      referenceImageNames.length > 0
                        ? (items.length === 0
                          ? "선택: 아래 이름 리스트를 보고 어떻게 생성할지 지시하세요 (비워두면 AI가 리스트를 보고 자동 결정)"
                          : "선택: 이름 리스트나 말로 추가할 감정을 요청하세요 (예: 리스트에서 남은 분노·당황 표정 추가해줘)")
                        : (items.length === 0
                          ? "예: 남자 감정 프리셋 20종 만들어줘 (일상·분노·당황·미소·피곤함 등)"
                          : "예: 전투·분노 표정 5종 더 추가해줘")
                    }
                    value={planRequestDraft}
                    onChange={event => setPlanRequestDraft(event.target.value)}
                  />
                </label>
                <button
                  type="button"
                  className={`emotion-studio-dropzone${referenceImageNames.length > 0 ? " is-compact" : ""}${dragging ? " is-dragging" : ""}`}
                  disabled={studio.busy}
                  onClick={() => nameListFileInputRef.current?.click()}
                  onDragOver={event => { event.preventDefault(); if (!studio.busy) setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={handleDrop}
                >
                  <ImagePlus size={18} aria-hidden="true" />
                  <span className="emotion-studio-dropzone-text">
                    <strong>이미지 추가 (이름 리스트만)</strong>
                    {referenceImageNames.length === 0 && <small>파일명만 추출 · AI가 리스트를 보고 생성 결정</small>}
                  </span>
                  {referenceImageNames.length > 0 && <Badge tone="lavender">{referenceImageNames.length}개</Badge>}
                </button>
                {referenceImageNames.length > 0 && (
                  <div className="emotion-studio-name-list-box" role="region" aria-label="참조 이름 리스트">
                    <div className="emotion-studio-name-list-head">
                      <span className="emotion-studio-name-list-meta">참조 이름 리스트 · 이미지 미첨부</span>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={studio.busy}
                        onClick={() => void handleClearReferenceNames()}
                      >
                        비우기
                      </button>
                    </div>
                    <div className="emotion-studio-name-list">
                      {referenceImageNames.map(name => (
                        <span key={name} className="emotion-studio-name-chip" title={name}>
                          <span>{name}</span>
                          <button
                            type="button"
                            className="emotion-studio-name-remove"
                            aria-label={`${name} 목록에서 제외`}
                            disabled={studio.busy}
                            onClick={() => void handleRemoveReferenceName(name)}
                          >
                            <X size={11} />
                          </button>
                        </span>
                      ))}
                    </div>
                  </div>
                )}
                <div className="emotion-studio-util-row">
                  {items.length > 0 && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={locked || !canPlanFromPrompt}
                      onClick={() => {
                        const req = planRequestDraft;
                        void studio.runDraft({ appendFromText: true, planRequest: req, userPrompt: promptDraft }).then(res => {
                          if (res) clearSubmittedPlan(req);
                        });
                      }}
                    >
                      <Sparkles size={13} />말로 슬롯 추가
                    </button>
                  )}
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={studio.busy}
                    onClick={() => { setNewSlotName(""); setNewSlotLabel(""); setNewSlotIntent(""); setAddSlotOpen(true); }}
                  >
                    <Plus size={13} />빈 슬롯 추가
                  </button>
                </div>
                <label className="field">공통 구도·연출 지시 (선택)
                  <textarea
                    rows={2}
                    disabled={running}
                    placeholder="예: cowboy shot 구도로, 과장된 만화 이펙트 없이"
                    value={promptDraft}
                    onChange={event => setPromptDraft(event.target.value)}
                    onBlur={() => {
                      if (!running && promptDraft !== session.user_prompt) {
                        void studio.saveUserPrompt(promptDraft);
                      }
                    }}
                  />
                </label>
                {staleDirectiveCount > 0 && (
                  <p className="emotion-studio-directive-hint" role="status">
                    공통 지시 미반영 슬롯 {staleDirectiveCount}개 · 실행 시 초안부터 다시 적용됩니다
                  </p>
                )}
              </>
            ) : (
              <>
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept="image/png,image/jpeg,image/webp"
                  hidden
                  onChange={event => {
                    if (event.target.files?.length) void handleFiles(event.target.files);
                    event.target.value = "";
                  }}
                />
                <button
                  type="button"
                  className={`emotion-studio-dropzone${imageCount > 0 ? " is-compact" : ""}${dragging ? " is-dragging" : ""}`}
                  disabled={studio.busy}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={event => { event.preventDefault(); if (!studio.busy) setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={handleDrop}
                >
                  <ImagePlus size={18} aria-hidden="true" />
                  <span className="emotion-studio-dropzone-text">
                    <strong>{imageCount > 0 ? "원본 이미지 추가" : "원본 감정 이미지 올리기"}</strong>
                    {imageCount === 0 && <small>PNG/JPEG/WebP · 드래그 또는 클릭</small>}
                  </span>
                  {imageCount > 0 && <Badge tone="lavender">{imageCount}장</Badge>}
                </button>
                <label className="field">공통 추가 지시 (선택)
                  <textarea
                    rows={3}
                    disabled={running}
                    placeholder="올린 이미지에 공통으로 적용할 연출 방향이나 구도를 적으세요 (선택)"
                    value={promptDraft}
                    onChange={event => setPromptDraft(event.target.value)}
                    onBlur={() => {
                      if (!running && promptDraft !== session.user_prompt) {
                        void studio.saveUserPrompt(promptDraft);
                      }
                    }}
                  />
                </label>
                {staleDirectiveCount > 0 && (
                  <p className="emotion-studio-directive-hint" role="status">
                    공통 지시 미반영 슬롯 {staleDirectiveCount}개 · 실행 시 초안부터 다시 적용됩니다
                  </p>
                )}
                <div className="emotion-studio-util-row">
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={studio.busy}
                    onClick={() => { setNewSlotName(""); setNewSlotLabel(""); setNewSlotIntent(""); setAddSlotOpen(true); }}
                  >
                    <Plus size={13} />빈 슬롯 추가
                  </button>
                </div>
              </>
            )}
            <p className="emotion-studio-scope-note">표정·구도만 생성 · 외모·복장·화풍·배경 자동 차단</p>
          </section>

          <section className="emotion-studio-step" aria-labelledby="emotion-step-run">
            <h2 id="emotion-step-run" className="emotion-studio-step-title">
              <span>3. 실행 및 저장</span>
            </h2>
            {running ? (
              <div className="emotion-studio-progress" role="status">
                <div className="emotion-studio-progress-meta">
                  <LoaderCircle size={15} className="emotion-studio-spin" aria-hidden="true" />
                  <strong>{session.run_state.stage || "실행 중…"}</strong>
                </div>
                {session.run_state.total > 0 && (
                  <div className="emotion-studio-progress-count">
                    <Badge tone="rose">{session.run_state.completed} / {session.run_state.total}</Badge>
                  </div>
                )}
                <div className="emotion-studio-progress-actions">
                  <button type="button" className="button secondary small" onClick={onOpenQueue}>작업 큐 보기</button>
                  <button type="button" className="button danger small" disabled={studio.cancelling || session.run_state.cancel_requested} onClick={() => void studio.cancelRun()}><Square size={12} />중지</button>
                </div>
              </div>
            ) : (
              <>
                {items.length === 0 ? (
                  isPromptMode ? (
                    <>
                      <button
                        type="button"
                        className="button primary emotion-studio-full-btn"
                        disabled={locked || !canPlanFromPrompt || missingTarget}
                        onClick={() => {
                          const req = planRequestDraft;
                          void studio.runGenerationAction("run_pipeline", undefined, promptDraft, { planRequest: req, appendFromText: true }).then(res => {
                            if (res) clearSubmittedPlan(req);
                          });
                        }}
                      >
                        <Play size={14} />목록 만들고 바로 생성·검수
                      </button>
                      <button
                        type="button"
                        className="button secondary emotion-studio-full-btn"
                        disabled={locked || !canPlanFromPrompt}
                        onClick={() => {
                          const req = planRequestDraft;
                          void studio.runDraft({ appendFromText: true, planRequest: req, userPrompt: promptDraft }).then(res => {
                            if (res) clearSubmittedPlan(req);
                          });
                        }}
                      >
                        <Sparkles size={14} />목록만 먼저 만들기
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      className="button primary emotion-studio-full-btn"
                      disabled={locked}
                      onClick={() => fileInputRef.current?.click()}
                    >
                      <ImagePlus size={14} />원본 이미지 올리고 시작
                    </button>
                  )
                ) : (
                  <>
                    <button
                      type="button"
                      className="button primary emotion-studio-full-btn"
                      disabled={locked || missingTarget}
                      onClick={() => void studio.runGenerationAction("run_pipeline", selectedIds.length ? selectedIds : undefined, promptDraft)}
                    >
                      <Play size={14} />{selectedIds.length ? `선택 ${selectedIds.length}개 실행` : (isPromptMode ? "전체 실행 (생성 → 검수)" : "전체 실행 (초안 → 생성 → 검수)")}
                    </button>
                    <div className="emotion-studio-secondary-row">
                      {isPromptMode && planRequestDraft.trim() && (
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={locked || missingTarget}
                          onClick={() => {
                            const req = planRequestDraft;
                            void studio.runGenerationAction("run_pipeline", undefined, promptDraft, { planRequest: req, appendFromText: true }).then(res => {
                              if (res) clearSubmittedPlan(req);
                            });
                          }}
                        >
                          <Plus size={13} />추가 후 바로 생성
                        </button>
                      )}
                      {(!isPromptMode || staleDirectiveCount > 0 || items.some(it => !it.text.trim() && !it.tags.length)) && (
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={locked}
                          onClick={() => void redraftSlots()}
                        >
                          <Sparkles size={13} />{staleDirectiveCount > 0 ? "초안 다시 작성" : "초안만 작성"}
                        </button>
                      )}
                      {rejectedCount > 0 && (
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={locked || missingTarget}
                          onClick={() => void studio.runGenerationAction("generate", items.filter(i => i.approval === "rejected").map(i => i.id))}
                        >
                          <RefreshCw size={13} />보류 {rejectedCount}개 재생성
                        </button>
                      )}
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={locked || !items.length}
                        onClick={() => openResetModal(null)}
                      >
                        <RotateCcw size={13} />초기화
                      </button>
                    </div>
                  </>
                )}
                {session.run_state?.error && (
                  <p className="emotion-studio-run-error" role="alert">{session.run_state.error}</p>
                )}
                {session.last_assistant_message && (
                  <p className="emotion-studio-assistant-note">{session.last_assistant_message}</p>
                )}
              </>
            )}

            {pendingMessages.length > 0 && (
              <div className="emotion-studio-pending-summary" role="status">
                <span>대기 요청 <strong>{pendingMessages.length}</strong>개{pausedMessageCount > 0 ? ` · 일시 중지 ${pausedMessageCount}개` : ""}</span>
                {pausedMessageCount > 0 && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={studio.busy || missingTarget}
                    onClick={() => void studio.resumePending(promptDraft)}
                  >
                    <Play size={12} />대기 요청 계속 반영
                  </button>
                )}
              </div>
            )}

            <div className="emotion-studio-save-footer">
              <div className="emotion-studio-save-summary">
                <span>승인 <strong>{approvedCount}</strong> / {items.length}</span>
                {session.group_name && <Badge tone="rose">{session.group_name}</Badge>}
              </div>
              <button
                type="button"
                className="button secondary emotion-studio-full-btn"
                disabled={studio.busy || !items.length}
                onClick={openCommitModal}
              >
                <Save size={14} />프리셋 그룹으로 저장
              </button>
            </div>
          </section>
        </aside>

        <section
          ref={stageRef}
          className={`emotion-studio-stage-col${dragging ? " is-dragging" : ""}`}
          aria-label="감정 슬롯 결과 및 비교"
          onDragOver={event => { event.preventDefault(); if (!studio.busy) setDragging(true); }}
          onDragLeave={event => {
            if (event.currentTarget === event.target) setDragging(false);
          }}
          onDrop={handleDrop}
        >
          <div className="emotion-studio-stage-head">
            {view === "board" ? (
              <div className="emotion-studio-filters" role="group" aria-label="슬롯 필터">
                <button type="button" className={`button small ${filter === "all" ? "primary" : "secondary"}`} aria-pressed={filter === "all"} onClick={() => setFilter("all")}>전체 {items.length}</button>
                <button type="button" className={`button small ${filter === "approved" ? "primary" : "secondary"}`} aria-pressed={filter === "approved"} onClick={() => setFilter("approved")}>승인 {approvedCount}</button>
                <button type="button" className={`button small ${filter === "rejected" ? "primary" : "secondary"}`} aria-pressed={filter === "rejected"} onClick={() => setFilter("rejected")}>보류 {rejectedCount}</button>
                <button type="button" className={`button small ${filter === "pending" ? "primary" : "secondary"}`} aria-pressed={filter === "pending"} onClick={() => setFilter("pending")}>미검수 {pendingCount}</button>
                {(dirtyCount > 0 || filter === "dirty") && (
                  <button type="button" className={`button small ${filter === "dirty" ? "primary" : "secondary"}`} aria-pressed={filter === "dirty"} onClick={() => setFilter("dirty")}>수정됨 {dirtyCount}</button>
                )}
              </div>
            ) : (
              <div className="emotion-studio-compare-nav">
                <button type="button" className="button secondary small" onClick={() => changeView("board")}><ArrowLeft size={13} />보드</button>
                {activeItem && <>
                  <button type="button" className="icon-button" aria-label="이전 슬롯" disabled={activeIndex <= 0} onClick={() => setActiveItemId(filteredItems[activeIndex - 1].id)}><ChevronLeft size={15} /></button>
                  <strong title={activeItem.name}>{activeDisplayName}</strong>
                  <Badge tone="neutral">{activeIndex + 1}/{filteredItems.length}</Badge>
                  <button type="button" className="icon-button" aria-label="다음 슬롯" disabled={activeIndex < 0 || activeIndex >= filteredItems.length - 1} onClick={() => setActiveItemId(filteredItems[activeIndex + 1].id)}><ChevronRight size={15} /></button>
                </>}
                {filter !== "all" && (
                  <button type="button" className="button secondary small" onClick={() => setFilter("all")}>필터 해제</button>
                )}
              </div>
            )}

            <div className="emotion-studio-stage-controls">
              {view === "board" && items.length > 0 && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={!selectableFilteredIds.length}
                  onClick={() => setSelectedIds(allFilteredSelected ? [] : selectableFilteredIds)}
                >
                  {allFilteredSelected ? "선택 해제" : "전체 선택"}
                </button>
              )}
              {view === "compare" && activeItem && <>
                <button type="button" className={`button small ${activeItem.approval === "rejected" ? "danger" : "secondary"}`} disabled={activeItemLocked} onClick={() => void studio.setApproval([activeItem.id], "rejected")}><X size={13} />재생성 필요 (X)</button>
                <button type="button" className={`button small ${activeItem.approval === "approved" ? "primary" : "secondary"}`} disabled={activeItemLocked} onClick={() => void studio.setApproval([activeItem.id], "approved")}><Check size={13} />통과 (O)</button>
              </>}
              {items.length > 0 && (
                <button
                  type="button"
                  className={`button secondary small emotion-studio-checker-toggle${darkChecker ? " is-active" : ""}`}
                  aria-pressed={darkChecker}
                  title="투명 배경 확인용 격자 색상 전환"
                  onClick={() => setDarkChecker(prev => !prev)}
                >
                  <Contrast size={13} aria-hidden="true" />{darkChecker ? "어두운 격자" : "밝은 격자"}
                </button>
              )}
              {view === "board" && items.length > 0 && (
                <SettingsTabs
                  label="카드 크기"
                  values={{ compact: "보통", large: "크게", xlarge: "특대" }}
                  value={cardSize}
                  onChange={next => setCardSize(next as "compact" | "large" | "xlarge")}
                />
              )}
              <SettingsTabs
                label="검수 보기 방식"
                values={{ board: "보드", compare: compareViewLabel }}
                value={view}
                onChange={next => changeView(next as "board" | "compare")}
              />
            </div>
          </div>

          {view === "board" && pendingCardEdits.length >= 2 && (
            <div className="emotion-studio-batch-request-bar" role="region" aria-label="작성한 수정 요청 일괄 반영">
              <strong>작성한 수정 요청 {pendingCardEdits.length}개</strong>
              <div className="asset-actions">
                <button type="button" className="button secondary small" onClick={() => setCardInstructions({})}>입력 비우기</button>
                <button
                  type="button"
                  className="button primary small"
                  disabled={batchEditBlocked}
                  title="작성한 카드별 수정 요청을 순서대로/병렬로 AI 수정·재생성·검수합니다"
                  onClick={() => void submitBatchCardInstructions()}
                >
                  <WandSparkles size={13} />요청 {pendingCardEdits.length}개 일괄 반영
                </button>
              </div>
            </div>
          )}

          {view === "board" && selectedIds.length > 0 && (
            <div className="emotion-studio-selection-bar" role="region" aria-label="선택 항목 일괄 작업">
              <strong>{selectedIds.length}개 선택됨</strong>
              <div className="asset-actions">
                <button type="button" className="button secondary small" onClick={() => setSelectedIds([])}>해제</button>
                <button type="button" className="button secondary small" disabled={locked || missingTarget} onClick={() => void studio.runGenerationAction("generate", selectedIds)}><RefreshCw size={12} />선택 재생성</button>
                <button type="button" className="button secondary small" disabled={locked} onClick={() => void studio.runGenerationAction("inspect", selectedIds, promptDraft)}><Sparkles size={12} />선택 AI 검수</button>
                <button type="button" className="button secondary small" disabled={!selectedUnlockedIds.length} onClick={() => void studio.setApproval(selectedUnlockedIds, "approved")}><Check size={12} />선택 승인</button>
                <button type="button" className="button secondary small" disabled={!selectedUnlockedIds.length} onClick={() => void studio.setApproval(selectedUnlockedIds, "rejected")}><X size={12} />선택 보류</button>
                <button type="button" className="button secondary small" disabled={locked} onClick={() => openResetModal(selectedIds)}><RotateCcw size={12} />선택 초기화</button>
              </div>
            </div>
          )}

          {view === "board" && session.common_name_prefix && (
            <p className="emotion-studio-prefix-note">공통 접두어 생략: <span>{session.common_name_prefix}</span></p>
          )}

          <div className="emotion-studio-stage-body">
            {!items.length ? (
              <Empty title="등록된 감정 슬롯이 없습니다">
                {isPromptMode ? (
                  <span>왼쪽 <strong>2. 말로 감정 기획</strong>에 예: ‘남자 감정 프리셋 20종 만들어줘’를 적거나, <strong>이미지 추가 (이름 리스트만)</strong>로 파일명 목록을 올려 시작해 보세요.</span>
                ) : (
                  <span>왼쪽 <strong>2. 원본 이미지 & 추가 지시</strong>에서 원본 감정 이미지를 올려 시작하세요.</span>
                )}
              </Empty>
            ) : view === "board" ? (
              filteredItems.length === 0 ? (
                <Empty title="필터 조건에 맞는 슬롯이 없습니다">
                  <button type="button" className="button secondary small" onClick={() => setFilter("all")}>전체 보기</button>
                </Empty>
              ) : (
                <div className={`emotion-studio-grid is-size-${cardSize}${isPromptMode ? "" : " is-reference-mode"}${selectedIds.length > 0 ? " has-selection" : ""}`}>
                  {filteredItems.map(item => {
                    const hist = activeHistoryOf(item);
                    const checked = selectedIds.includes(item.id);
                    const itemLocked = isItemLocked(item);
                    const promptPreview = session.model_family === "moss"
                      ? item.text
                      : [...item.tags, item.text.trim()].filter(Boolean).join(", ");
                    const statusPill = cardStatusPill(item);
                    const shortLabel = item.emotion_name;
                    const cardDraft = cardInstructions[item.id] || "";
                    const scoreTone = item.ai_review
                      ? (item.ai_review.score >= 8 ? "is-high" : item.ai_review.score >= 6 ? "is-mid" : "is-low")
                      : "";
                    const reviewHeadline = item.ai_review
                      ? (item.ai_review.issues?.[0] || item.ai_review.summary)
                      : "";
                    const reviewTitle = item.ai_review
                      ? [item.ai_review.summary, ...(item.ai_review.issues || []).map(issue => `• ${issue}`)].filter(Boolean).join("\n")
                      : "";
                    return (
                      <article key={item.id} className={`emotion-studio-card${checked ? " is-selected" : ""}`}>
                        {isPromptMode ? (
                          <div className={`emotion-studio-single-frame${!hist ? " is-planned" : ""}`}>
                            <label className="emotion-studio-card-check">
                              <input
                                type="checkbox"
                                aria-label={`${shortLabel} 선택`}
                                checked={checked}
                                disabled={itemLocked}
                                onChange={event => setSelectedIds(prev => event.target.checked ? [...prev, item.id] : prev.filter(id => id !== item.id))}
                              />
                            </label>
                            {statusPill && (
                              <span className={`emotion-studio-card-status is-${statusPill.tone}`}>{statusPill.label}</span>
                            )}
                            {hist ? (
                              <button
                                type="button"
                                className="emotion-studio-image-trigger"
                                aria-label={`${shortLabel} 생성 이미지 확대`}
                                title="클릭하여 이미지 확대"
                                onClick={() => openZoomImage(hist.image_url, `${shortLabel} · 생성본`)}
                              >
                                <img src={hist.image_url} alt={`${shortLabel} 생성`} loading="lazy" />
                              </button>
                            ) : (
                              <div className="emotion-studio-planned-body">
                                <span className="emotion-studio-planned-tag">기획됨 · 미생성</span>
                                <p>{item.intent || promptPreview || "프롬프트 작성 대기 중"}</p>
                              </div>
                            )}
                          </div>
                        ) : (
                          <div className="emotion-studio-mini-pair">
                            <label className="emotion-studio-card-check">
                              <input
                                type="checkbox"
                                aria-label={`${shortLabel} 선택`}
                                checked={checked}
                                disabled={itemLocked}
                                onChange={event => setSelectedIds(prev => event.target.checked ? [...prev, item.id] : prev.filter(id => id !== item.id))}
                              />
                            </label>
                            {statusPill && (
                              <span className={`emotion-studio-card-status is-${statusPill.tone}`}>{statusPill.label}</span>
                            )}
                            <div className="emotion-studio-mini-frame">
                              {item.original_image ? (
                                <button
                                  type="button"
                                  className="emotion-studio-image-trigger"
                                  aria-label={`${shortLabel} 원본 이미지 확대`}
                                  title="클릭하여 원본 이미지 확대"
                                  onClick={() => openZoomImage(item.original_image!.url, `${shortLabel} · 원본`)}
                                >
                                  <img src={item.original_image.url} alt={`${shortLabel} 원본`} loading="lazy" />
                                </button>
                              ) : <span>텍스트</span>}
                              <span className="emotion-studio-mini-tag">원본</span>
                            </div>
                            <div className="emotion-studio-mini-frame">
                              {hist ? (
                                <button
                                  type="button"
                                  className="emotion-studio-image-trigger"
                                  aria-label={`${shortLabel} 생성 이미지 확대`}
                                  title="클릭하여 생성 이미지 확대"
                                  onClick={() => openZoomImage(hist.image_url, `${shortLabel} · 생성본`)}
                                >
                                  <img src={hist.image_url} alt={`${shortLabel} 생성`} loading="lazy" />
                                </button>
                              ) : <span className="emotion-studio-mini-empty">미생성</span>}
                              <span className="emotion-studio-mini-tag">생성</span>
                            </div>
                          </div>
                        )}

                        <div className="emotion-studio-card-footer">
                          <div className="emotion-studio-card-label-group">
                            <div className="emotion-studio-card-title">
                              <button
                                type="button"
                                className="emotion-studio-card-name"
                                title={`${item.name} · ${compareViewLabel}`}
                                onClick={() => openCompareView(item.id)}
                              >
                                {shortLabel}
                              </button>
                              {item.custom_label && item.custom_label !== shortLabel && (
                                <span title={item.custom_label}>{item.custom_label}</span>
                              )}
                            </div>
                            {item.ai_review && (
                              <span className={`emotion-studio-score ${scoreTone}`}>{item.ai_review.score}/10</span>
                            )}
                            {hist && <span className="emotion-studio-round-tag">{hist.round + 1}차</span>}
                            {item.prompt_dirty && <span className="emotion-studio-dirty-dot" title="수정됨 · 미재생성" aria-label="수정됨 · 미재생성" />}
                          </div>
                          <div className="emotion-studio-card-icons">
                            <button
                              type="button"
                              className="emotion-studio-card-action"
                              aria-label={`${shortLabel} ${hist ? "재생성" : "생성"}`}
                              title="현재 프롬프트 그대로 새 이미지 1장 생성"
                              disabled={!promptPreview.trim() || isRegenerateBlocked(item)}
                              onClick={() => void studio.regenerateItem(item.id, promptDraft)}
                            >
                              <RefreshCw size={12} aria-hidden="true" />{hist ? "재생성" : "생성"}
                            </button>
                            <button
                              type="button"
                              className={`emotion-studio-card-action is-approve${item.approval === "approved" ? " is-active" : ""}`}
                              aria-label={`${shortLabel} 승인`}
                              aria-pressed={item.approval === "approved"}
                              title="승인"
                              disabled={itemLocked}
                              onClick={() => void studio.setApproval([item.id], item.approval === "approved" ? "pending" : "approved")}
                            >
                              승인
                            </button>
                            <button
                              type="button"
                              className={`emotion-studio-card-action is-reject${item.approval === "rejected" ? " is-active" : ""}`}
                              aria-label={`${shortLabel} 보류`}
                              aria-pressed={item.approval === "rejected"}
                              title="보류"
                              disabled={itemLocked}
                              onClick={() => void studio.setApproval([item.id], item.approval === "rejected" ? "pending" : "rejected")}
                            >
                              보류
                            </button>
                            <button
                              type="button"
                              className="emotion-studio-card-action"
                              aria-label={`${shortLabel} ${compareViewLabel}로 이동`}
                              title={compareViewLabel}
                              onClick={() => openCompareView(item.id)}
                            >
                              {compareShortLabel}
                            </button>
                            <button
                              type="button"
                              className="emotion-studio-ghost-icon is-danger"
                              aria-label={`${shortLabel} 삭제`}
                              title="삭제"
                              disabled={itemLocked}
                              onClick={() => {
                                if (window.confirm(`슬롯 ‘${shortLabel}’을(를) 삭제할까요?`)) void studio.deleteItem(item.id);
                              }}
                            >
                              <Trash2 size={13} />
                            </button>
                          </div>
                        </div>

                        {item.user_notes && item.user_notes.length > 0 && (
                          <div className="emotion-studio-card-notes" role="group" aria-label={`${shortLabel} 적용 중인 지시`}>
                            {item.user_notes.map((note, idx) => (
                              <span key={`${item.id}-card-note-${idx}`} className="emotion-studio-note-chip" title={note}>
                                <span>{note}</span>
                                <button
                                  type="button"
                                  className="emotion-studio-note-remove"
                                  aria-label={`슬롯 지시 삭제: ${note}`}
                                  disabled={itemLocked}
                                  onClick={() => {
                                    const nextNotes = (item.user_notes || []).filter((_, i) => i !== idx);
                                    void studio.updateItem(item.id, { user_notes: nextNotes });
                                  }}
                                >
                                  <X size={11} />
                                </button>
                              </span>
                            ))}
                          </div>
                        )}

                        {item.error ? (
                          <p className="emotion-studio-warning">{item.error}</p>
                        ) : item.ai_review ? (
                          <div className="emotion-studio-card-review">
                            <p title={reviewTitle}>{reviewHeadline}</p>
                            {item.ai_review.verdict === "refine" && !missingTarget && (
                              <button
                                type="button"
                                className="button secondary small emotion-studio-card-retry"
                                disabled={isRetryBlocked(item)}
                                title="AI 지적 사항을 반영해 재보정·재생성·검수합니다"
                                onClick={() => retryReviewIssues(item)}
                              >
                                <RefreshCw size={12} />재보정
                              </button>
                            )}
                          </div>
                        ) : item.tag_warnings.length > 0 ? (
                          <p className="emotion-studio-warning">{item.tag_warnings[0]}</p>
                        ) : null}

                        <PendingMessages
                          messages={pendingMessages.filter(message => message.item_id === item.id)}
                          label={shortLabel}
                          className="emotion-studio-card-notes"
                          disabled={studio.isItemBusy(item.id)}
                          onCancel={message => void studio.cancelPendingMessage(message)}
                        />

                        <div className="emotion-studio-card-request">
                          <input
                            type="text"
                            aria-label={`${shortLabel} 수정 요청`}
                            placeholder="수정 요청 바로 입력 (Enter로 반영)"
                            value={cardDraft}
                            onChange={event => setCardInstruction(item.id, event.target.value)}
                            onKeyDown={event => {
                              if (event.key === "Enter" && cardDraft.trim() && !isEditBlocked(item.id)) {
                                event.preventDefault();
                                void submitCardInstruction(item);
                              }
                            }}
                          />
                          <button
                            type="button"
                            className="button primary small emotion-studio-card-send"
                            disabled={isEditBlocked(item.id) || !cardDraft.trim()}
                            title="요청 반영 → AI 수정·재생성·검수"
                            onClick={() => void submitCardInstruction(item)}
                          >
                            <WandSparkles size={13} />반영
                          </button>
                        </div>
                      </article>
                    );
                  })}
                </div>
              )
            ) : !activeItem ? (
              <Empty title="필터 조건에 맞는 슬롯이 없습니다">
                <button type="button" className="button secondary small" onClick={() => changeView("board")}>보드로 돌아가기</button>
              </Empty>
            ) : (
              <div className="emotion-studio-compare">
                <div className={`emotion-studio-compare-grid${isPromptMode && !showBaselineCompare ? " is-single" : ""}`}>
                  {(!isPromptMode || showBaselineCompare) && (
                    <div className="emotion-studio-pane">
                      <div className="emotion-studio-pane-head">
                        <strong>{!isPromptMode && activeItem.original_image ? "원본 감정 이미지" : "비교 기준 이미지"}</strong>
                        <div className="emotion-studio-pane-actions">
                          {(isPromptMode || !activeItem.original_image) && baselineCandidates.length > 0 && (
                            <select aria-label="기준 이미지 선택" value={fallbackBaseline?.id || ""} onChange={event => setBaselineItemId(event.target.value)}>
                              {baselineCandidates.map(cand => <option key={cand.id} value={cand.id}>{cand.emotion_name}</option>)}
                            </select>
                          )}
                          {leftStageImageUrl && (
                            <button type="button" className="icon-button" aria-label="원본 크게 보기" onClick={() => openZoomImage(leftStageImageUrl, leftStageZoomTitle)}><ZoomIn size={15} /></button>
                          )}
                        </div>
                      </div>
                      <div className="emotion-studio-stage">
                        {leftStageImageUrl ? (
                          <button
                            type="button"
                            className="emotion-studio-stage-trigger"
                            aria-label={`${leftStageImageAlt} 확대`}
                            title="클릭하여 이미지 확대"
                            onClick={() => openZoomImage(leftStageImageUrl, leftStageZoomTitle)}
                          >
                            <img src={leftStageImageUrl} alt={leftStageImageAlt} />
                          </button>
                        ) : (
                          <span>비교할 기준 생성 이미지가 아직 없습니다.</span>
                        )}
                      </div>
                    </div>
                  )}

                  <div className="emotion-studio-pane">
                    <div className="emotion-studio-pane-head">
                      <strong>생성된 테스트 에셋 {activeHistory ? `(${activeHistory.round + 1}차)` : ""}</strong>
                      <div className="emotion-studio-pane-actions">
                        {isPromptMode && (
                          <button
                            type="button"
                            className={`button secondary small${showBaselineCompare ? " emotion-studio-checker-toggle is-active" : ""}`}
                            aria-pressed={showBaselineCompare}
                            disabled={baselineCandidates.length === 0 && !showBaselineCompare}
                            title="승인/생성된 다른 슬롯과 나란히 비교"
                            onClick={() => setShowBaselineCompare(prev => !prev)}
                          >
                            기준 비교
                          </button>
                        )}
                        {activeItem.prompt_dirty && <Badge tone="rose">수정됨</Badge>}
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={!(session.model_family === "moss" ? slotValue("text").trim() : (slotValue("tags").trim() || slotValue("text").trim())) || isRegenerateBlocked(activeItem)}
                          title={slotDirty ? "편집한 내용을 저장하고 새 이미지 1장 생성" : "현재 프롬프트 그대로 새 이미지 1장 생성"}
                          onClick={() => void regenerateActiveItem(activeItem)}
                        >
                          <RefreshCw size={13} />{activeHistory ? "재생성" : "생성"}
                        </button>
                        {activeHistory && <button type="button" className="icon-button" aria-label="생성 이미지 크게 보기" onClick={() => openZoomImage(activeHistory.image_url, `${activeDisplayName} · 생성본`)}><ZoomIn size={15} /></button>}
                      </div>
                    </div>
                    <div className="emotion-studio-stage">
                      {activeHistory ? (
                        <button
                          type="button"
                          className="emotion-studio-stage-trigger"
                          aria-label={`${activeDisplayName} 생성 이미지 확대`}
                          title="클릭하여 이미지 확대"
                          onClick={() => openZoomImage(activeHistory.image_url, `${activeDisplayName} · 생성본`)}
                        >
                          <img src={activeHistory.image_url} alt={`${activeDisplayName} 생성`} />
                        </button>
                      ) : <span>아직 생성된 테스트 이미지가 없습니다.</span>}
                    </div>
                    {activeItem.history.length > 0 && (
                      <div className="emotion-studio-history-strip" aria-label="이전 테스트 생성 이력">
                        {activeItem.history.map((hist, idx) => (
                          <button
                            type="button"
                            key={hist.id}
                            disabled={activeItemLocked}
                            title={activeItemLocked ? "현재 이 슬롯이 생성·검수 중입니다" : `${idx + 1}차 생성본으로 복원`}
                            className={`emotion-studio-history-thumb${hist.id === activeHistory?.id ? " is-active" : ""}`}
                            onClick={() => void restoreActiveItemHistory(hist.id)}
                          >
                            <img src={hist.image_url} alt={`테스트 ${idx + 1}`} />
                            <span>{idx + 1}차{hist.ai_review ? ` · ${hist.ai_review.score}` : ""}</span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                <div className="emotion-studio-review-panel">
                  {isPromptMode && activeItem.intent && (
                    <div className="emotion-studio-intent-banner">
                      <strong>목표 의도</strong>
                      <span>{activeItem.intent}</span>
                    </div>
                  )}
                  {activeItem.ai_review && (
                    <div className="emotion-studio-ai-summary">
                      <Badge tone={activeItem.ai_review.verdict === "pass" ? "green" : "rose"}>
                        AI {activeItem.ai_review.verdict === "pass" ? "통과" : "보정 필요"} ({activeItem.ai_review.score}/10)
                      </Badge>
                      {activeItem.ai_review.anatomy_ok === false && (
                        <Badge tone="rose">신체/구도 이상</Badge>
                      )}
                      {activeItem.ai_review.user_instruction_satisfied === false && (
                        <Badge tone="rose">지시 미반영</Badge>
                      )}
                      {activeItem.ai_review.verdict === "refine" && !missingTarget && (
                        <button
                          type="button"
                          className="button secondary small emotion-studio-retry-btn"
                          disabled={isRetryBlocked(activeItem)}
                          title="지적 사항을 반영해 재생성하고, 반영 여부를 비전 검수로 재확인합니다"
                          onClick={() => retryReviewIssues(activeItem)}
                        >
                          <RefreshCw size={12} />지적 반영 재시도
                        </button>
                      )}
                      <span>{activeItem.ai_review.summary}</span>
                      {activeItem.ai_review.issues?.length ? (
                        <small>지적: {activeItem.ai_review.issues.join(" · ")}</small>
                      ) : null}
                    </div>
                  )}
                  {activeItem.error && <div className="emotion-studio-warning">{activeItem.error}</div>}
                  {activeItem.tag_warnings.length > 0 && (
                    <div className="emotion-studio-warning">{activeItem.tag_warnings.join(" / ")}</div>
                  )}

                  <div className="emotion-studio-ai-edit">
                    <input
                      aria-label="AI 1줄 수정 지시"
                      placeholder="AI 1줄 수정 지시 (예: 눈을 더 가늘게 뜨고 입꼬리를 비웃듯 올려줘)"
                      value={activeAiInstruction}
                      onChange={event => setCardInstruction(activeItem.id, event.target.value)}
                      onKeyDown={event => {
                        if (event.key === "Enter" && activeAiInstruction.trim() && !isEditBlocked(activeItem.id)) {
                          event.preventDefault();
                          void submitCardInstruction(activeItem);
                        }
                      }}
                    />
                    <button
                      type="button"
                      className="button primary small"
                      disabled={isEditBlocked(activeItem.id) || !activeAiInstruction.trim()}
                      title="수정 지시 반영 → 이미지 생성 → AI 비전 확인 → 미반영 시 전략을 바꿔 자동 재시도"
                      onClick={() => void submitCardInstruction(activeItem)}
                    >
                      <WandSparkles size={13} />AI 수정 후 재생성
                    </button>
                  </div>

                  <PendingMessages
                    messages={pendingMessages.filter(message => message.item_id === activeItem.id)}
                    label={activeDisplayName}
                    className="emotion-studio-user-notes"
                    disabled={studio.isItemBusy(activeItem.id)}
                    onCancel={message => void studio.cancelPendingMessage(message)}
                  />

                  {activeItem.user_notes && activeItem.user_notes.length > 0 && (
                    <div className="emotion-studio-user-notes" role="group" aria-label="적용 중인 슬롯 지시">
                      <span className="emotion-studio-user-notes-label">적용 중인 슬롯 지시</span>
                      {activeItem.user_notes.map((note, idx) => (
                        <span key={`${activeItem.id}-note-${idx}`} className="emotion-studio-note-chip">
                          <span>{note}</span>
                          <button
                            type="button"
                            className="emotion-studio-note-remove"
                            aria-label={`슬롯 지시 삭제: ${note}`}
                            disabled={activeItemLocked}
                            onClick={() => {
                              const nextNotes = (activeItem.user_notes || []).filter((_, i) => i !== idx);
                              void studio.updateItem(activeItem.id, { user_notes: nextNotes });
                            }}
                          >
                            <X size={11} />
                          </button>
                        </span>
                      ))}
                    </div>
                  )}

                  {session.model_family === "moss" ? (
                    <label className="field">표정·구도 프롬프트 (MOSS · 영어 자연어)
                      <textarea rows={3} disabled={activeItemLocked} value={slotValue("text")} onChange={event => editSlotField("text", event.target.value)} />
                    </label>
                  ) : (
                    <>
                      <TagTextarea
                        key={`${activeItem.id}:tags`}
                        label="표정·구도 태그 (Anima · Danbooru 태그)"
                        value={slotValue("tags")}
                        onChange={value => editSlotField("tags", value)}
                        disabled={activeItemLocked}
                        enabled
                        rows={2}
                      />
                      <label className="field">보조 자연어 묘사 (Anima · 영어 자연어)
                        <textarea
                          rows={2}
                          placeholder="구도·팔 연결·표정·상호작용을 보강하는 짧은 영어 문장 (태그와 함께 전달)"
                          disabled={activeItemLocked}
                          value={slotValue("text")}
                          onChange={event => editSlotField("text", event.target.value)}
                        />
                      </label>
                    </>
                  )}

                  <div className="asset-actions">
                    <button type="button" className="button secondary small" disabled={activeItemLocked || !slotDirty} onClick={() => void saveSlotEdits(activeItem)}><Save size={13} />편집 저장</button>
                    <button type="button" className="button secondary small" disabled={locked || !activeHistory} onClick={() => void studio.runGenerationAction("inspect", [activeItem.id], promptDraft)}><Sparkles size={13} />AI 재검수</button>
                  </div>

                  <details className="emotion-studio-meta-details">
                    <summary>슬롯 상세 편집 (프리셋 이름 · 표시명 · 구도 · 의도)</summary>
                    <div className="emotion-studio-meta-grid">
                      <label className="field">프리셋 이름
                        <input value={slotValue("name")} disabled={activeItemLocked} onChange={event => editSlotField("name", event.target.value)} />
                        <small>현재 저장 이름: <strong>{activeDisplayName}</strong></small>
                      </label>
                      <label className="field">감정 표시명
                        <input value={slotValue("label")} disabled={activeItemLocked} onChange={event => editSlotField("label", event.target.value)} />
                      </label>
                      <label className="field">구도 (Framing)
                        <input placeholder="예: upper body, close-up" value={slotValue("framing")} disabled={activeItemLocked} onChange={event => editSlotField("framing", event.target.value)} />
                      </label>
                      <label className="field">의도 메모
                        <input value={slotValue("intent")} disabled={activeItemLocked} onChange={event => editSlotField("intent", event.target.value)} />
                      </label>
                    </div>
                  </details>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    )}

    {createOpen && <Modal title="새 작업실 만들기" backgroundable={false} closeDisabled={studio.busy} onClose={() => setCreateOpen(false)}>
      <form
        className="asset-form"
        onSubmit={event => {
          event.preventDefault();
          if (createStep === 1) {
            if (newSessionName.trim()) setCreateStep(2);
            return;
          }
          void handleCreateSession();
        }}
      >
        <div className="emotion-studio-wizard-steps" aria-label="작업실 생성 단계">
          <span className={`emotion-studio-wizard-step${createStep === 1 ? " is-active" : " is-done"}`}>1. 기본 정보</span>
          <span className={`emotion-studio-wizard-step${createStep === 2 ? " is-active" : ""}`}>2. 모드 선택</span>
        </div>

        {createStep === 1 ? (
          <>
            <label className="field">작업실 이름
              <input
                autoFocus
                required
                maxLength={80}
                placeholder="예: 남자 기본 감정 20종 또는 beyond despair"
                value={newSessionName}
                onChange={event => {
                  const next = event.target.value;
                  setNewSessionName(next);
                  if (!newSessionGroupTouched) setNewSessionGroup(next);
                }}
              />
            </label>
            <label className="field">저장할 프리셋 그룹명
              <input
                maxLength={60}
                placeholder="비워두면 작업실 이름과 동일하게 저장"
                value={newSessionGroup}
                onChange={event => {
                  setNewSessionGroupTouched(true);
                  setNewSessionGroup(event.target.value);
                }}
              />
            </label>
            <div className="asset-actions">
              <button type="button" className="button secondary" disabled={studio.busy} onClick={() => setCreateOpen(false)}>취소</button>
              <button type="submit" className="button primary" disabled={studio.busy || !newSessionName.trim()}>다음</button>
            </div>
          </>
        ) : (
          <>
            <div className="emotion-studio-wizard-summary">
              <span>작업실: <strong>{newSessionName.trim()}</strong></span>
              <span>프리셋 그룹: <strong>{newSessionGroup.trim() || newSessionName.trim()}</strong></span>
            </div>
            <div className="emotion-studio-radio-group" role="radiogroup" aria-label="작업실 모드">
              <label className="emotion-studio-radio-option">
                <input
                  type="radio"
                  name="emotion-new-mode"
                  value="reference"
                  checked={newSessionMode === "reference"}
                  onChange={() => setNewSessionMode("reference")}
                />
                <span>
                  <strong>이미지 참조</strong>
                  <small>원본 감정 이미지 그룹을 올려 표정·포즈·구도를 재현하고 비교</small>
                </span>
              </label>
              <label className="emotion-studio-radio-option">
                <input
                  type="radio"
                  name="emotion-new-mode"
                  value="prompt"
                  checked={newSessionMode === "prompt"}
                  onChange={() => setNewSessionMode("prompt")}
                />
                <span>
                  <strong>말로 만들기</strong>
                  <small>예: “남자 감정 프리셋 20종 만들어줘”처럼 말로 세트를 기획하고 생성</small>
                </span>
              </label>
            </div>
            <div className="asset-actions">
              <button type="button" className="button secondary" disabled={studio.busy} onClick={() => setCreateStep(1)}>이전</button>
              <button type="submit" className="button primary" disabled={studio.busy || !newSessionName.trim()}>만들기</button>
            </div>
          </>
        )}
      </form>
    </Modal>}

    {addSlotOpen && <Modal title="빈 감정 슬롯 추가" backgroundable={false} closeDisabled={studio.busy} onClose={() => setAddSlotOpen(false)}>
      <form className="asset-form" onSubmit={event => {
        event.preventDefault();
        void studio.addItem({ name: newSlotName, label: newSlotLabel || newSlotName, intent: newSlotIntent }).then(res => {
          if (res) {
            setAddSlotOpen(false);
            setActiveItemId(res.item_id);
          }
        });
      }}>
        <label className="field">프리셋 이름<input autoFocus required value={newSlotName} placeholder="예: smirk" onChange={event => setNewSlotName(event.target.value)} /></label>
        <label className="field">감정 표시명<input value={newSlotLabel} placeholder="예: 비웃음" onChange={event => setNewSlotLabel(event.target.value)} /></label>
        <label className="field">연출 의도<input value={newSlotIntent} placeholder="예: 한쪽 입꼬리만 올린 도발적인 미소, 고개 살짝 젖힘" onChange={event => setNewSlotIntent(event.target.value)} /></label>
        <div className="asset-actions">
          <button type="button" className="button secondary" disabled={studio.busy} onClick={() => setAddSlotOpen(false)}>취소</button>
          <button type="submit" className="button primary" disabled={studio.busy || !newSlotName.trim()}>추가</button>
        </div>
      </form>
    </Modal>}

    {commitOpen && <Modal title="프리셋 그룹으로 저장" backgroundable={false} closeDisabled={studio.busy} onClose={() => setCommitOpen(false)}>
      <form className="asset-form" onSubmit={event => { event.preventDefault(); void handleCommit(); }}>
        <p className="field-help">외모·복장·화풍·배경이 차단된 순수 <strong>표정·구도</strong> 프리셋만 저장합니다.</p>
        <p className="field-help">생성된 이미지는 모두 캐릭터의 에셋 폴더에도 저장됩니다.</p>
        <label className="field">프리셋 그룹명 (비어 있으면 비배포 기본)<input maxLength={60} placeholder="예: beyond despair" value={commitGroup} onChange={event => setCommitGroup(event.target.value)} /></label>
        <label className="field">프리셋 이름 접두사 (선택)<input maxLength={40} placeholder="예: BD_" value={commitPrefix} onChange={event => setCommitPrefix(event.target.value)} /></label>
        {commitPreview?.data?.example && <p className="field-help" aria-live="polite">저장 이름 예: <strong>{commitPreview.data.example}</strong></p>}
        <label className="field">저장 대상
          <select value={commitMode} onChange={event => setCommitMode(event.target.value as "approved" | "selected" | "all")}>
            <option value="approved">승인된 항목만 ({approvedCount}개)</option>
            <option value="selected" disabled={!selectedIds.length}>선택된 항목 ({selectedIds.length}개)</option>
            <option value="all">프롬프트가 있는 전체 ({items.length}개)</option>
          </select>
        </label>
        <label className="asset-check"><input type="checkbox" checked={commitOverwrite} onChange={event => setCommitOverwrite(event.target.checked)} />같은 이름의 비배포 프리셋이 있으면 덮어쓰기</label>
        <label className="asset-check"><input type="checkbox" checked={createChain} onChange={event => setCreateChain(event.target.checked)} />에셋 일괄 생성용 체인 프리셋도 함께 만들기</label>
        {createChain && <label className="field">체인 프리셋 이름<input required maxLength={120} value={chainName} onChange={event => setChainName(event.target.value)} /></label>}
        <p className="field-help">저장 예정: <strong>{commitCount}개</strong></p>
        <div className="emotion-studio-commit-conflicts" aria-live="polite">
          {commitPreview?.error && <p className="emotion-studio-warning">덮어쓸 프리셋을 확인하지 못했습니다: {commitPreview.error}</p>}
          {commitPreview?.data && !commitOverwrite && conflictingPresets.length > 0 && (
            <p className="emotion-studio-warning">같은 이름의 프리셋 <strong>{conflictingPresets.length}개</strong>가 이미 있어 저장할 수 없습니다: {presetNameSummary(conflictingPresets, true)}</p>
          )}
          {commitPreview?.data && commitOverwrite && commitPreview.data.other_groups.length > 0 && (
            <p className="emotion-studio-warning"><strong>주의: 다른 그룹의 프리셋 {commitPreview.data.other_groups.length}개를 덮어쓰고 ‘{commitGroup.trim() || "비배포"}’ 그룹으로 옮깁니다.</strong> {presetNameSummary(commitPreview.data.other_groups, true)}</p>
          )}
          {commitPreview?.data && commitOverwrite && commitPreview.data.same_group.length > 0 && (
            <p className="field-help">같은 그룹의 프리셋 <strong>{commitPreview.data.same_group.length}개</strong>를 덮어씁니다: {presetNameSummary(commitPreview.data.same_group, false)}</p>
          )}
        </div>
        <div className="asset-actions">
          <button type="button" className="button secondary" disabled={studio.busy} onClick={() => setCommitOpen(false)}>취소</button>
          <button type="submit" className="button primary" disabled={studio.busy || !commitCount || commitPreviewPending}><Save size={14} />{commitCount}개 저장</button>
        </div>
      </form>
    </Modal>}

    {resetOpen && <Modal title={resetTargetIds ? "선택 슬롯 초기화" : "작업실 초기화"} backgroundable={false} closeDisabled={studio.busy} onClose={() => setResetOpen(false)}>
      <form className="asset-form" onSubmit={event => { event.preventDefault(); void handleReset(); }}>
        <p className="field-help">{isPromptMode ? <>등록한 <strong>이름 리스트</strong>와 작업실 설정은 그대로 유지됩니다.</> : <>업로드한 <strong>원본 이미지</strong>와 작업실 설정은 그대로 유지됩니다.</>}</p>
        <div className="emotion-studio-radio-group" role="radiogroup" aria-label="초기화 범위">
          <label className="emotion-studio-radio-option">
            <input
              type="radio"
              name="emotion-reset-scope"
              value="results_and_drafts"
              checked={resetScope === "results_and_drafts"}
              onChange={() => setResetScope("results_and_drafts")}
            />
            <span>
              <strong>초안 프롬프트 + 생성 이미지·검수 모두 초기화</strong>
              <small>추가 지시나 방향을 바꿔서 처음부터 다시 돌릴 때</small>
            </span>
          </label>
          <label className="emotion-studio-radio-option">
            <input
              type="radio"
              name="emotion-reset-scope"
              value="generated_only"
              checked={resetScope === "generated_only"}
              onChange={() => setResetScope("generated_only")}
            />
            <span>
              <strong>생성 이미지·검수만 초기화 (작성된 프롬프트 유지)</strong>
              <small>그림체·캐릭터만 바꿔서 다시 테스트 생성할 때</small>
            </span>
          </label>
        </div>
        {resetTargetIds === null && approvedCount > 0 && (
          <label className="asset-check">
            <input type="checkbox" checked={resetKeepApproved} onChange={event => setResetKeepApproved(event.target.checked)} />
            승인된 슬롯 ({approvedCount}개)은 유지
          </label>
        )}
        <p className="field-help">초기화 대상: <strong>{resetTargetCount}개</strong></p>
        <div className="asset-actions">
          <button type="button" className="button secondary" disabled={studio.busy} onClick={() => setResetOpen(false)}>취소</button>
          <button type="submit" className="button danger" disabled={studio.busy || !resetTargetCount}><RotateCcw size={14} />{resetTargetCount}개 초기화</button>
        </div>
      </form>
    </Modal>}

    {modelFamilyTarget && <Modal title="모델 모드 변경" backgroundable={false} onClose={() => setModelFamilyTarget(null)}>
      <p>모델 모드를 <strong>{modelFamilyLabels[modelFamilyTarget]}</strong>로 바꿀까요?</p>
      <p className="field-help">
        기존 슬롯 프롬프트는 그대로 유지되며, 바꾼 모드에 맞지 않을 수 있습니다. {modelFamilyTarget === "moss"
          ? "MOSS에서는 Anima 태그를 사용하지 않습니다."
          : "Anima에서는 MOSS 문장을 그대로 사용합니다."}
      </p>
      <div className="modal-actions">
        <button type="button" className="button secondary" onClick={() => setModelFamilyTarget(null)}>취소</button>
        <button type="button" className="button primary" disabled={locked} onClick={() => { setModelFamilyTarget(null); void studio.updateSession({ model_family: modelFamilyTarget }); }}>변경</button>
      </div>
    </Modal>}

    {zoomImage && <Modal title={zoomImage.title} className="asset-modal" backgroundable={false} onClose={() => setZoomImage(null)}>
      <img className={`emotion-studio-zoom${darkChecker ? " is-dark-checker" : ""}`} src={zoomImage.src} alt={zoomImage.title} />
    </Modal>}
  </div>;
}
