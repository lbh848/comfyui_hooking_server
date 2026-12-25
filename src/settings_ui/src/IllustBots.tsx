import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import "../../frontend/static/bot_visual_guide.js";
import "../../frontend/static/bot_batch.js";
import { ArrowLeft, ArrowLeftRight, Check, ChevronLeft, ChevronRight, Copy, Crop, Images, LockKeyhole, LockKeyholeOpen, Pencil, Plus, RefreshCw, Sparkles, Trash2, Upload, X } from "lucide-react";
import { useWorkflowAutosave } from "./useWorkflowAutosave";
import { Badge, Empty, Modal, Panel } from "./components";
import { IllustCharacterTags } from "./IllustCharacterTags";
import { IllustSecondaryBotBatch, secondaryBotBatchTitle } from "./IllustSecondaryBotBatch";
import { IllustSecondaryBotSettings, secondaryBotSettingsTitle } from "./IllustSecondaryBotSettings";
import { IllustBotGenerationSettings } from "./IllustBotGenerationSettings";
import { CustomSystemInstruction, customSystemInstructionTitle } from "./IllustSystemInstruction";
import { IllustMatchingRules } from "./IllustMatchingRules";
import { IllustExtra } from "./IllustExtra";
import { IllustLoras } from "./IllustLoras";
import { useCharacterAddDialogs } from "./IllustCharacterAdd";
import { IllustRepresentativeBatch } from "./IllustRepresentativeBatch";
import { IllustLoraBatch } from "./IllustLoraBatch";
import { IllustCharacterSummary } from "./IllustCharacterSummary";
import { IllustCharacterTrackedState, summarizeCharacterTrackedState } from "./IllustCharacterTrackedState";
import { CharacterImportedLore } from "./IllustCharacterLore";
import { IllustLoreLinking, loreLinkingTitle } from "./IllustLoreLinking";
import { IllustBotHelper, botHelperTitle } from "./IllustBotHelper";
import { IllustBotTransfer } from "./IllustBotTransfer";
import { EmotionOutfitDetail, EmotionProfileTree } from "./EmotionProfileTree";
import { useCharacterImageRegeneration } from "./useCharacterImageRegeneration";
import { usePageVisible } from "./ModalWorkspace";
import { useEmotionBulkGeneration, type EmotionBulkMode } from "./useEmotionBulkGeneration";
import { useEmotionImageRegeneration } from "./useEmotionImageRegeneration";
import { useEmotionOutfitRegeneration } from "./useEmotionOutfitRegeneration";
import { IllustDataPreparation, dataPreparationTitle, useDataPreparationRefresh } from "./IllustDataPreparation";
import { IllustPreparationFaceCrop } from "./IllustPreparationFaceCrop";
import { IllustAssetProfileAliasSettings, assetProfileAliasSettingsTitle } from "./IllustAssetProfileAliasSettings";
import { useModalWorkspace } from "./ModalWorkspace";
import { assetProfileAliasSettingsSession, dataPreparationSession, clearWorkSession, useWorkSession } from "./illustrationWorkSession";
import { useResources, type Resources } from "./useResources";
import { enc, notifyBotSecondarySettingsChanged, notifyIllustrationTogglesChanged, query, setBotDistributionToken, subscribeBotSecondarySettingsChanged, subscribeIllustrationTogglesChanged, useIllustrationAction, useIllustrationResource, type IllustrationData } from "./illustration";
import { useOptionalIllustrationModelSelection } from "./IllustrationModelSelection";
import { illustrationPresetFamily, syncTogglesToModelFamily } from "./illustrationModels";
import { IllustrationFeedback, IllustrationLoading } from "./IllustBackups";
import { useBotApi } from "./BotApiScope";

const botToolLabels = { generation: "그리기 설정", rules: "매칭 기반 규칙", extra: "캐릭터 태그 일괄 관리" };
const OUTFIT_SLIDE_MS = 420; // matches the carousel transition in illust.css
const OUTFIT_SETTLE_MS = 220; // matches the carousel height transition in illust.css

function canonicalCharacterCardSnapshot(value: IllustrationData | null): string {
  if (!value) return "";
  const { imported_lore: _lore, imported_lore_count: _loreCount, ...rest } = value;
  return JSON.stringify({
    ...rest,
    shared_character_negative: String(value.shared_character_negative || "").trim(),
    profiles: (value.profiles || []).map((profile: IllustrationData) => ({
      ...profile,
      label: String(profile.label || "").trim(),
      selection_guide: String(profile.selection_guide || "").trim(),
      visual_context: String(profile.visual_context || "").trim(),
      aliases: Array.isArray(profile.aliases)
        ? profile.aliases.map((item: unknown) => String(item || "").trim()).filter(Boolean)
        : [],
    })),
  });
}

type IllustrationBotType = "original" | "secondary";

function IllustrationBotModeChoices({
  value,
  name,
  disabled,
  selectedBadge,
  secondaryMeta,
  stacked = false,
  onChange,
}: {
  value: IllustrationBotType | null;
  name: string;
  disabled: boolean;
  selectedBadge: string;
  secondaryMeta?: string;
  stacked?: boolean;
  onChange: (next: IllustrationBotType) => void;
}) {
  const isOriginal = value === "original";
  const isSecondary = value === "secondary";
  return <fieldset className="illust-bot-mode-fieldset" disabled={disabled}>
    <legend className="sr-only">봇 모드 선택</legend>
    <div className={`illust-bot-mode-grid${stacked ? " stacked" : ""}`}>
      <label className="illust-bot-mode-card" data-mode="original" data-selected={isOriginal}>
        <input type="radio" name={name} checked={isOriginal} onChange={() => onChange("original")} />
        <span className="illust-bot-mode-card-copy">
          <span className="illust-bot-mode-card-title"><strong>오리지널 봇 모드</strong>{isOriginal && <Badge tone="lavender">{selectedBadge}</Badge>}</span>
          <span className="illust-bot-mode-card-desc">1차 오리지널 봇 기준의 기본 도구와 캐릭터 카드를 사용합니다.</span>
        </span>
      </label>
      <label className="illust-bot-mode-card" data-mode="secondary" data-selected={isSecondary}>
        <input type="radio" name={name} checked={isSecondary} onChange={() => onChange("secondary")} />
        <span className="illust-bot-mode-card-copy">
          <span className="illust-bot-mode-card-title"><strong>2차봇 모드</strong>{isSecondary && <Badge tone="rose">{selectedBadge}</Badge>}</span>
          <span className="illust-bot-mode-card-desc">작품 설정과 단부루 이름 태그 일괄 설정을 사용합니다. 혼합 봇(오리지널·페르소나 포함)을 지원합니다.</span>
          {isSecondary && secondaryMeta && <span className="illust-bot-mode-card-meta">{secondaryMeta}</span>}
        </span>
      </label>
    </div>
  </fieldset>;
}

export function AddIllustrationBot({ existingBotNames = [], onClose, onAdded }: { existingBotNames?: readonly string[]; onClose: () => void; onAdded: (name: string) => void }) {
  const api = useBotApi();
  const emotionScope = api.scope === "emotion";
  const [step, setStep] = useState<"name" | "mode">("name");
  const [newName, setNewName] = useState("");
  const [botType, setBotType] = useState<IllustrationBotType | null>(null);
  const action = useIllustrationAction();
  const modeFieldName = useId();
  const nameInputRef = useRef<HTMLInputElement>(null);
  const modeContainerRef = useRef<HTMLDivElement>(null);
  const hasSteppedRef = useRef(false);

  const trimmedName = newName.trim();
  const duplicateName = !!trimmedName && existingBotNames.some(item => item.toLocaleLowerCase() === trimmedName.toLocaleLowerCase());
  const nameError = newName ? ComfyBotBatch.getStorageNameError(trimmedName, "봇 이름") || (duplicateName ? "이미 존재하는 봇 이름입니다. 다른 이름을 입력하세요." : "") : "";
  const canAdvanceFromName = !!trimmedName && !nameError;

  useEffect(() => {
    if (emotionScope) return;
    if (!hasSteppedRef.current) {
      hasSteppedRef.current = true;
      return;
    }
    if (step === "name") {
      nameInputRef.current?.focus();
    } else {
      const target = modeContainerRef.current?.querySelector<HTMLInputElement>('input[type="radio"]:checked')
        ?? modeContainerRef.current?.querySelector<HTMLInputElement>('input[type="radio"]');
      target?.focus();
    }
  }, [emotionScope, step]);

  if (emotionScope) {
    return <Modal title="봇 추가" onClose={onClose} closeDisabled={action.busy} backgroundable={false}>
      <form className="illust-form" onSubmit={event => {
        event.preventDefault();
        if (action.busy || !canAdvanceFromName) return;
        void action.run(async () => {
          await api.request("bot_mode/action", { action: "add_bot", name: trimmedName });
          onAdded(trimmedName);
        });
      }}>
        <label className="field">새 봇 이름<input autoFocus required placeholder="영문, 숫자, _, -, ." value={newName} disabled={action.busy} aria-invalid={!!nameError} onChange={event => { setNewName(event.target.value); action.clearError(); }} /></label>
        <IllustrationFeedback error={nameError || action.error} />
        <div className="illust-actions"><button className="button primary" disabled={action.busy || !canAdvanceFromName}><Plus size={14} />{action.busy ? "추가 중…" : "봇 추가"}</button><button type="button" className="button" disabled={action.busy} onClick={onClose}>취소</button></div>
      </form>
    </Modal>;
  }

  return <Modal title="봇 추가" onClose={onClose} closeDisabled={action.busy} backgroundable={false} className="illust-add-bot-modal">
    <div className="illust-add-bot-wizard">
      <ol className="illust-add-bot-steps" aria-label="봇 추가 단계">
        <li aria-current={step === "name" ? "step" : undefined} data-completed={step === "mode" ? "true" : undefined}>
          <span className="illust-add-bot-step-badge">{step === "mode" ? <Check size={12} aria-hidden="true" /> : 1}</span>
          <span>새 봇 이름</span>
        </li>
        <li aria-current={step === "mode" ? "step" : undefined}>
          <span className="illust-add-bot-step-badge">2</span>
          <span>봇 모드 선택</span>
        </li>
      </ol>
      {step === "name" ? <form key="name" className="illust-form" onSubmit={event => {
        event.preventDefault();
        if (action.busy || !canAdvanceFromName) return;
        action.clearError();
        setStep("mode");
      }}>
        <label className="field">새 봇 이름<input ref={nameInputRef} autoFocus required placeholder="영문, 숫자, _, -, ." value={newName} disabled={action.busy} aria-invalid={!!nameError} onChange={event => { setNewName(event.target.value); action.clearError(); }} /></label>
        <p className="field-help">봇 이름을 입력한 뒤 다음 단계에서 오리지널 봇 모드 또는 2차봇 모드를 선택합니다.</p>
        <IllustrationFeedback error={nameError || action.error} />
        <div className="modal-actions illust-add-bot-actions">
          <button type="button" className="button" disabled={action.busy} onClick={onClose}>취소</button>
          <button type="submit" className="button primary" disabled={action.busy || !canAdvanceFromName}>다음<ChevronRight size={14} /></button>
        </div>
      </form> : <form key="mode" className="illust-form" onSubmit={event => {
        event.preventDefault();
        if (action.busy || !canAdvanceFromName || !botType) return;
        const selectedType = botType;
        void action.run(async () => {
          await api.request("bot_mode/action", { action: "add_bot", name: trimmedName, bot_type: selectedType });
          onAdded(trimmedName);
        });
      }}>
        <div className="illust-add-bot-summary">
          <span className="illust-add-bot-summary-label">새 봇 이름</span>
          <strong className="illust-add-bot-summary-value">{trimmedName}</strong>
        </div>
        <p className="field-help">생성할 봇의 모드를 선택하세요. 추가한 뒤에도 봇 설정의 툴박스에서 변경할 수 있습니다.</p>
        <div ref={modeContainerRef}>
          <IllustrationBotModeChoices
            value={botType}
            name={modeFieldName}
            disabled={action.busy}
            selectedBadge="선택됨"
            stacked
            onChange={next => { setBotType(next); action.clearError(); }}
          />
        </div>
        <IllustrationFeedback error={action.error} />
        <div className="modal-actions illust-add-bot-actions">
          <button type="button" className="button" disabled={action.busy} onClick={onClose}>취소</button>
          <button type="button" className="button secondary" disabled={action.busy} onClick={() => { action.clearError(); setStep("name"); }}><ChevronLeft size={14} />이전</button>
          <button type="submit" className="button primary" disabled={action.busy || !botType}><Plus size={14} />{action.busy ? "추가 중…" : "봇 추가"}</button>
        </div>
      </form>}
    </div>
  </Modal>;
}

export function IllustBots({ botSelected, addedBot, onBotSelected, onCatalogChange, onAdd }: { botSelected: string; addedBot: { name: string } | null; onBotSelected: (name: string) => Promise<void>; onCatalogChange: () => void; onAdd: () => void }) {
  const api = useBotApi();
  const emotionScope = api.scope === "emotion";
  const resource = useIllustrationResource(api.path("bot_mode/bots?character_cards=1"), true);
  const distribution = useIllustrationResource(api.path("bot_mode/distribution"), true);
  const inventory = useResources();
  const [builtinUnlockToken, setBuiltinUnlockToken] = useState("");
  const [distributionDialog, setDistributionDialog] = useState<"unlock" | "duplicate" | null>(null);
  const [copyName, setCopyName] = useState("");
  const [botName, setBotName] = useState("");
  const [representativeBatches, setRepresentativeBatches] = useState<{ name: string; characters: IllustrationData[] }[]>([]);
  const [loraBatchBots, setLoraBatchBots] = useState<string[]>([]);
  const [loreLinkingBots, setLoreLinkingBots] = useState<string[]>([]);
  const [helperBots, setHelperBots] = useState<string[]>([]);
  const [helperTagEdit, setHelperTagEdit] = useState<{ botName: string; characterName: string; cardId?: string } | null>(null);
  const [transferBot, setTransferBot] = useState<string | null>(null);
  const [secondarySettingsBots, setSecondarySettingsBots] = useState<string[]>([]);
  const [secondaryBotBatches, setSecondaryBotBatches] = useState<{ name: string; characters: IllustrationData[] }[]>([]);
  const togglesResource = useIllustrationResource(!emotionScope ? "illustration_context/toggles" : null, true);
  const [gallery, setGallery] = useState<{ botName: string; name: string } | null>(null);
  const listScroll = useRef(0);
  const [search, setSearch] = useState("");
  const [viewMode, setViewMode] = useState<"detailed" | "compact">("compact");
  const [botTool, setBotTool] = useState<keyof typeof botToolLabels | null>(null);
  const [systemInstructionBots, setSystemInstructionBots] = useState<string[]>([]);
  const [assetProfileAliasSettingsBots, setAssetProfileAliasSettingsBots] = useWorkSession<string[]>(assetProfileAliasSettingsSession, []);
  const [dataPreparationBots, setDataPreparationBots] = useWorkSession<string[]>(dataPreparationSession, []);
  const restoredBots = useRef(new Set([...assetProfileAliasSettingsBots.map(name => `instruction:${name}`), ...dataPreparationBots.map(name => `preparation:${name}`)]));
  const { entries: openModals } = useModalWorkspace();
  const [cardRevision, setCardRevision] = useState(0);
  const [botToolDirty, setBotToolDirty] = useState(false);
  const [botToolBusy, setBotToolBusy] = useState(false);
  const [discardBotTool, setDiscardBotTool] = useState(false);
  const [openedBots, setOpenedBots] = useState<Set<string>>(() => new Set());
  const [deleteTarget, setDeleteTarget] = useState<{ name: string; character: boolean } | null>(null);
  const action = useIllustrationAction();
  const distributionAction = useIllustrationAction();
  const bots: IllustrationData[] = resource.data?.bots || [];
  const bot = bots.find(item => item.name === botName);
  const patchStatus = useIllustrationResource(viewMode === "compact" && bot ? api.path(`bot_mode/check_patch_files?${query({ bot_name: bot.name })}`) : null);
  const trackedHistories = useIllustrationResource(!emotionScope && bot ? api.path(`illustration_context/chat-histories/by-bot?${query({ bot_name: bot.name })}`) : null, true);
  const refreshCharacterStatus = useCallback((requery = true) => {
    if (!requery) return;
    resource.reload(); patchStatus.reload(); trackedHistories.reload(); setCardRevision(value => value + 1);
  }, [resource.reload, patchStatus.reload, trackedHistories.reload]);
  const skipCatalogSyncRef = useRef(false);
  const removeCharactersLocally = useCallback((targetBotName: string, removedNames: string[]) => {
    const removed = new Set(removedNames);
    if (!removed.size) return;
    skipCatalogSyncRef.current = true;
    resource.mutate(current => ({
      ...current,
      bots: (current?.bots || []).map((entry: IllustrationData) => {
        if (entry.name !== targetBotName) return entry;
        return {
          ...entry,
          persona_character_name: removed.has(entry.persona_character_name) ? "" : entry.persona_character_name,
          characters: (entry.characters || []).filter((char: IllustrationData) => !removed.has(char.name)),
        };
      }),
    }));
    setGallery(current => current && current.botName === targetBotName && removed.has(current.name) ? null : current);
  }, [resource.mutate]);
  const pageVisible = usePageVisible();
  const syncSourceRef = useRef("illust-bots:" + Math.random().toString(36).slice(2));
  const togglesLoadedRef = useRef(false);
  togglesLoadedRef.current = !!togglesResource.data;
  const botsLoadedRef = useRef(false);
  botsLoadedRef.current = !!resource.data;
  const lastFocusTogglesSyncAtRef = useRef(0);
  const wasVisibleRef = useRef(pageVisible);
  const prevModelRevisionRef = useRef<string | undefined>(undefined);
  const modelSelection = useOptionalIllustrationModelSelection();
  const modelPresetData = !emotionScope ? modelSelection?.data : null;
  const activeModelPreset = (modelPresetData?.presets || []).find((item: IllustrationData) => item.id === modelPresetData?.active_id);
  const modelFamily = modelPresetData ? illustrationPresetFamily(activeModelPreset) : "";
  const patchBotSecondarySettings = useCallback((targetBotName: string, settings: IllustrationData) => {
    if (!botsLoadedRef.current) return;
    skipCatalogSyncRef.current = true;
    resource.mutate(current => ({
      ...current,
      bots: (current?.bots || []).map((entry: IllustrationData) => {
        if (entry.name !== targetBotName) return entry;
        return {
          ...entry,
          bot_type: settings.bot_type,
          secondary_mode: settings.secondary_mode,
          secondary_work_title: settings.secondary_work_title,
          secondary_crossover_works: settings.secondary_crossover_works,
          secondary_crossover_background: settings.secondary_crossover_background,
        };
      }),
    }));
  }, [resource.mutate]);
  const onPreparationRunningChange = useDataPreparationRefresh(refreshCharacterStatus);
  useEffect(() => {
    if (emotionScope) return;
    const revision = modelPresetData?.revision;
    if (prevModelRevisionRef.current !== undefined && revision && revision !== prevModelRevisionRef.current) {
      togglesResource.reload();
    }
    if (revision) prevModelRevisionRef.current = revision;
  }, [emotionScope, modelPresetData?.revision, togglesResource.reload]);
  useEffect(() => {
    const returned = !wasVisibleRef.current && pageVisible;
    wasVisibleRef.current = pageVisible;
    if (returned && !emotionScope) togglesResource.reload();
  }, [pageVisible, emotionScope, togglesResource.reload]);
  useEffect(() => {
    if (!pageVisible) return;
    const reloadToggles = () => {
      if (emotionScope || document.hidden) return;
      const now = Date.now();
      if (now - lastFocusTogglesSyncAtRef.current < 250) return;
      lastFocusTogglesSyncAtRef.current = now;
      togglesResource.reload();
    };
    const refresh = () => {
      if (!document.hidden) refreshCharacterStatus();
      reloadToggles();
    };
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", reloadToggles);
    return () => {
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", reloadToggles);
    };
  }, [pageVisible, emotionScope, refreshCharacterStatus, togglesResource.reload]);
  useEffect(() => {
    if (emotionScope) return;
    return subscribeIllustrationTogglesChanged(detail => {
      if (detail.source === syncSourceRef.current) return;
      if (togglesLoadedRef.current) {
        togglesResource.mutate(current => ({ ...current, toggles: detail.toggles }));
      } else {
        togglesResource.reload();
      }
    });
  }, [emotionScope, togglesResource.mutate, togglesResource.reload]);
  useEffect(() => {
    if (emotionScope) return;
    return subscribeBotSecondarySettingsChanged(detail => {
      if (detail.source === syncSourceRef.current) return;
      patchBotSecondarySettings(detail.botName, detail.settings);
    });
  }, [emotionScope, patchBotSecondarySettings]);
  const isBuiltin = (name: string) => distribution.data?.bots.some((item: IllustrationData) => item.name === name && item.scope === "builtin");
  const isLocked = (name: string) => !distribution.data || (isBuiltin(name) && !builtinUnlockToken);
  const locked = !!bot && isLocked(bot.name);
  const isSecondaryBot = !emotionScope && bot?.bot_type === "secondary";
  const effectiveToggles = !emotionScope ? syncTogglesToModelFamily(togglesResource.data?.toggles || null, modelFamily) : null;
  const currentOutputMode = String(effectiveToggles?.illustration_output_mode || "");
  const isSecondaryOutputMode = ["illustration_secondary_simple", "manga_secondary_simple"].includes(currentOutputMode);
  const isMossModel = (modelFamily || String(effectiveToggles?.illustration_model_family || "")) === "moss";
  const distributionBusy = action.busy || distributionAction.busy || !distribution.data;
  const toolsReadOnly = locked || distributionBusy;
  const changeBotType = (nextType: "original" | "secondary") => {
    if (!bot || toolsReadOnly || (bot.bot_type === "secondary" ? "secondary" : "original") === nextType) return;
    const targetBotName = bot.name;
    void action.run(async () => {
      const saved = await api.request("bot_mode/secondary_settings", { bot_name: targetBotName, bot_type: nextType });
      if (saved) {
        patchBotSecondarySettings(targetBotName, saved);
        notifyBotSecondarySettingsChanged(targetBotName, saved, syncSourceRef.current);
      }
      resource.reload();
    }, nextType === "secondary" ? "2차봇 모드로 전환했습니다." : "오리지널 봇 모드로 전환했습니다.");
  };
  const switchOutputMode = (nextMode: string, label: string) => {
    if (!togglesResource.data?.toggles) return;
    void action.run(async () => {
      const latest = await api.request("illustration_context/toggles");
      const result = await api.request("illustration_context/toggles", {
        toggles: { ...(latest?.toggles || togglesResource.data?.toggles || {}), illustration_output_mode: nextMode },
      });
      if (result?.toggles) {
        if (togglesLoadedRef.current) {
          togglesResource.mutate(current => ({ ...current, toggles: result.toggles }));
        } else {
          togglesResource.reload();
        }
        notifyIllustrationTogglesChanged(result.toggles, syncSourceRef.current);
      } else {
        togglesResource.reload();
      }
    }, `출력 모드를 ${label}(으)로 전환했습니다.`);
  };
  const openSecondarySettings = (name: string) => {
    const existing = openModals.find(entry => entry.title === secondaryBotSettingsTitle(name));
    if (existing) existing.restore();
    else setSecondarySettingsBots(current => current.includes(name) ? current : [...current, name]);
  };
  const openSecondaryBatch = (targetBot: IllustrationData) => {
    const existing = openModals.find(entry => entry.title === secondaryBotBatchTitle(targetBot.name));
    if (existing) existing.restore();
    else setSecondaryBotBatches(current => current.some(item => item.name === targetBot.name) ? current : [...current, { name: targetBot.name, characters: targetBot.characters }]);
  };
  const characterAdd = useCharacterAddDialogs(bots, name => isLocked(name) || distributionBusy, refreshCharacterStatus);
  useEffect(() => () => {
    setBotDistributionToken("");
    if (builtinUnlockToken) void api.request("bot_mode/distribution", { action: "lock", builtin_unlock_token: builtinUnlockToken }).catch(error => console.error("배포 잠금 복구 실패", error));
  }, [builtinUnlockToken]);
  useEffect(() => { setBotDistributionToken(builtinUnlockToken); }, [builtinUnlockToken]);
  const changeDistribution = (operation: string, values: IllustrationData = {}) => distributionAction.run(async () => {
    const result = await api.request("bot_mode/distribution", { action: operation, bot_name: bot?.name, revision: distribution.data?.revision, builtin_unlock_token: builtinUnlockToken, ...values });
    if (operation === "unlock") setBuiltinUnlockToken(result.builtin_unlock_token);
    if (operation === "lock") setBuiltinUnlockToken("");
    if (operation === "duplicate") { await onBotSelected(values.name); setBotName(values.name); }
    setDistributionDialog(null); distribution.reload(); resource.reload();
  }, operation === "unlock" ? "배포 잠금을 해제했습니다." : operation === "lock" ? "배포 잠금을 설정했습니다." : operation === "duplicate" ? "사용자 봇으로 복제했습니다." : "봇 구분을 저장했습니다.");
  const initialBotsLoaded = useRef(false);
  useEffect(() => { if (bot) setOpenedBots(current => new Set([...current, bot.name])); }, [bot?.name]);
  useEffect(() => {
    if (!resource.data) return;
    if (!initialBotsLoaded.current) { initialBotsLoaded.current = true; return; }
    if (skipCatalogSyncRef.current) { skipCatalogSyncRef.current = false; return; }
    onCatalogChange(); distribution.reload();
  }, [resource.data, onCatalogChange, distribution.reload]);
  useEffect(() => {
    if (!resource.data) return;
    setBotName(resource.data!.bots.find((item: IllustrationData) => item.name === botSelected)?.name || "");
  }, [resource.data, botSelected]);
  useEffect(() => { if (addedBot) { void action.run(async () => { await onBotSelected(addedBot.name); setBotName(addedBot.name); resource.reload(); }, ""); } }, [addedBot, onBotSelected, resource.reload]);
  useLayoutEffect(() => { window.scrollTo({ top: gallery ? 0 : listScroll.current }); }, [gallery]);
  function openBot(name: string) { void action.run(async () => { await onBotSelected(name); listScroll.current = 0; setBotName(name); setGallery(null); setSearch(""); window.scrollTo({ top: 0 }); }, ""); }
  function openAssetProfileAliasSettings(name: string) {
    const existing = openModals.find(entry => entry.title === assetProfileAliasSettingsTitle(name));
    if (existing) existing.restore();
    else setAssetProfileAliasSettingsBots(current => current.includes(name) ? current : [...current, name]);
  }

  return <div className="illust-stack illust-bot-library">
    <Panel title="봇" aside={<button className="button" disabled={action.busy || distributionAction.busy} onClick={() => { resource.reload(); distribution.reload(); if (!emotionScope) togglesResource.reload(); }}><RefreshCw size={14} />봇 목록 새로고침</button>}>
      <div className="illust-body illust-form">
        <div className="illust-preset-picker">
          <label className="field">편집할 봇<select value={distribution.data ? bot?.name || "" : ""} disabled={distributionBusy || !resource.data || !bots.length} onChange={event => openBot(event.target.value)}>
            {(!bot || !distribution.data) && <option value="">{!resource.data || !distribution.data ? "봇 목록을 불러오는 중…" : bots.length ? "봇 선택" : "봇을 추가해 주세요"}</option>}
            {distribution.data && ["builtin", "local"].map(scope => {
              const items = bots.filter(item => (isBuiltin(item.name) ? "builtin" : "local") === scope);
              return !!items.length && <optgroup key={scope} label={scope === "builtin" ? "배포 봇" : "사용자 봇"}>{items.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}</optgroup>;
            })}
          </select></label>
          <div className="illust-actions">
            <button className="button" disabled={action.busy || distributionAction.busy} onClick={onAdd}><Plus size={14} />봇 추가</button>
            {!emotionScope && <button className="button" disabled={distributionBusy || !bot} onClick={() => { setCopyName(""); setDistributionDialog("duplicate"); }}><Copy size={14} />봇 복제</button>}
            <button className="button danger" disabled={distributionBusy || locked || !bot} onClick={() => bot && setDeleteTarget({ name: bot.name, character: false })}><Trash2 size={14} />봇 삭제</button>
            {!emotionScope && <button className="button" disabled={distributionBusy || !bot} onClick={() => builtinUnlockToken ? void changeDistribution("lock") : setDistributionDialog("unlock")}>{builtinUnlockToken ? <LockKeyhole size={14} /> : <LockKeyholeOpen size={14} />}{builtinUnlockToken ? "배포 잠그기" : "배포 풀기"}</button>}
          </div>
        </div>
        {bot && <div className="illust-actions">
          {distribution.data && !emotionScope && <Badge>{isBuiltin(bot.name) ? locked ? "배포 · 읽기 전용" : "배포 · 편집 가능" : "사용자 · 편집 가능"}</Badge>}
          {!emotionScope && <Badge tone={isSecondaryBot ? "rose" : "lavender"}>{isSecondaryBot ? "2차봇 모드" : "오리지널 봇 모드"}</Badge>}
          <span className="field-help">캐릭터 {bot.characters.length}명</span>
        </div>}
        {!emotionScope && builtinUnlockToken && bot && <label className="field">봇 구분<select value={isBuiltin(bot.name) ? "builtin" : "local"} disabled={distributionBusy} onChange={event => void changeDistribution("scope", { scope: event.target.value })}><option value="local">사용자 봇</option><option value="builtin">배포 봇</option></select></label>}
        {!emotionScope && distribution.data && locked && <p className="field-help">배포 봇은 읽기 전용입니다. 배포 풀기로 잠금을 해제하거나 복제한 사용자 봇에서 설정을 변경하세요.</p>}
        {resource.data && !bots.length && <Empty title="등록된 봇이 없습니다">봇을 추가하고 캐릭터와 이미지를 등록하세요.</Empty>}
        <IllustrationFeedback error={action.error || resource.error} message={action.message} />
        <IllustrationFeedback error={distributionAction.error || distribution.error} message={distributionAction.message} />
      </div>
    </Panel>
    {bot && <Panel title="툴박스" aside={!emotionScope ? <Badge tone={isSecondaryBot ? "rose" : "lavender"}>{isSecondaryBot ? "2차봇 모드" : "오리지널 봇 모드"}</Badge> : undefined}><div className="illust-body illust-form">
      {!emotionScope && <div className="illust-bot-mode-section">
        <IllustrationBotModeChoices
          value={isSecondaryBot ? "secondary" : "original"}
          name={`illust-bot-mode-${bot.name}`}
          disabled={toolsReadOnly}
          selectedBadge="사용 중"
          secondaryMeta={bot.secondary_mode === "crossover"
            ? `크로스오버${bot.secondary_crossover_works ? ` · ${bot.secondary_crossover_works}` : ""}`
            : `단일 작품 · ${bot.secondary_work_title || "작품명 미입력"}`}
          onChange={changeBotType}
        />
        {currentOutputMode && (
          isSecondaryBot && !isSecondaryOutputMode ? <div className="illust-mode-mismatch" role="status">
            <p>이 봇은 <strong>2차봇 모드</strong>이지만 현재 출력 모드가 1차 모드입니다. 작품 배경 지침과 이름 태그 후보 매칭은 <strong>2차 삽화</strong> 또는 <strong>2차 만화</strong>에서 실행됩니다.</p>
            <div className="illust-actions">
              <button type="button" className="button primary small" disabled={action.busy} onClick={() => switchOutputMode("illustration_secondary_simple", "2차 삽화")}>2차 삽화로 전환</button>
              {isMossModel && <button type="button" className="button secondary small" disabled={action.busy} onClick={() => switchOutputMode("manga_secondary_simple", "2차 만화")}>2차 만화로 전환</button>}
            </div>
          </div> : isSecondaryBot && bot.secondary_mode !== "crossover" && !String(bot.secondary_work_title || "").trim() ? <div className="illust-mode-mismatch" role="status">
            <p>단일 작품 <strong>2차봇 모드</strong>의 작품명이 비어 있습니다. <strong>2차봇 설정</strong>에서 작품명을 입력하세요.</p>
            <div className="illust-actions">
              <button type="button" className="button secondary small" disabled={toolsReadOnly} onClick={() => openSecondarySettings(bot.name)}>2차봇 설정 열기</button>
            </div>
          </div> : !isSecondaryBot && isSecondaryOutputMode ? <div className="illust-mode-mismatch" role="status">
            <p>현재 출력 모드는 <strong>{currentOutputMode === "manga_secondary_simple" ? "2차 만화" : "2차 삽화"}</strong>이지만 이 봇은 <strong>오리지널 봇 모드</strong>입니다.</p>
            <div className="illust-actions">
              <button type="button" className="button secondary small" disabled={action.busy} onClick={() => switchOutputMode(currentOutputMode === "manga_secondary_simple" ? "manga_simple" : "illustration_simple", currentOutputMode === "manga_secondary_simple" ? "일반 만화(심플)" : "일반 삽화(심플)")}>
                {currentOutputMode === "manga_secondary_simple" ? "일반 만화(심플)로 전환" : "일반 삽화(심플)로 전환"}
              </button>
            </div>
          </div> : null
        )}
      </div>}
      <div className="illust-bot-toolbox" aria-label={`${bot.name} 봇 도구`}>
        {isSecondaryBot && <button className="button primary" disabled={toolsReadOnly} onClick={() => openSecondarySettings(bot.name)}>2차봇 설정</button>}
        <button className="button" disabled={toolsReadOnly} onClick={() => setBotTool("generation")}>{botToolLabels.generation}</button>
        <button className="button" disabled={toolsReadOnly} onClick={() => characterAdd.open(bot.name)}><Plus size={14} />캐릭터 추가</button>
        {!isSecondaryBot && <button className="button" disabled={toolsReadOnly} onClick={() => openAssetProfileAliasSettings(bot.name)}>에셋·프로필·별칭 설정</button>}
        <button className="button" disabled={toolsReadOnly || !bot.characters.length} onClick={() => {
          const existing = openModals.find(entry => entry.title === `${bot.name} · 대표 이미지 일괄 설정`);
          if (existing) existing.restore();
          else setRepresentativeBatches(current => current.some(item => item.name === bot.name) ? current : [...current, { name: bot.name, characters: bot.characters }]);
        }}><Images size={14} />대표 이미지 일괄 설정</button>
        <button className="button" disabled={toolsReadOnly || !bot.characters.length} onClick={() => {
          const existing = openModals.find(entry => entry.title === dataPreparationTitle(bot.name));
          if (existing) existing.restore();
          else setDataPreparationBots(current => current.includes(bot.name) ? current : [...current, bot.name]);
        }}>삽화 데이터 준비</button>
        {isSecondaryBot && <button className="button" disabled={toolsReadOnly || !bot.characters.length} onClick={() => openSecondaryBatch(bot)}>이름 태그 일괄 설정</button>}
        <button className="button" disabled={toolsReadOnly} onClick={() => setBotTool("rules")}>{botToolLabels.rules}</button>
        <button className="button" disabled={toolsReadOnly} onClick={() => setBotTool("extra")}>캐릭터 태그 일괄 관리</button>
        <button className="button" disabled={toolsReadOnly} onClick={() => {
          const existing = openModals.find(entry => entry.workshop === api.scope && entry.title === customSystemInstructionTitle(bot.name));
          if (existing) existing.restore();
          else setSystemInstructionBots(current => current.includes(bot.name) ? current : [...current, bot.name]);
        }}>커스텀 시스템 지침</button>
        {!emotionScope && <button className="button" disabled={toolsReadOnly || !bot.characters.length} onClick={() => {
          const existing = openModals.find(entry => entry.title === `${bot.name} · 로라 일괄 적용`);
          if (existing) existing.restore();
          else setLoraBatchBots(current => current.includes(bot.name) ? current : [...current, bot.name]);
        }}>로라 일괄 적용</button>}
        {!emotionScope && <button className="button" disabled={distributionBusy} onClick={() => {
          const existing = openModals.find(entry => entry.workshop === api.scope && entry.title === loreLinkingTitle(bot.name));
          if (existing) existing.restore();
          else setLoreLinkingBots(current => current.includes(bot.name) ? current : [...current, bot.name]);
        }}>로어북 연결</button>}
        {!emotionScope && <button className="button" disabled={distributionBusy} onClick={() => {
          const existing = openModals.find(entry => entry.workshop === api.scope && entry.title === botHelperTitle(bot.name));
          if (existing) existing.restore();
          else setHelperBots(current => current.includes(bot.name) ? current : [...current, bot.name]);
        }}><Sparkles size={14} />헬퍼</button>}
        {!emotionScope && <button className="button" disabled={distributionBusy} onClick={() => setTransferBot(bot.name)}><ArrowLeftRight size={14} />익스포트/임포트</button>}
      </div>
      {isSecondaryBot && <details className="illust-bot-secondary-aux">
        <summary>오리지널·에셋 보조 도구</summary>
        <div className="illust-bot-toolbox" aria-label={`${bot.name} 에셋 보조 도구`}>
          <button className="button" disabled={toolsReadOnly} onClick={() => openAssetProfileAliasSettings(bot.name)}>에셋·프로필·별칭 설정</button>
        </div>
      </details>}
    </div></Panel>}
    {bot && gallery && <nav className="illust-breadcrumb" aria-label="봇 설정 위치">
      <button type="button" onClick={() => setGallery(null)}>{bot.name}</button><ChevronRight size={14} /><span aria-current="page">{gallery.name} · 전체 이미지</span>
    </nav>}
    <div className="illust-bot-workspace" hidden={!bot}>
      <div className="illust-character-list">
        {bot && !gallery && <div className="illust-character-list-heading">
          <div className="illust-character-view-controls"><h2>캐릭터 <span>{bot.characters.length}명</span></h2>
            <label className="illust-character-view-select"><span className="sr-only">캐릭터 보기 모드</span><select value={viewMode} onChange={event => setViewMode(event.target.value as "detailed" | "compact")}><option value="detailed">상세 보기</option><option value="compact">간략 보기</option></select></label>
            {viewMode === "compact" && <button type="button" className="button secondary small" onClick={() => refreshCharacterStatus()}><RefreshCw size={13} />상태 새로고침</button>}
          </div>
          <label className="field">캐릭터 검색<input type="search" value={search} onChange={event => setSearch(event.target.value)} placeholder="캐릭터 이름" /></label>
        </div>}
        {bots.filter(item => openedBots.has(item.name)).map(item => {
          const term = search.toLocaleLowerCase();
          const visibleCharacters = item.characters.filter((entry: IllustrationData) => gallery || entry.name.toLocaleLowerCase().includes(term));
          const userCharacters = visibleCharacters.filter((entry: IllustrationData) => !entry.npc_generated);
          const generatedCharacters = visibleCharacters.filter((entry: IllustrationData) => entry.npc_generated);
          const renderCharacter = (entry: IllustrationData) => <div key={entry.name} hidden={gallery ? gallery.botName !== item.name || gallery.name !== entry.name : !entry.name.toLocaleLowerCase().includes(term)}>
            <CharacterEditor botName={item.name} characterName={entry.name} cardData={entry.card_data} onReload={refreshCharacterStatus} embedded inventory={inventory} refreshKey={cardRevision}
              active={pageVisible && item.name === bot?.name}
              secondaryBot={!emotionScope && item.bot_type === "secondary"}
              compact={viewMode === "compact"} patchStatus={item.name === bot?.name ? patchStatus.data?.[entry.name] : undefined} patchLoading={!patchStatus.data && !patchStatus.error} patchError={patchStatus.error}
              trackedHistories={!emotionScope && item.name === bot?.name ? (trackedHistories.data?.histories || []) : undefined}
              trackedLoading={!emotionScope && item.name === bot?.name && !trackedHistories.data && !trackedHistories.error}
              trackedError={!emotionScope && item.name === bot?.name ? trackedHistories.error : ""}
              onReloadTracked={trackedHistories.reload}
              gallery={gallery?.botName === item.name && gallery?.name === entry.name} onOpenImages={() => { listScroll.current = window.scrollY; setGallery({ botName: item.name, name: entry.name }); }} onClose={() => setGallery(null)}
              readOnly={isLocked(item.name) || distributionBusy} onDelete={() => setDeleteTarget({ name: entry.name, character: true })} allowRename onRenamed={() => { setGallery(null); setSearch(""); }}
              persona={item.persona_character_name === entry.name} onPersona={value => void action.run(async () => { await api.request("bot_mode/action", { action: "update_persona_character", bot_name: item.name, char_name: value ? entry.name : "" }); resource.reload(); }, "페르소나를 변경했습니다.")} personaBusy={action.busy} />
          </div>;
          return <div key={item.name} hidden={item.name !== bot?.name} className={viewMode === "compact" && !gallery ? "illust-character-summary-grid" : "illust-stack"}>
            {!item.characters.length && <Panel title="캐릭터"><Empty title="캐릭터를 추가하세요">캐릭터마다 외형 카드와 대표 이미지를 설정합니다.</Empty></Panel>}
            {item.characters.length > 0 && !gallery && !visibleCharacters.length && <Empty title="검색된 캐릭터가 없습니다">검색어를 바꿔보세요.</Empty>}
            {gallery ? visibleCharacters.map(renderCharacter) : <>
              {userCharacters.map(renderCharacter)}
              {userCharacters.length > 0 && generatedCharacters.length > 0 && <div className="illust-character-group-divider" role="separator" aria-label="생성된 캐릭터 구분선"><span>생성된 캐릭터</span></div>}
              {generatedCharacters.map(renderCharacter)}
            </>}
          </div>;
        })}
      </div>
    </div>
    {characterAdd.dialogs}
    {secondarySettingsBots.map(name => {
      const targetBot = bots.find(entry => entry.name === name);
      return <IllustSecondaryBotSettings key={name} botName={name} readOnly={isLocked(name) || distributionBusy || !targetBot}
        onClose={() => setSecondarySettingsBots(current => current.filter(entry => entry !== name))}
        onSaved={refreshCharacterStatus}
        onOpenNameTags={targetBot && targetBot.characters.length ? () => {
          setSecondarySettingsBots(current => current.filter(entry => entry !== name));
          openSecondaryBatch(targetBot);
        } : undefined} />;
    })}
    {secondaryBotBatches.map(item => <IllustSecondaryBotBatch key={item.name} botName={item.name} characters={item.characters} readOnly={isLocked(item.name) || distributionBusy || !bots.some(bot => bot.name === item.name)} onClose={() => setSecondaryBotBatches(current => current.filter(entry => entry.name !== item.name))} onChanged={refreshCharacterStatus} />)}
    {representativeBatches.map(item => <IllustRepresentativeBatch key={item.name} botName={item.name} characters={item.characters} readOnly={isLocked(item.name) || distributionAction.busy} onClose={() => setRepresentativeBatches(current => current.filter(entry => entry.name !== item.name))} onChanged={refreshCharacterStatus} onCharactersDeleted={removedNames => removeCharactersLocally(item.name, removedNames)} />)}
    {loraBatchBots.map(name => <IllustLoraBatch key={name} botName={name} inventory={inventory} readOnly={isLocked(name) || distributionBusy || !bots.some(item => item.name === name)} onClose={() => setLoraBatchBots(current => current.filter(value => value !== name))} onChanged={refreshCharacterStatus} />)}
    {loreLinkingBots.map(name => <IllustLoreLinking key={name} botName={name} readOnly={isLocked(name) || distributionBusy || !bots.some(item => item.name === name)}
      onClose={() => setLoreLinkingBots(current => current.filter(value => value !== name))} onChanged={refreshCharacterStatus} />)}
    {helperBots.map(name => <IllustBotHelper key={name} botName={name} characters={bots.find(item => item.name === name)?.characters || []}
      readOnly={isLocked(name) || distributionBusy || !bots.some(item => item.name === name)}
      onClose={() => setHelperBots(current => current.filter(value => value !== name))}
      onChanged={refreshCharacterStatus}
      onOpenTagEditor={(characterName, cardId) => setHelperTagEdit({ botName: name, characterName, cardId })} />)}
    {helperTagEdit && <CharacterEditor key={`helper:${helperTagEdit.botName}:${helperTagEdit.characterName}:${helperTagEdit.cardId || ""}`}
      readOnly={isLocked(helperTagEdit.botName) || distributionBusy} inventory={inventory}
      botName={helperTagEdit.botName} characterName={helperTagEdit.characterName} initialCardId={helperTagEdit.cardId || ""}
      tagsOnly onClose={() => { setHelperTagEdit(null); refreshCharacterStatus(); }} />}
    {transferBot && <IllustBotTransfer botName={transferBot} existingBotNames={bots.map(item => String(item.name || ""))}
      onClose={() => setTransferBot(null)}
      onCatalogChange={() => { resource.reload(); distribution.reload(); onCatalogChange(); }}
      onOpenBot={name => { resource.reload(); distribution.reload(); openBot(name); }} />}
    {dataPreparationBots.map(name => <IllustDataPreparation key={name} botName={name} characters={bots.find(item => item.name === name)?.characters || []}
      initialBackgrounded={restoredBots.current.has(`preparation:${name}`)}
      readOnly={isLocked(name) || distributionBusy} onClose={() => { restoredBots.current.delete(`preparation:${name}`); setDataPreparationBots(current => current.filter(value => value !== name)); }} onChanged={refreshCharacterStatus} onRunningChange={onPreparationRunningChange} />)}
    {assetProfileAliasSettingsBots.map(name => <IllustAssetProfileAliasSettings key={name} botName={name} readOnly={isLocked(name) || distributionBusy || !bots.some(item => item.name === name)}
      initialBackgrounded={restoredBots.current.has(`instruction:${name}`)}
      onClose={() => { restoredBots.current.delete(`instruction:${name}`); clearWorkSession(`${api.scope}:instruction:${name}`); clearWorkSession(`${api.scope}:visual-guide:${name}`); setAssetProfileAliasSettingsBots(current => current.filter(value => value !== name)); }} onApplied={refreshCharacterStatus} />)}
    {systemInstructionBots.map(name => <CustomSystemInstruction key={name} botName={name} readOnly={isLocked(name) || distributionBusy || !bots.some(item => item.name === name)}
      onClose={() => { setSystemInstructionBots(current => current.filter(value => value !== name)); setCardRevision(value => value + 1); }} />)}
    {botTool && bot && <Modal title={`${bot.name} · ${botToolLabels[botTool]}`} onClose={() => { if (botToolDirty) setDiscardBotTool(true); else { setBotTool(null); setCardRevision(value => value + 1); } }} closeDisabled={botToolBusy} className={botTool === "rules" ? "illust-matching-rules-modal" : botTool === "extra" ? "illust-extra-modal" : "illust-character-modal"} backgroundable={false}>
      {botTool === "extra" ? <IllustExtra botSelected={bot.name} readOnly={toolsReadOnly} inventory={inventory} onChanged={refreshCharacterStatus} onBusyChange={setBotToolBusy} /> : botTool === "generation" ? <IllustBotGenerationSettings botName={bot.name} readOnly={toolsReadOnly} onDirtyChange={setBotToolDirty} onBusyChange={setBotToolBusy} /> : <IllustMatchingRules botName={bot.name} characterNames={(bot.characters || []).map((entry: IllustrationData) => String(entry.name || "").trim()).filter(Boolean)} readOnly={toolsReadOnly} onDirtyChange={setBotToolDirty} onBusyChange={setBotToolBusy} />}
    </Modal>}
    {discardBotTool && <Modal title="설정 닫기" backgroundable={false} onClose={() => setDiscardBotTool(false)}><p>저장하지 않은 변경을 버리고 닫을까요?</p><div className="modal-actions"><button type="button" className="button" onClick={() => setDiscardBotTool(false)}>계속 편집</button><button type="button" className="button danger" onClick={() => { setDiscardBotTool(false); setBotToolDirty(false); setBotTool(null); setCardRevision(value => value + 1); }}>변경 버리기</button></div></Modal>}
    {distributionDialog && <Modal title={distributionDialog === "unlock" ? "배포 풀기" : "봇 복제"} onClose={() => setDistributionDialog(null)} closeDisabled={distributionAction.busy} backgroundable={false}>
      <form className="illust-form" onSubmit={event => { event.preventDefault(); void changeDistribution(distributionDialog, distributionDialog === "unlock" ? { confirmed: true } : { name: copyName.trim() }); }}>
        {distributionDialog === "unlock" ? <><p>배포 봇을 직접 편집할 수 있도록 잠금을 해제합니다.</p><p><strong>업데이트 시 배포 파일 전체가 백업 없이 교체되어 수정한 내용이 덮어씌워집니다.</strong></p><p className="field-help">설정을 계속 보관하려면 봇 복제로 사용자 봇을 만들어 사용하세요.</p></> : <><p>‘{bot?.name}’의 캐릭터·이미지·지침·설정을 사용자 봇으로 복사합니다.</p><label className="field">새 봇 이름<input required placeholder="영문, 숫자, _, -, ." value={copyName} disabled={distributionAction.busy} onChange={event => setCopyName(event.target.value)} /></label></>}
        <IllustrationFeedback error={distributionAction.error} /><div className="illust-actions"><button type="button" className="button" disabled={distributionAction.busy} onClick={() => setDistributionDialog(null)}>취소</button><button className="button primary" disabled={distributionAction.busy || (distributionDialog === "duplicate" && !copyName.trim())}>{distributionDialog === "unlock" ? "배포 풀기" : "복제 만들기"}</button></div>
      </form>
    </Modal>}
    {deleteTarget && bot && <Modal title={deleteTarget.character ? "캐릭터 삭제" : "봇 삭제"} backgroundable={false} onClose={() => setDeleteTarget(null)} closeDisabled={action.busy}>
      <div className="illust-form"><p><strong>{deleteTarget.name}</strong>의 {deleteTarget.character ? "캐릭터 정보와 이미지" : "봇 정보와 모든 캐릭터·이미지"}를 삭제합니다.</p><IllustrationFeedback error={action.error} /><div className="illust-actions"><button className="button danger" disabled={action.busy} onClick={() => void action.run(async () => {
        await api.request("bot_mode/action", deleteTarget.character ? { action: "remove_character", bot_name: bot.name, char_name: deleteTarget.name, include_bots: false } : { action: "remove_bot", name: deleteTarget.name });
        if (deleteTarget.character) {
          removeCharactersLocally(bot.name, [deleteTarget.name]);
          setDeleteTarget(null);
        } else {
          if (deleteTarget.name === botSelected) await onBotSelected(bots.find(item => item.name !== deleteTarget.name)?.name || "");
          setGallery(null); setSearch("");
          setDeleteTarget(null); resource.reload();
        }
      }, "삭제했습니다.")}>{action.busy ? "삭제 중…" : "삭제 확인"}</button><button className="button" disabled={action.busy} onClick={() => setDeleteTarget(null)}>취소</button></div></div>
    </Modal>}
  </div>;
}

export function CharacterEditor({ botName, characterName, cardData, onReload, onClose, initialCardId = "", tagsOnly = false, readOnly = false, embedded = false, gallery = false, onOpenImages, onEnter, onDelete, inventory, persona = false, onPersona, personaBusy = false, refreshKey = 0, active = true, compact = false, patchStatus, patchLoading = false, patchError = "", trackedHistories, trackedLoading = false, trackedError = "", onReloadTracked, allowRename = false, onRenamed, showProfileTree = false, secondaryBot = false }: {
  botName: string; characterName: string; onClose: () => void; initialCardId?: string; readOnly?: boolean;
  embedded?: boolean; gallery?: boolean; tagsOnly?: boolean; onOpenImages?: () => void; onEnter?: () => void; onDelete?: () => void; inventory?: Resources;
  persona?: boolean; onPersona?: (value: boolean) => void; personaBusy?: boolean;
  refreshKey?: number; active?: boolean; cardData?: IllustrationData; onReload?: () => void;
  compact?: boolean; patchStatus?: IllustrationData; patchLoading?: boolean; patchError?: string;
  trackedHistories?: IllustrationData[]; trackedLoading?: boolean; trackedError?: string; onReloadTracked?: () => void;
  allowRename?: boolean; onRenamed?: (newName: string) => void; showProfileTree?: boolean; secondaryBot?: boolean;
}) {
  const api = useBotApi();
  const resource = useIllustrationResource(cardData ? null : api.path(`bot_mode/character_cards?${query({ bot_name: botName, character: characterName })}`));
  const data = cardData || resource.data;
  const [draft, setDraft] = useState<IllustrationData | null>(null);
  const [base, setBase] = useState<IllustrationData | null>(null);
  const [index, setIndex] = useState(0);
  const [discard, setDiscard] = useState(false);
  const [deleteImages, setDeleteImages] = useState<string[] | null>(null);
  const [selectedImageNames, setSelectedImageNames] = useState<string[]>([]);
  const [deleteCardId, setDeleteCardId] = useState<string | null>(null);
  const [detail, setDetail] = useState<string | null>(null);
  const [preview, setPreview] = useState<IllustrationData | null>(null);
  const [faceCropTarget, setFaceCropTarget] = useState<IllustrationData | null>(null);
  const [faceCropBusy, setFaceCropBusy] = useState(false);
  const [imageSearch, setImageSearch] = useState("");
  const [localGallery, setLocalGallery] = useState(false);
  const [summaryDetailsOpen, setSummaryDetailsOpen] = useState(false);
  const [renameOpen, setRenameOpen] = useState(false);
  const [renameName, setRenameName] = useState("");
  const [selectedOutfit, setSelectedOutfit] = useState("");
  const [outfitSlideBack, setOutfitSlideBack] = useState(false);
  const [renameOutfitTarget, setRenameOutfitTarget] = useState("");
  const [renameOutfitName, setRenameOutfitName] = useState("");
  const [deleteOutfitTarget, setDeleteOutfitTarget] = useState<IllustrationData | null>(null);
  // The regenerated cover keeps its filename, so bust the media cache after it completes.
  const [outfitMediaRevision, setOutfitMediaRevision] = useState(0);
  const [composing, setComposing] = useState(false);
  const form = useRef<HTMLFormElement>(null);
  const uploadAction = useIllustrationAction(); const prepareAction = useIllustrationAction(); const renameAction = useIllustrationAction();
  const outfitTagAction = useIllustrationAction();
  const outfitFolderAction = useIllustrationAction();
  const npcLifetimeAction = useIllustrationAction();
  // Remember the tags the cover prompt was made with, so saving the editor first
  // does not make the regeneration compare the new tags against themselves.
  const outfitTagsSeed = useRef<{ outfit: string; tags: string[] }>({ outfit: "", tags: [] });
  const draftValue = canonicalCharacterCardSnapshot(draft);
  const baseValue = canonicalCharacterCardSnapshot(base);
  const dirty = !!draft && !!base && draftValue !== baseValue;
  // Tag modals own a local draft. Keep its original conflict base during background refreshes.
  useEffect(() => { if (((detail !== "tags" && !tagsOnly) || !base) && data?.character && (!base || draftValue === baseValue)) {
    setDraft(data.character); setBase(data.character);
    setIndex(current => Math.min(current, data.character.profiles.length - 1));
  } }, [data]);
  useEffect(() => {
    if (initialCardId && data?.character) setIndex(Math.max(0, data.character.profiles.findIndex((item: IllustrationData) => item.id === initialCardId)));
  }, [initialCardId, data]);
  const card = draft?.profiles[index];
  const savedCard = base?.profiles.find((item: IllustrationData) => item.id === card?.id);
  const isDeletableCard = (item: IllustrationData, itemIndex: number) =>
    itemIndex > 0 && item.id !== draft?.default_visual_profile_id;
  const deleteCardIndex = deleteCardId && draft
    ? draft.profiles.findIndex((item: IllustrationData) => item.id === deleteCardId)
    : -1;
  const deleteCardTarget = deleteCardIndex >= 0 && draft && isDeletableCard(draft.profiles[deleteCardIndex], deleteCardIndex)
    ? draft.profiles[deleteCardIndex]
    : null;
  const deleteCardLabel = deleteCardTarget
    ? (String(deleteCardTarget.label || "").trim() || `카드 ${deleteCardIndex + 1}`)
    : "";
  const [imagesActivated, setImagesActivated] = useState(active);
  useEffect(() => { if (active) setImagesActivated(true); }, [active]);
  const images = useIllustrationResource(card && imagesActivated ? api.path(`bot_mode/images?${query({ bot: botName, character: characterName, ...(savedCard ? { visual_card_id: card.id } : {}) })}`) : null, true);
  const loadedRevision = useRef(refreshKey);
  useEffect(() => {
    if (active && loadedRevision.current !== refreshKey) { loadedRevision.current = refreshKey; images.reload(); if (!dirty && !cardData) resource.reload(); }
  }, [active, refreshKey, dirty, cardData, resource.reload, images.reload]);
  const regeneration = useCharacterImageRegeneration(botName, characterName, !!images.data?.images.some((item: IllustrationData) => item.generated), () => {
    images.reload(); onReload?.();
  });
  const busy = uploadAction.busy || prepareAction.busy || regeneration.busy || npcLifetimeAction.busy || faceCropBusy;
  async function persistCharacterCard() {
    if (!draft || !base) return;
    const sent = draft;
    const sentKey = canonicalCharacterCardSnapshot(sent);
    const result = await api.request("bot_mode/character_cards", { bot_name: botName, character: characterName, data: sent, base });
    const saved = result.character;
    const savedKey = canonicalCharacterCardSnapshot(saved);
    setBase(saved);
    setDraft(current => {
      if (!current) return current;
      // Preserve edits typed while saving, and keep trailing whitespace/blank alias lines from jumping the cursor.
      if (canonicalCharacterCardSnapshot(current) !== sentKey) return current;
      return savedKey === sentKey ? current : saved;
    });
    setIndex(current => Math.min(current, Math.max(0, saved.profiles.length - 1)));
  }
  const autosave = useWorkflowAutosave({
    label: `${botName} · ${characterName} · 캐릭터 편집`,
    modalTitle: `${characterName} · 캐릭터 편집`,
    value: draftValue,
    dirty,
    form,
    paused: composing || readOnly || busy || detail === "tags" || tagsOnly,
    validation: readOnly ? "읽기 전용 상태에서는 변경 내용을 저장할 수 없습니다."
      : draft?.profiles?.some((item: IllustrationData) => !String(item.label || "").trim()) ? "카드 이름을 입력하세요." : "",
    save: persistCharacterCard,
  });
  const savingOrBusy = busy || autosave.busy;
  async function flushAndRun(next: () => void | Promise<void>) {
    if (savingOrBusy) return;
    if (dirty && !await autosave.retry()) return;
    await next();
  }
  const updateNpcLifetime = (locked?: boolean) => {
    if (readOnly || savingOrBusy || !draft?.npc_generated) return;
    const change = locked === undefined ? { action: "renew_npc_lifetime" } : { action: "set_npc_lifetime_lock", npc_lifetime_locked: locked };
    const message = locked === undefined ? "캐릭터 수명을 갱신했습니다." : locked ? "수명을 잠갔습니다." : "수명 잠금을 해제했습니다.";
    void npcLifetimeAction.run(async () => {
      const lifetime = await api.request("bot_mode/action", { ...change, bot_name: botName, char_name: characterName });
      setDraft(current => current && ({ ...current, ...lifetime }));
      setBase(current => current && ({ ...current, ...lifetime }));
      onReload?.();
    }, message);
  };
  const npcLifetimeLocked = draft?.npc_lifetime_locked === true;
  const npcLifetimeControls = draft?.npc_generated ? <>
    <button type="button" className="button secondary small" disabled={readOnly || savingOrBusy} onClick={() => updateNpcLifetime()}
      title="남은 수명을 설정된 최대 횟수로 갱신합니다" aria-label={`${characterName} 수명 갱신`}><RefreshCw size={13} aria-hidden="true" />수명 갱신</button>
    <button type="button" className={`button small ${npcLifetimeLocked ? "primary" : "secondary"}`} disabled={readOnly || savingOrBusy}
      aria-label={`${characterName} 수명 잠금`} aria-pressed={npcLifetimeLocked} title={npcLifetimeLocked ? "수명 잠금 해제" : "남은 수명 잠금"}
      onClick={() => updateNpcLifetime(!npcLifetimeLocked)}>{npcLifetimeLocked ? <LockKeyhole size={14} aria-hidden="true" /> : <LockKeyholeOpen size={14} aria-hidden="true" />}</button>
    <Badge tone="lavender">생성됨 · 남은 수명 {Math.max(0, draft.npc_lifetime - draft.npc_idle_calls)}회{npcLifetimeLocked && " · 잠김"}</Badge>
  </> : null;
  const canRename = allowRename && draft?.npc_generated === true && !readOnly && !savingOrBusy;
  const openRename = () => { setRenameName(characterName); setRenameOpen(true); };
  const submitRename = () => {
    const next = renameName.trim();
    if (!next || next === characterName) { setRenameOpen(false); return; }
    void renameAction.run(async () => {
      await api.request("bot_mode/action", { action: "rename_character", bot_name: botName, old_name: characterName, new_name: next });
      setRenameOpen(false);
      onRenamed?.(next);
      onReload?.();
    }, "캐릭터 이름을 변경했습니다.");
  };
  const update = (changes: IllustrationData) => setDraft(current => current && ({ ...current, profiles: current.profiles.map((item: IllustrationData, i: number) => i === index ? { ...item, ...changes } : item) }));
  const updateRender = (changes: IllustrationData) => update({ render_overrides: { ...card.render_overrides, ...changes } });
  const render = { ...draft?.profiles[0]?.render_overrides, ...card?.render_overrides };
  // LoRAs are card-local; an omitted list on another card must stay empty.
  for (const key of ["face_loras", "loras", "loras_solo", "loras_group", "style_loras"]) render[key] = card?.render_overrides?.[key] || [];
  const allImages: IllustrationData[] = images.data?.images || [];
  const allGalleryImages = allImages.filter(item => !item.filename.startsWith("_"));
  const referenceNames: string[] = render.rep_images || [];
  const allRepresentativeNames = new Set<string>(
    (draft?.profiles || []).flatMap((profile: IllustrationData) =>
      Array.isArray(profile.render_overrides?.rep_images) ? profile.render_overrides.rep_images : []
    )
  );
  const references = referenceNames.map(filename => allImages.find(item => item.filename === filename) || { filename, url: `/api/bot_mode/image/${enc(botName)}/${enc(characterName)}/${enc(filename)}` });
  const face = savedCard && allImages.find(item => item.filename === "_face_image.webp");
  const normalizedImageSearch = imageSearch.trim().toLocaleLowerCase();
  const galleryImages = allGalleryImages.filter(item => item.filename.toLocaleLowerCase().includes(normalizedImageSearch));
  const visibleImageSet = new Set(galleryImages.map(item => item.filename));
  const selectedImageSet = new Set(selectedImageNames.filter(name => visibleImageSet.has(name)));
  const selectedImages = galleryImages.filter(item => selectedImageSet.has(item.filename)).map(item => item.filename);
  const visibleNonRepresentativeNames = galleryImages
    .filter(item => !allRepresentativeNames.has(item.filename))
    .map(item => item.filename);
  const allNonRepresentativeSelected = visibleNonRepresentativeNames.length > 0
    && selectedImages.length === visibleNonRepresentativeNames.length
    && visibleNonRepresentativeNames.every(name => selectedImageSet.has(name));
  useEffect(() => { setPreview(current => current && (allImages.find(item => item.filename === current.filename) || current)); }, [images.data]);
  async function saveCharacter() {
    if (!dirty) return;
    if (!await autosave.retry()) {
      throw new Error(autosave.error || autosave.inputError || "캐릭터 카드 변경 사항을 저장하지 못했습니다.");
    }
  }
  const regenerateImage = (image: IllustrationData) => {
    if (readOnly || savingOrBusy || !image.generated) return;
    void regeneration.regenerate(image.filename, card.id, saveCharacter);
  };
  const regenerateButton = (image: IllustrationData) => image.generated && <button type="button" className="button secondary" disabled={readOnly || savingOrBusy} onClick={() => regenerateImage(image)}><RefreshCw size={14} />{regeneration.busy ? "재생성 중…" : "재생성"}</button>;
  const summaryMode = compact && !gallery;
  // The outfit tree next to the selected profile shows only the active card's outfits.
  const outfitResource = useIllustrationResource(summaryMode && showProfileTree && card
    ? api.path(`bot_mode/emotion_outfits?${query({ bot: botName, character: characterName, profile: card.id })}`)
    : null);
  // Clicking an outfit opens the large outfit/emotion drill-down for the active card.
  const emotionsResource = useIllustrationResource(summaryMode && showProfileTree && card && selectedOutfit
    ? api.path(`bot_mode/emotion_emotions?${query({ bot: botName, character: characterName, profile: card.id, outfit: selectedOutfit })}`)
    : null);
  const outfitRegeneration = useEmotionOutfitRegeneration(botName, characterName, !!selectedOutfit, () => {
    images.reload(); outfitResource.reload(); emotionsResource.reload(); onReload?.();
    setOutfitMediaRevision(value => value + 1);
  });
  const emotionImageRegeneration = useEmotionImageRegeneration(botName, characterName, !!selectedOutfit, () => {
    outfitResource.reload(); emotionsResource.reload(); onReload?.();
    setOutfitMediaRevision(value => value + 1);
  });
  const emotionBulkGeneration = useEmotionBulkGeneration(botName, characterName, !!selectedOutfit, () => {
    outfitResource.reload(); emotionsResource.reload(); onReload?.();
    setOutfitMediaRevision(value => value + 1);
  });
  // Regenerate one emotion image with the outfit tags saved on the active card.
  const regenerateEmotion = async (emotion: IllustrationData) => {
    if (!card || !selectedOutfit || readOnly) return;
    await emotionImageRegeneration.regenerate(card.id, selectedOutfit, String(emotion.name || ""), outfitTagsFor(savedCard || card, selectedOutfit));
  };
  // Generate every configured emotion preset, or only the ones with no image yet.
  const generateAllEmotions = async (mode: EmotionBulkMode) => {
    if (!card || !selectedOutfit || readOnly) return;
    await emotionBulkGeneration.generate(card.id, selectedOutfit, mode);
  };
  const cancelAllEmotions = async () => {
    if (!card || !selectedOutfit) return;
    await emotionBulkGeneration.cancel(card.id, selectedOutfit);
  };
  // The lightbox shows the exact prompt the emotion image was generated with.
  const loadEmotionPrompt = async (emotion: IllustrationData) => {
    if (!card || !selectedOutfit) return {};
    const result = await api.request(`bot_mode/emotion_image_prompt?${query({
      bot_name: botName, char_name: characterName, profile: card.id, outfit: selectedOutfit, emotion: String(emotion.name || ""),
    })}`);
    return result.prompt || {};
  };
  const versionedMedia = (url: string) => url ? `${url}${url.includes("?") ? "&" : "?"}v=${outfitMediaRevision}` : "";
  // The detail hides the other rows, so the page shrinks while it is open. Remember where the
  // list was and scroll back to it as the rows return, like the asset gallery keeps its place.
  const outfitScroll = useRef<number | null>(null);
  const outfitTimer = useRef<number | null>(null);
  const outfitSettleTimer = useRef<number | null>(null);
  const outfitCarousel = useRef<HTMLDivElement>(null);
  const outfitOpen = !!selectedOutfit && !outfitSlideBack;
  const cancelOutfitSlide = () => {
    if (outfitTimer.current === null) return;
    window.clearTimeout(outfitTimer.current);
    outfitTimer.current = null;
  };
  // The carousel is as tall as the detail while it is open. Drop the inline height the settle used
  // once the detail is gone, so the list is back on its natural height.
  const resetOutfitHeight = () => {
    if (outfitSettleTimer.current !== null) {
      window.clearTimeout(outfitSettleTimer.current);
      outfitSettleTimer.current = null;
    }
    const node = outfitCarousel.current;
    if (!node) return;
    node.style.height = "";
    delete node.dataset.settling;
  };
  // The rows reappear as the track slides back, so the list below the open row is already in its
  // final place. Only the carousel height still differs; animate it down to the row height.
  const settleOutfitHeight = () => {
    const finish = () => { setOutfitSlideBack(false); setSelectedOutfit(""); };
    const node = outfitCarousel.current;
    // Both panes stretch to the track's height, so measure the row itself for the list's height.
    const row = node?.querySelector<HTMLElement>(".emotion-character-row");
    const from = node ? node.getBoundingClientRect().height : 0;
    const to = row ? row.getBoundingClientRect().height : from;
    // The detail is off-screen after the slide, so clipping it down to the row height shows nothing.
    if (!node || Math.abs(from - to) < 1) { finish(); return; }
    node.style.height = `${from}px`;
    node.dataset.settling = "true";
    requestAnimationFrame(() => { node.style.height = `${to}px`; });
    outfitSettleTimer.current = window.setTimeout(() => {
      outfitSettleTimer.current = null;
      finish();
    }, OUTFIT_SETTLE_MS);
  };
  const outfitTagsFor = (source: IllustrationData | null | undefined, label: string): string[] => {
    if (!source || !label) return [];
    const preset = (source.outfit_presets || []).find((item: IllustrationData) =>
      String(item.label || "").trim().toLocaleLowerCase() === label.toLocaleLowerCase());
    return (preset?.tags || []).map((item: IllustrationData) => String(item.tag || "").trim()).filter(Boolean);
  };
  const outfitTagsWith = (source: IllustrationData, label: string, text: string): IllustrationData => {
    const tags = text.split(/[,\n]/).map(tag => tag.trim()).filter(Boolean);
    return {
      ...source,
      profiles: source.profiles.map((item: IllustrationData) => {
        if (item.id !== card?.id) return item;
        const presets: IllustrationData[] = item.outfit_presets || [];
        const index = presets.findIndex((preset: IllustrationData) =>
          String(preset.label || "").trim().toLocaleLowerCase() === label.toLocaleLowerCase());
        // Keep descriptions of unchanged tags; only the text list is edited here.
        const previous = index >= 0 ? (presets[index].tags || []) : [];
        const entries = tags.map(tag => {
          const match = previous.find((entry: IllustrationData) =>
            String(entry.tag || "").trim().toLocaleLowerCase() === tag.toLocaleLowerCase());
          return { ...(match || {}), tag };
        });
        const next = index >= 0
          ? presets.map((preset: IllustrationData, i: number) => i === index ? { ...preset, label: preset.label || label, tags: entries } : preset)
          : [...presets, { label, tags: entries }];
        return { ...item, outfit_presets: next };
      }),
    };
  };
  async function saveDraftCard(next: IllustrationData) {
    const result = await api.request("bot_mode/character_cards", { bot_name: botName, character: characterName, data: next, base });
    setDraft(result.character); setBase(result.character);
    return result.character;
  }
  async function saveOutfitTags(text: string) {
    if (!draft || !card || !selectedOutfit || readOnly) return;
    const next = outfitTagsWith(draft, selectedOutfit, text);
    await outfitTagAction.run(async () => {
      await saveDraftCard(next);
      outfitResource.reload();
    }, "복장 태그를 저장했습니다.");
  }
  async function regenerateOutfit(text: string) {
    if (!draft || !card || !selectedOutfit || readOnly) return;
    const newTags = text.split(/[,\n]/).map(tag => tag.trim()).filter(Boolean);
    const seed = outfitTagsSeed.current.outfit === selectedOutfit
      ? outfitTagsSeed.current.tags
      : outfitTagsFor(savedCard, selectedOutfit);
    const next = outfitTagsWith(draft, selectedOutfit, text);
    const started = await outfitRegeneration.regenerate(card.id, selectedOutfit, seed, newTags, async () => {
      if (JSON.stringify(next) !== JSON.stringify(draft)) await saveDraftCard(next);
    });
    if (started) outfitTagsSeed.current = { outfit: selectedOutfit, tags: newTags };
  }
  // Keep the card's outfit tag pool attached to the folder after a rename.
  const renameOutfitPresetLabel = (source: IllustrationData | null, cardId: string, oldName: string, newName: string) => {
    if (!source) return source;
    return {
      ...source,
      profiles: source.profiles.map((item: IllustrationData) => {
        if (item.id !== cardId || !Array.isArray(item.outfit_presets)) return item;
        return {
          ...item,
          outfit_presets: item.outfit_presets.map((preset: IllustrationData) =>
            String(preset.label || "").trim().toLocaleLowerCase() === oldName.toLocaleLowerCase()
              ? { ...preset, label: newName } : preset),
        };
      }),
    };
  };
  const openOutfitRename = (name: string) => { setRenameOutfitTarget(name); setRenameOutfitName(name); };
  const submitOutfitRename = () => {
    const oldName = renameOutfitTarget;
    const next = renameOutfitName.trim();
    if (!card || !oldName || !next || next === oldName) { setRenameOutfitTarget(""); return; }
    void outfitFolderAction.run(async () => {
      await api.request("bot_mode/emotion_outfits", { action: "rename", bot: botName, character: characterName, profile: card.id, outfit: oldName, new_outfit: next });
      setRenameOutfitTarget("");
      setSelectedOutfit(current => current === oldName ? next : current);
      setDraft(current => renameOutfitPresetLabel(current, card.id, oldName, next));
      setBase(current => renameOutfitPresetLabel(current, card.id, oldName, next));
      outfitResource.reload(); emotionsResource.reload(); images.reload(); onReload?.();
      setOutfitMediaRevision(value => value + 1);
    }, "복장 이름을 변경했습니다.");
  };
  const removeOutfit = () => {
    if (!card || !deleteOutfitTarget) return;
    const name = deleteOutfitTarget.name;
    void outfitFolderAction.run(async () => {
      await api.request("bot_mode/emotion_outfits", { action: "remove", bot: botName, character: characterName, profile: card.id, outfit: name });
      setDeleteOutfitTarget(null);
      setOutfitSlideBack(false);
      setSelectedOutfit(current => current === name ? "" : current);
      outfitResource.reload(); emotionsResource.reload(); images.reload(); onReload?.();
      setOutfitMediaRevision(value => value + 1);
    }, "복장을 삭제했습니다.");
  };
  const openOutfit = (name: string) => {
    cancelOutfitSlide();
    resetOutfitHeight();
    setOutfitSlideBack(false);
    outfitScroll.current = window.scrollY;
    outfitTagsSeed.current = { outfit: name, tags: outfitTagsFor(savedCard, name) };
    setSelectedOutfit(name);
  };
  // Keep the detail pane mounted while the track slides back so the return animates too, then settle.
  const closeOutfit = () => {
    if (!selectedOutfit || outfitSlideBack) return;
    setOutfitSlideBack(true);
    outfitTimer.current = window.setTimeout(() => {
      outfitTimer.current = null;
      settleOutfitHeight();
    }, OUTFIT_SLIDE_MS);
  };
  useEffect(() => () => { cancelOutfitSlide(); resetOutfitHeight(); }, []);
  // The rows come back when the slide starts, so put the page where they were in that same frame.
  useLayoutEffect(() => {
    if (outfitOpen || outfitScroll.current === null) return;
    const top = outfitScroll.current;
    outfitScroll.current = null;
    window.scrollTo(0, top);
  }, [outfitOpen]);
  // Drop the settle's inline height in the same frame the detail unmounts, before it can be painted.
  useLayoutEffect(() => {
    if (selectedOutfit || outfitSlideBack) return;
    resetOutfitHeight();
  }, [selectedOutfit, outfitSlideBack]);
  const changeProfile = (next: number) => { setIndex(next); setDetail(null); cancelOutfitSlide(); resetOutfitHeight(); setOutfitSlideBack(false); setSelectedOutfit(""); };
  const showGallery = summaryMode ? localGallery : embedded ? gallery : localGallery;
  useEffect(() => { if (!showGallery) setSelectedImageNames([]); }, [showGallery]);
  const openImages = () => { if (summaryMode || !embedded || !onOpenImages) setLocalGallery(true); else onOpenImages(); };
  const toggleSelectedImage = (filename: string, checked: boolean) => {
    setSelectedImageNames(current => {
      const visible = current.filter(name => visibleImageSet.has(name));
      return checked
        ? (visible.includes(filename) ? visible : [...visible, filename])
        : visible.filter(name => name !== filename);
    });
  };
  const selectNonRepresentativeImages = () => setSelectedImageNames(visibleNonRepresentativeNames);
  const selectAllVisibleImages = () => setSelectedImageNames(galleryImages.map(item => item.filename));
  const clearSelectedImages = () => setSelectedImageNames([]);
  const requestDeleteImages = (filenames: string[]) => {
    if (!filenames.length || readOnly || savingOrBusy) return;
    uploadAction.clearError();
    setDeleteImages(filenames);
  };
  const confirmDeleteImages = () => {
    if (!deleteImages?.length || readOnly || savingOrBusy) return;
    const targets = deleteImages;
    void uploadAction.run(async () => {
      const payload = targets.length === 1
        ? { bot: botName, character: characterName, filename: targets[0] }
        : { bot: botName, character: characterName, filenames: targets };
      const result = await api.request("bot_mode/delete_image", payload);
      const deletedNames: string[] = Array.isArray(result?.deleted_filenames) ? result.deleted_filenames : targets;
      const failedItems: IllustrationData[] = Array.isArray(result?.failed) ? result.failed : [];
      const deletedSet = new Set(deletedNames);
      if (deletedSet.size) {
        const clean = (value: IllustrationData | null) => value && ({
          ...value,
          profiles: value.profiles.map((profile: IllustrationData) => ({
            ...profile,
            render_overrides: {
              ...profile.render_overrides,
              rep_images: (profile.render_overrides?.rep_images || []).filter((name: string) => !deletedSet.has(name)),
            },
          })),
        });
        setDraft(clean);
        setBase(clean);
        setSelectedImageNames(current => current.filter(name => !deletedSet.has(name)));
        setPreview(current => current && deletedSet.has(current.filename) ? null : current);
      }
      setDeleteImages(null);
      images.reload();
      onReload?.();
      if (failedItems.length) {
        throw new Error(`${deletedNames.length}장을 삭제했지만 ${failedItems.length}장은 삭제하지 못했습니다.`);
      }
    }, targets.length === 1 ? "이미지를 삭제했습니다." : `선택한 이미지 ${targets.length}장을 삭제했습니다.`);
  };
  const loraLabels: Record<string, string> = { face_loras: "얼굴 LoRA", loras: "캐릭터 LoRA", loras_solo: "1인 전용 LoRA", loras_group: "다인 전용 LoRA" };
  const trackedSummary = api.scope !== "emotion" && draft ? summarizeCharacterTrackedState(trackedHistories, characterName, draft.profiles) : null;
  const tagEditor = draft && card && <IllustCharacterTags key={card.id}
    botName={botName} characterName={characterName} card={card} render={render} sharedNegative={draft.shared_character_negative || ""} index={index} references={references} face={face || undefined}
    imagesLoading={!images.data} imagesError={images.error} reloadImages={images.reload} saved={!!savedCard} savedReferences={savedCard?.render_overrides?.rep_images || []}
    readOnly={readOnly} parentDirty={dirty} secondaryBot={secondaryBot} onClose={tagsOnly ? onClose : () => setDetail(null)} onSave={async changes => {
      const next = {
        ...draft,
        profiles: draft.profiles.map((item: IllustrationData) => item.id === card.id ? { ...item, ...changes } : item),
      };
      const result = await api.request("bot_mode/character_cards", { bot_name: botName, character: characterName, data: next, base });
      setDraft(result.character); setBase(result.character);
    }} />;
  const editor = !draft || !card ? <div className="illust-body"><IllustrationLoading error={data?.error || resource.error} retry={onReload || resource.reload} /></div> : <form ref={form} className="illust-character-editor" onSubmit={event => { event.preventDefault(); if (readOnly || savingOrBusy) return; void autosave.retry(); }} onCompositionStart={() => setComposing(true)} onCompositionEnd={() => setComposing(false)}>
      <CharacterImportedLore entries={draft.imported_lore || []} totalCount={Number(draft.imported_lore_count || 0)} botName={botName} characterName={characterName} />
      <div className="illust-card-slots" aria-label={`${characterName} 외형 카드`}>
        <strong>캐릭터 카드</strong>
        {draft.profiles.map((item: IllustrationData, i: number) => {
          const isSelected = index === i;
          const isDefault = item.id === draft.default_visual_profile_id;
          const deletable = isDeletableCard(item, i);
          const cardLabel = String(item.label || "").trim() || `카드 ${i + 1}`;
          return <div key={item.id} className={`illust-card-slot${isSelected ? " is-selected" : ""}${deletable ? " is-deletable" : ""}`}>
            <button type="button" className="illust-card-slot-select" aria-pressed={isSelected} aria-label={`${characterName} 카드 ${i + 1} · ${cardLabel}`} title={cardLabel} disabled={savingOrBusy} onClick={() => { setIndex(i); setDetail(null); }}>{i + 1}{isDefault ? " · 기본" : ""}</button>
            {deletable && <button type="button" className="illust-card-slot-delete" aria-label={`${characterName} 카드 ${i + 1} · ${cardLabel} 삭제`} title={`${i + 1}번 카드 삭제`} disabled={readOnly || savingOrBusy} onClick={() => setDeleteCardId(item.id)}><X size={13} aria-hidden="true" /></button>}
          </div>;
        })}
        <button type="button" className="button" aria-label={`${characterName} 카드 추가`} disabled={readOnly || savingOrBusy || draft.profiles.length >= (data?.max_cards ?? 0)} onClick={() => {
          const profiles = [...draft.profiles, {
            id: `card_${crypto.randomUUID().slice(0, 8)}`, label: `카드 ${draft.profiles.length + 1}`,
            selection_guide: "", visual_context: "", aliases: [], appearance: [], default_outfit: [], skip_lb_extra_batch_refine: false,
            render_overrides: { absolute_tags: "", character_negative: "", eye_prompt: "", eye_tags: "", face_loras: [], face_tags: "", gender_tag: render.gender_tag || "1girl", image_name_tag: "", loras: [], loras_solo: [], loras_group: [], rep_images: [], use_image_name_tag: false, use_profile_embedding: true },
          }]; setDraft({ ...draft, profiles }); setIndex(profiles.length - 1);
        }}><Plus size={14} />카드 추가</button>
      </div>
      <header className="illust-character-heading">
        <div className="illust-actions illust-character-heading-top"><h2>{characterName}</h2>{canRename && <button type="button" className="button secondary small" onClick={() => void flushAndRun(openRename)} disabled={savingOrBusy} aria-label={`${characterName} 캐릭터 이름 변경`}><Pencil size={13} aria-hidden="true" />이름 변경</button>}{npcLifetimeControls}<Badge>{referenceNames.length ? `대표 ${referenceNames.length}/3` : "대표 미설정"}</Badge>{readOnly && <Badge>읽기 전용</Badge>}{onDelete && <button type="button" className="button danger small illust-character-delete-button" aria-label={`${characterName} 캐릭터 삭제`} disabled={readOnly || savingOrBusy} onClick={onDelete}><Trash2 size={13} aria-hidden="true" />캐릭터 삭제</button>}</div>
        <div className="illust-actions">
          {showGallery ? <button type="button" className="button secondary" onClick={() => summaryMode || !embedded ? setLocalGallery(false) : onClose()}><ArrowLeft size={14} />캐릭터로 돌아가기</button> : <button type="button" className="button secondary" onClick={openImages}><Images size={14} />전체 이미지 보기{images.data ? ` · ${allGalleryImages.length}` : ""}</button>}
          <button type="button" className="button secondary" disabled={savingOrBusy} onClick={() => void flushAndRun(() => setDetail("tags"))}>캐릭터 태그 편집</button>
          <label className="field illust-gender-field"><span className="sr-only">{characterName} 성별 태그</span><select required aria-label={`${characterName} 성별 태그`} value={render.gender_tag || "1girl"} disabled={readOnly || busy} onChange={event => updateRender({ gender_tag: event.target.value })}>{[...new Set([...ComfyVisualGuide.genderTags, render.gender_tag].filter(Boolean))].map(value => <option key={value}>{value}</option>)}</select></label>
          {onPersona && <label className="illust-check"><input type="checkbox" checked={persona} disabled={readOnly || busy || personaBusy} onChange={event => onPersona(event.target.checked)} />페르소나</label>}
        </div>
      </header>
      <IllustrationFeedback {...npcLifetimeAction} />
      <div hidden={showGallery}>
        <fieldset className="illust-character-shared-fields" disabled={busy || readOnly}>
          <label className="field">
            <span className="illust-shared-field-label">캐릭터 공통 부정 태그 <Badge tone="lavender">모든 카드 공통</Badge></span>
            <input value={draft.shared_character_negative || ""} placeholder="예: double bun, halo (쉼표로 구분)" onChange={event => setDraft(current => current && ({ ...current, shared_character_negative: event.target.value }))} />
            <span className="field-help">이 캐릭터의 모든 프로필 카드와 새로 추가하는 카드에 자동으로 함께 적용됩니다. 카드별 추가 부정 태그는 ‘캐릭터 태그 편집 &gt; 절대/부정’ 탭에서 설정할 수 있습니다.</span>
          </label>
        </fieldset>
        <fieldset className="illust-card-metadata" disabled={busy || readOnly}>
          <div className="illust-form"><label className="field">카드 이름<input required value={card.label} onChange={event => update({ label: event.target.value })} /></label><label className="field">작중 별칭<textarea rows={3} value={(card.aliases || []).join("\n")} placeholder="한 줄에 별칭 하나" onChange={event => update({ aliases: event.target.value.split("\n") })} /></label></div>
          <label className="field">자연어 선택 기준<textarea rows={7} value={card.selection_guide || ""} onChange={event => update({ selection_guide: event.target.value })} /></label>
          <label className="field">대표 이미지 외형 참고<textarea rows={7} value={card.visual_context || ""} onChange={event => update({ visual_context: event.target.value })} /></label>
        </fieldset>
        {api.scope !== "emotion" && <IllustCharacterTrackedState
          botName={botName}
          characterName={characterName}
          profiles={draft.profiles || []}
          histories={trackedHistories}
          loading={trackedLoading}
          error={trackedError}
          onReload={onReloadTracked}
        />}
        <section className="illust-character-section"><div className="illust-actions"><h3>캐릭터 데이터</h3><button type="button" className="button" onClick={openImages}>대표 이미지 선택</button></div>
          {!images.data ? <IllustrationLoading error={images.error} retry={images.reload} /> : <div className="illust-character-data">
            <div className="illust-face-data"><h4>얼굴</h4>{face ? <><button type="button" className="illust-reference-preview" onClick={() => setPreview(face)}><img src={api.media(face.url)} alt={`${characterName} ${card.label} 얼굴`} loading="lazy" /></button><p className="illust-image-prompt">{face.prompt || "프롬프트 없음"}</p></> : <div className="illust-face-empty">얼굴 이미지 없음</div>}
              <button type="button" className="button secondary small illust-face-crop-button" disabled={readOnly || savingOrBusy || !referenceNames.length}
                onClick={() => void flushAndRun(() => setFaceCropTarget({ character: characterName, visual_card_id: card.id, visual_card_index: index + 1, visual_card_label: card.label }))}><Crop size={14} />수동 자르기</button>
              <p className="field-help">{autosave.error || (dirty ? autosave.inputError : "") ? "카드 저장 오류를 해결한 뒤 다시 시도하세요." : !referenceNames.length ? "대표 이미지를 먼저 선택하세요." : "메인 대표 이미지에서 얼굴 영역을 직접 선택해 저장합니다."}</p>
            </div>
            <div className="illust-representative-data">{references.length ? references.map((item, i) => <article key={item.filename}>
              <h4>{i === 0 ? "메인 대표" : `대표 ${i + 1}`}</h4><button type="button" className="illust-reference-preview" onClick={() => setPreview(item)}><img src={api.media(item.url)} alt={`${characterName} ${card.label} 대표 ${i + 1}`} loading="lazy" /></button>
              <p className="illust-image-prompt">{item.prompt || "프롬프트 없음"}</p>
              <div className="illust-actions">{regenerateButton(item)}<button type="button" className="button" disabled={readOnly || busy || i === 0} onClick={() => updateRender({ rep_images: [item.filename, ...referenceNames.filter(name => name !== item.filename)] })}>메인으로</button><button type="button" className="button" disabled={readOnly || busy} onClick={() => updateRender({ rep_images: referenceNames.filter(name => name !== item.filename) })}>대표 해제</button></div>
            </article>) : <div className="illust-reference-empty"><p>이 카드의 대표 이미지를 선택하세요.</p><button type="button" className="button secondary" onClick={openImages}><Images size={15} />전체 이미지 보기</button></div>}</div>
          </div>}
        </section>
        <section className="illust-character-section"><div className="illust-character-loras">{Object.entries(loraLabels).filter(([key]) => !["loras_solo", "loras_group"].includes(key) || render[key]?.length).map(([key, label]) => <div className="illust-character-lora-group" key={key}>
          <div className="illust-actions"><h3>{label}</h3><button type="button" className="button" disabled={!inventory} onClick={() => setDetail(key)}>{render[key]?.length ? "설정" : "추가"}</button></div>
          {(render[key] || []).length ? <ul>{render[key].map((item: IllustrationData, i: number) => <li key={`${item.lora_path}:${i}`}><strong>{item.name || item.lora_path?.replaceAll("\\", "/").split("/").pop() || "LoRA"}</strong><span>{item.BASE || "ANIMA"} · 강도 {item.strength ?? item.str ?? 1}</span><p>{item.trigger || "트리거 없음"}</p></li>)}</ul> : <p className="field-help">등록된 LoRA 없음</p>}
        </div>)}</div></section>
      </div>
      {showGallery && <section className="illust-character-section illust-form" aria-label={`${characterName} 전체 이미지`}>
        <div className="illust-image-toolbar"><label className="field">이미지 검색<input type="search" value={imageSearch} onChange={event => { setImageSearch(event.target.value); setSelectedImageNames([]); }} placeholder="파일 이름" /></label><span className="field-help">{card.label} · 대표 {referenceNames.length}/3 · 체크한 순서로 적용</span>
          <label className={`button illust-upload ${readOnly || busy ? "disabled" : ""}`}><Upload size={14} />이미지 업로드<input type="file" accept="image/png,image/jpeg,image/webp,image/avif" multiple disabled={busy || readOnly} onChange={event => {
            const files = Array.from(event.target.files || []); event.target.value = "";
            void uploadAction.run(async () => { for (const file of files) { const form = new FormData(); form.set("bot", botName); form.set("character", characterName); form.set("file", file); await api.request("bot_mode/upload", form); } images.reload(); }, "이미지를 업로드했습니다.");
          }} /></label>
        </div>
        {!!allGalleryImages.length && <fieldset className="illust-gallery-selection-bar" disabled={readOnly || savingOrBusy}>
          <legend className="sr-only">이미지 일괄 선택 및 삭제</legend>
          <div className="illust-actions">
            <button type="button" className="button secondary small" disabled={!visibleNonRepresentativeNames.length || allNonRepresentativeSelected} onClick={selectNonRepresentativeImages}>대표 제외 선택</button>
            <button type="button" className="button secondary small" disabled={!galleryImages.length || selectedImages.length === galleryImages.length} onClick={selectAllVisibleImages}>전체 선택</button>
            <button type="button" className="button secondary small" disabled={!selectedImages.length} onClick={clearSelectedImages}>선택 해제</button>
            <span className="illust-gallery-selection-count" role="status">
              {normalizedImageSearch
                ? `검색 ${galleryImages.length}장 중 ${selectedImages.length}장 선택`
                : `전체 ${allGalleryImages.length}장 중 ${selectedImages.length}장 선택`}
              {` · 대표 제외 ${visibleNonRepresentativeNames.length}장`}
            </span>
          </div>
          <button type="button" className="button danger small illust-gallery-bulk-delete" disabled={readOnly || savingOrBusy || !selectedImages.length} onClick={() => requestDeleteImages(selectedImages)}><Trash2 size={14} aria-hidden="true" />선택 삭제{selectedImages.length ? ` · ${selectedImages.length}장` : ""}</button>
        </fieldset>}
        <IllustrationFeedback {...uploadAction} />
        {!images.data ? <IllustrationLoading error={images.error} retry={images.reload} /> : !galleryImages.length ? <Empty title={allGalleryImages.length ? "검색된 이미지가 없습니다" : "등록된 이미지가 없습니다"}>이미지를 업로드하거나 검색어를 바꿔보세요.</Empty> : <div className="illust-character-gallery">{galleryImages.map(item => {
          const selected = referenceNames.indexOf(item.filename);
          const deleteSelected = selectedImageSet.has(item.filename);
          const otherCardRepLabels = (draft?.profiles || []).flatMap((profile: IllustrationData, profileIndex: number) =>
            profileIndex !== index
            && Array.isArray(profile.render_overrides?.rep_images)
            && profile.render_overrides.rep_images.includes(item.filename)
              ? [String(profile.label || "").trim() || `카드 ${profileIndex + 1}`]
              : []
          );
          return <article key={item.filename} className={`illust-gallery-entry${selected >= 0 ? " selected" : ""}${deleteSelected ? " delete-selected" : ""}`}>
            <div className="illust-gallery-entry-top">
              <label className="illust-check illust-gallery-delete-check"><input type="checkbox" aria-label={`${item.filename} 삭제 선택`} checked={deleteSelected} disabled={savingOrBusy || readOnly} onChange={event => toggleSelectedImage(item.filename, event.target.checked)} />선택</label>
              {selected >= 0
                ? <Badge tone="rose">{selected === 0 ? "메인 대표" : `대표 ${selected + 1}`}</Badge>
                : otherCardRepLabels.length > 0
                  ? <span title={`다른 카드 대표: ${otherCardRepLabels.join(", ")}`}><Badge tone="lavender">다른 카드 대표</Badge></span>
                  : null}
            </div>
            <button type="button" className="illust-reference-preview" onClick={() => setPreview(item)}><img src={api.media(item.url)} alt={item.filename} loading="lazy" /></button>
            <label className="illust-check"><input type="checkbox" aria-label={`${item.filename} 대표 이미지`} checked={selected >= 0} disabled={busy || readOnly || (selected < 0 && referenceNames.length >= 3)} onChange={event => {
              const checked = event.target.checked;
              updateRender({ rep_images: checked ? [...referenceNames, item.filename] : referenceNames.filter(name => name !== item.filename) });
              if (checked) setSelectedImageNames(current => current.filter(name => name !== item.filename));
            }} />{selected === 0 ? "메인 대표" : selected > 0 ? `대표 ${selected + 1}` : "대표 이미지"}</label>
            <span title={item.filename}>{item.filename}</span>{regenerateButton(item)}<button type="button" className="button danger" disabled={savingOrBusy || readOnly} onClick={() => requestDeleteImages([item.filename])}>이미지 삭제</button>
          </article>;
        })}</div>}
      </section>}
      <footer className="illust-character-footer">
        <div className="illust-form">
          <IllustrationFeedback {...prepareAction} />
          <IllustrationFeedback {...regeneration} />
          <IllustrationFeedback error={autosave.error || (dirty ? autosave.inputError : "")} />
          {!readOnly && <span role="status"><Badge tone={autosave.error || autosave.inputError ? "rose" : undefined}>{autosave.status}</Badge></span>}
        </div>
        <div className="illust-actions">
          {autosave.error && <button type="button" className="button" disabled={readOnly || savingOrBusy} onClick={() => void autosave.retry()}><RefreshCw size={14} />저장 다시 시도</button>}
          <button type="button" className="button" disabled={readOnly || savingOrBusy || !draft.profiles.some((item: IllustrationData) => item.render_overrides?.rep_images?.length)} onClick={() => void flushAndRun(() => prepareAction.run(async () => { await api.request("illustration/prepare", { bot_name: botName, char_name: characterName }); }, "데이터 패치 작업을 작업 큐에 등록했습니다."))}>데이터 패치 시작</button>
        </div>
      </footer>
      {detail === "tags" && tagEditor}
      {detail && detail !== "tags" && <Modal title={`${characterName} · ${card.label} · ${loraLabels[detail]}`} onClose={() => setDetail(null)} closeDisabled={busy} backgroundable={false} className="illust-character-modal">
        <fieldset className="illust-form" disabled={busy || readOnly}>
          {inventory && <IllustLoras profile="v3" value={render[detail] || []} inventory={inventory} onChange={value => updateRender({ [detail]: value })} character />}
        </fieldset><div className="modal-actions"><span className="field-help">변경한 내용은 자동으로 저장됩니다.</span><button type="button" className="button" onClick={() => setDetail(null)}>닫기</button></div>
      </Modal>}
      {deleteCardTarget && <Modal title="카드 삭제" backgroundable={false} onClose={() => setDeleteCardId(null)}><p><strong>{characterName}</strong>의 <strong>{deleteCardIndex + 1}번 카드{deleteCardLabel !== `카드 ${deleteCardIndex + 1}` ? ` (${deleteCardLabel})` : ""}</strong>를 삭제할까요?</p><div className="modal-actions"><button type="button" className="button" onClick={() => setDeleteCardId(null)}>취소</button><button type="button" className="button danger" disabled={readOnly || savingOrBusy} onClick={() => {
        const removedId = deleteCardTarget.id;
        const removedIndex = deleteCardIndex;
        setDraft(current => current && ({ ...current, profiles: current.profiles.filter((item: IllustrationData) => item.id !== removedId) }));
        setIndex(current => current === removedIndex ? Math.max(0, removedIndex - 1) : current > removedIndex ? current - 1 : current);
        if (index === removedIndex) setDetail(null);
        setDeleteCardId(null);
      }}>카드 삭제</button></div></Modal>}
      {deleteImages && <Modal title={deleteImages.length === 1 ? "이미지 삭제" : "선택한 이미지 삭제"} backgroundable={false} onClose={() => setDeleteImages(null)} closeDisabled={savingOrBusy}>
        <div className="illust-form">
          {deleteImages.length === 1
            ? <p><strong>{deleteImages[0]}</strong> 이미지를 삭제할까요? 삭제 후에는 되돌릴 수 없습니다.</p>
            : <p>선택한 이미지 <strong>{deleteImages.length}장</strong>을 삭제할까요? 삭제 후에는 되돌릴 수 없습니다.</p>}
          {(() => {
            const deletingRepCount = deleteImages.filter(name => allRepresentativeNames.has(name)).length;
            if (!deletingRepCount) return null;
            return <p className="field-error" role="alert">
              {deleteImages.length === 1
                ? "대표 이미지로 설정된 항목입니다. 삭제하면 해당 카드의 대표 설정에서도 해제됩니다."
                : `선택한 항목 중 대표 이미지로 설정된 ${deletingRepCount}장이 포함되어 있습니다. 삭제하면 해당 카드의 대표 설정에서도 해제됩니다.`}
            </p>;
          })()}
          {deleteImages.length > 1 && <ul className="illust-delete-preview-list" aria-label="삭제 대상 이미지 목록">
            {deleteImages.map(filename => <li key={filename}><span>{filename}</span>{allRepresentativeNames.has(filename) && <Badge tone="rose">대표</Badge>}</li>)}
          </ul>}
          <IllustrationFeedback error={uploadAction.error} />
          <div className="modal-actions">
            <button type="button" className="button" disabled={savingOrBusy} onClick={() => setDeleteImages(null)}>취소</button>
            <button type="button" className="button danger" disabled={readOnly || savingOrBusy} onClick={confirmDeleteImages}>{uploadAction.busy ? "삭제 중…" : "삭제 확인"}</button>
          </div>
        </div>
      </Modal>}
    </form>;
  const closeSummaryDetails = () => {
    if (savingOrBusy) return;
    if (!dirty) { setSummaryDetailsOpen(false); setLocalGallery(false); return; }
    void autosave.retry().then(ok => {
      if (ok) { setSummaryDetailsOpen(false); setLocalGallery(false); }
      else setDiscard(true);
    });
  };
  const closeStandaloneModal = () => {
    if (savingOrBusy) return;
    if (!dirty) { onClose(); return; }
    void autosave.retry().then(ok => {
      if (ok) onClose();
      else setDiscard(true);
    });
  };
  const content = <>
    {summaryMode && <IllustrationFeedback {...npcLifetimeAction} />}
    {summaryMode && draft && card ? <IllustCharacterSummary
      characterName={characterName} card={card} render={render} sharedNegative={draft.shared_character_negative || ""} trackedSummary={trackedSummary} index={index} count={draft.profiles.length} isDefault={card.id === draft.default_visual_profile_id} npcLifetimeControls={npcLifetimeControls}
      onRename={canRename ? () => void flushAndRun(openRename) : undefined}
      references={references} imagesLoaded={!!images.data} imagesError={images.error} hasFace={!!face} saved={!!savedCard}
      patch={savedCard?.id === base?.profiles[0]?.id ? patchStatus : patchStatus?.cards?.[card.id]} patchLoading={patchLoading} patchError={patchError}
      readOnly={readOnly} persona={persona} dirty={dirty} busy={savingOrBusy} secondaryBot={secondaryBot} onChangeProfile={changeProfile} onPreview={setPreview}
      onShowDetails={() => setSummaryDetailsOpen(true)} onEnter={onEnter} onDelete={onDelete} onRegenerate={regenerateImage} /> : editor}
    {summaryMode && <IllustrationFeedback {...regeneration} />}
    {summaryMode && summaryDetailsOpen && <Modal title={`${characterName} · ${card?.label || "캐릭터"} · 상세 보기`} onClose={closeSummaryDetails} closeDisabled={savingOrBusy} backgroundable={false} className="illust-character-modal">{editor}</Modal>}
    {faceCropTarget && <IllustPreparationFaceCrop botName={botName} issue={faceCropTarget} title={`${characterName} · ${faceCropTarget.visual_card_label} · 얼굴 수동 자르기`} readOnly={readOnly}
      onClose={() => setFaceCropTarget(null)} onApply={async image => {
        if (readOnly) throw new Error("읽기 전용 상태에서는 얼굴 이미지를 저장할 수 없습니다.");
        setFaceCropBusy(true);
        try {
          await api.request("bot_mode/data_preparation", { action: "card_face_crop", bot_name: botName, character: faceCropTarget.character, visual_card_id: faceCropTarget.visual_card_id, image });
          images.reload(); onReload?.();
        } finally { setFaceCropBusy(false); }
      }} />}
    {preview && <Modal title={preview.filename} onClose={() => setPreview(null)} className="illust-character-modal" backgroundable={false}><img className="illust-asset-preview" src={api.media(preview.url)} alt={preview.filename} /><div className="illust-actions">{regenerateButton(preview)}</div><IllustrationFeedback {...regeneration} /><details className="illust-section"><summary>이미지 프롬프트</summary><p className="illust-text">{preview.prompt || "프롬프트 없음"}</p>{preview.negative && <p className="illust-text">{preview.negative}</p>}</details></Modal>}
    {renameOpen && <Modal title="캐릭터 이름 변경" backgroundable={false} closeDisabled={renameAction.busy} onClose={() => setRenameOpen(false)}>
      <form className="illust-form" onSubmit={event => { event.preventDefault(); submitRename(); }}>
        <label className="field">새 캐릭터 이름<input autoFocus required placeholder="영문, 숫자, _, -, ." value={renameName} disabled={renameAction.busy} onChange={event => setRenameName(event.target.value)} /></label>
        <p className="field-help">캐릭터 폴더와 등록된 이미지가 새 이름으로 함께 이동합니다.</p>
        <IllustrationFeedback error={renameAction.error} message={renameAction.message} />
        <div className="modal-actions"><button type="button" className="button" disabled={renameAction.busy} onClick={() => setRenameOpen(false)}>취소</button><button className="button primary" disabled={renameAction.busy || !renameName.trim()}>{renameAction.busy ? "변경 중…" : "이름 변경"}</button></div>
      </form>
    </Modal>}
    {renameOutfitTarget && <Modal title="복장 이름 변경" backgroundable={false} closeDisabled={outfitFolderAction.busy} onClose={() => setRenameOutfitTarget("")}>
      <form className="illust-form" onSubmit={event => { event.preventDefault(); submitOutfitRename(); }}>
        <p className="field-help">{characterName} · {card?.label || `카드 ${index + 1}`}</p>
        <label className="field">새 복장 이름<input autoFocus required value={renameOutfitName} disabled={outfitFolderAction.busy} onChange={event => setRenameOutfitName(event.target.value)} /></label>
        <p className="field-help">복장 폴더와 하위 감정 이미지가 새 이름으로 함께 이동합니다.</p>
        <IllustrationFeedback error={outfitFolderAction.error} message={outfitFolderAction.message} />
        <div className="modal-actions"><button type="button" className="button" disabled={outfitFolderAction.busy} onClick={() => setRenameOutfitTarget("")}>취소</button><button className="button primary" disabled={outfitFolderAction.busy || !renameOutfitName.trim()}>{outfitFolderAction.busy ? "변경 중…" : "이름 변경"}</button></div>
      </form>
    </Modal>}
    {deleteOutfitTarget && <Modal title="복장 삭제" backgroundable={false} closeDisabled={outfitFolderAction.busy} onClose={() => setDeleteOutfitTarget(null)}>
      <div className="illust-form">
        <p><strong>{deleteOutfitTarget.name}</strong> 복장 폴더와 하위 이미지 {Number(deleteOutfitTarget.count || 0).toLocaleString()}장을 삭제합니다. 되돌릴 수 없습니다.</p>
        <IllustrationFeedback error={outfitFolderAction.error} />
        <div className="modal-actions"><button type="button" className="button" disabled={outfitFolderAction.busy} onClick={() => setDeleteOutfitTarget(null)}>취소</button><button type="button" className="button danger" disabled={outfitFolderAction.busy} onClick={removeOutfit}>삭제 확인</button></div>
      </div>
    </Modal>}
    {discard && <Modal title="편집 닫기" backgroundable={false} onClose={() => setDiscard(false)}><p>저장하지 못한 캐릭터 카드 변경을 버리고 닫을까요?</p><div className="modal-actions"><button type="button" className="button" onClick={() => setDiscard(false)}>계속 편집</button><button type="button" className="button danger" onClick={() => { setDiscard(false); if (summaryMode && summaryDetailsOpen) { setDraft(base); setSummaryDetailsOpen(false); setLocalGallery(false); } else onClose(); }}>변경 버리기</button></div></Modal>}
  </>;
  if (tagsOnly) return tagEditor || <Modal title={`${characterName} · 태그 불러오기`} onClose={onClose} backgroundable={false} className="illust-character-modal"><IllustrationLoading error={data?.error || resource.error} retry={onReload || resource.reload} /></Modal>;
  if (!embedded) return <Modal title={`${characterName} · 캐릭터 편집`} onClose={closeStandaloneModal} closeDisabled={savingOrBusy} className="illust-character-modal">{content}</Modal>;
  const article = <article className={`panel illust-character-row${summaryMode ? " illust-character-summary-card" : ""}`} aria-label={`${characterName} 캐릭터`}>{content}</article>;
  if (!summaryMode || !showProfileTree || !draft || !card) return article;
  const outfitItem = outfitResource.data?.outfits?.find((item: IllustrationData) => item.name === selectedOutfit);
  // Clicking an outfit slides the row sideways while the outfit thumbnail grows into the detail pane.
  return <div ref={outfitCarousel} className={`emotion-character-carousel${outfitOpen ? " is-detail-open" : ""}`}>
    <div className={`emotion-carousel-track${outfitOpen ? " is-detail" : ""}`}>
      <div className="emotion-carousel-pane" aria-hidden={outfitOpen ? true : undefined}>
        <div className="emotion-character-row">
          {article}
          <EmotionProfileTree characterName={characterName} profiles={draft.profiles} index={index} defaultProfileId={draft.default_visual_profile_id || ""} busy={busy}
            thumbnailUrl={profile => {
              const filename = profile.render_overrides?.rep_images?.[0];
              return filename ? api.media(`/api/bot_mode/image/${enc(botName)}/${enc(characterName)}/${enc(filename)}`) : "";
            }}
            outfits={outfitResource.data?.outfits || []}
            outfitsLoading={!!card && !outfitResource.data && !outfitResource.error}
            outfitsError={outfitResource.error}
            outfitThumbnailUrl={outfit => outfit.cover ? api.media(versionedMedia(outfit.cover)) : ""}
            selectedOutfit={selectedOutfit}
            onSelectOutfit={openOutfit}
            onRenameOutfit={openOutfitRename}
            onDeleteOutfit={name => setDeleteOutfitTarget({ name, count: outfitResource.data?.outfits?.find((item: IllustrationData) => item.name === name)?.count || 0 })}
            readOnly={readOnly}
            onChangeProfile={changeProfile} />
        </div>
      </div>
      <div className="emotion-carousel-pane" aria-hidden={outfitOpen ? undefined : true}>
        {selectedOutfit && <EmotionOutfitDetail key={selectedOutfit} context={`${characterName} · ${card.label || `카드 ${index + 1}`}`} outfitName={selectedOutfit}
          outfitCover={outfitItem?.cover ? api.media(versionedMedia(outfitItem.cover)) : ""} outfitCount={outfitItem?.count || 0}
          emotions={emotionsResource.data?.emotions || []}
          emotionsLoading={!emotionsResource.data && !emotionsResource.error}
          emotionsError={emotionsResource.error}
          emotionThumbnailUrl={emotion => emotion.cover ? api.media(versionedMedia(emotion.cover)) : ""}
          outfitTags={outfitTagsFor(card, selectedOutfit)} readOnly={readOnly}
          busy={busy || outfitTagAction.busy} regenerating={outfitRegeneration.busy}
          error={outfitTagAction.error || outfitRegeneration.error}
          message={outfitTagAction.message || outfitRegeneration.message}
          onSaveTags={saveOutfitTags} onRegenerateOutfit={regenerateOutfit}
          regeneratingEmotions={emotionImageRegeneration.emotions} onRegenerateEmotion={regenerateEmotion} loadEmotionPrompt={loadEmotionPrompt}
          emotionRegenerationError={emotionImageRegeneration.error}
          onGenerateAllEmotions={generateAllEmotions}
          onCancelAllEmotions={cancelAllEmotions}
          generatingAllEmotions={emotionBulkGeneration.busy}
          cancellingAllEmotions={emotionBulkGeneration.cancelling}
          bulkEmotionProgress={emotionBulkGeneration.progress}
          bulkEmotionMessage={emotionBulkGeneration.message}
          bulkEmotionError={emotionBulkGeneration.error}
          onRenameOutfit={() => openOutfitRename(selectedOutfit)}
          onDeleteOutfit={() => setDeleteOutfitTarget({ name: selectedOutfit, count: outfitItem?.count || 0 })}
          onBack={closeOutfit} />}
      </div>
    </div>
  </div>;
}


