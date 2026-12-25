import { useEffect, useRef, useState } from "react";
import { RefreshCw, Tag } from "lucide-react";
import { Badge, Modal, Panel } from "./components";
import { IllustrationFeedback, IllustrationLoading } from "./IllustBackups";
import { enc, notifyBotSecondarySettingsChanged, type IllustrationData } from "./illustration";
import { useBotApi, useBotResource } from "./BotApiScope";
import { useWorkflowAutosave } from "./useWorkflowAutosave";
import "./illust-secondary-bot.css";

const standardGenres = [
  "",
  "Medieval fantasy",
  "Modern",
  "Modern fantasy",
  "Cyberpunk",
  "Steampunk",
  "Sci-fi / Space",
  "Wuxia",
  "Eastern fantasy",
  "Historical",
  "Post-apocalyptic",
];

export const secondaryBotSettingsTitle = (botName: string) => `${botName} · 2차봇 설정`;

type SecondaryDraft = {
  bot_type: "original" | "secondary";
  secondary_mode: "single" | "crossover";
  secondary_work_title: string;
  secondary_crossover_works: string;
  secondary_crossover_background: string;
};

const toDraft = (data: IllustrationData): SecondaryDraft => ({
  bot_type: data.bot_type === "secondary" ? "secondary" : "original",
  secondary_mode: data.secondary_mode === "crossover" ? "crossover" : "single",
  secondary_work_title: String(data.secondary_work_title || ""),
  secondary_crossover_works: String(data.secondary_crossover_works || ""),
  secondary_crossover_background: String(data.secondary_crossover_background || ""),
});

export function IllustSecondaryBotSettings({ botName, readOnly, onClose, onSaved, onOpenNameTags }: {
  botName: string;
  readOnly: boolean;
  onClose: () => void;
  onSaved?: () => void;
  onOpenNameTags?: () => void;
}) {
  const api = useBotApi();
  const resource = useBotResource(`bot_mode/secondary_settings?bot_name=${enc(botName)}`);
  const [draft, setDraft] = useState<SecondaryDraft | null>(null);
  const [base, setBase] = useState<SecondaryDraft | null>(null);
  const [customBg, setCustomBg] = useState(false);
  const [composing, setComposing] = useState(false);
  const [transitioning, setTransitioning] = useState(false);
  const form = useRef<HTMLFormElement>(null);

  useEffect(() => {
    if (!resource.data) return;
    const loaded = toDraft(resource.data);
    setDraft(loaded);
    setBase(loaded);
    if (loaded.secondary_crossover_background && !standardGenres.includes(loaded.secondary_crossover_background)) {
      setCustomBg(true);
    }
  }, [resource.data]);

  const valueKey = draft ? JSON.stringify(draft) : "";
  const dirty = !!draft && !!base && JSON.stringify(draft) !== JSON.stringify(base);
  const autosave = useWorkflowAutosave({
    label: secondaryBotSettingsTitle(botName),
    modalTitle: secondaryBotSettingsTitle(botName),
    value: valueKey,
    dirty,
    form,
    delay: 800,
    paused: composing || readOnly,
    validation: readOnly ? "읽기 전용 상태에서는 변경 내용을 저장할 수 없습니다." : "",
    save: async () => {
      if (!draft) return;
      const sent = { ...draft };
      const saved = await api.request("bot_mode/secondary_settings", {
        bot_name: botName,
        ...sent,
      });
      const next = toDraft(saved);
      setBase(next);
      if (api.scope === "illust" && saved) notifyBotSecondarySettingsChanged(botName, saved);
      onSaved?.();
    },
  });

  async function finish(next: () => void) {
    if (autosave.busy || transitioning) return;
    setTransitioning(true);
    try {
      if (await autosave.retry()) next();
    } finally {
      setTransitioning(false);
    }
  }

  if (!draft) {
    return <Modal title={secondaryBotSettingsTitle(botName)} onClose={onClose} className="illust-character-modal">
      <IllustrationLoading error={resource.error} retry={resource.reload} />
    </Modal>;
  }

  const disabled = readOnly || transitioning;
  const bgInStandard = standardGenres.includes(draft.secondary_crossover_background);

  return <Modal
    title={secondaryBotSettingsTitle(botName)}
    onClose={() => void finish(onClose)}
    closeDisabled={autosave.busy || transitioning}
    className="illust-character-modal"
  >
    <Panel
      title="2차봇 설정"
      aside={<span role="status"><Badge tone={autosave.error || autosave.inputError ? "rose" : undefined}>{autosave.status}</Badge></span>}
    >
      <div className="illust-body illust-form">
        <p className="field-help">
          이 봇의 원작 유형과 작품명을 한 곳에서 관리합니다. 저장한 값은 이름 태그 일괄 설정, 로어북 기반 분석, 2차 삽화·2차 만화 출력 모드에 자동 연동됩니다.
        </p>
        <p className="field-help">
          2차 오케스트레이션(작품 배경 지침·단부루 이름 태그 후보 매칭)은 <strong>삽화 프롬프트 설정 → 파이프라인 → 출력 모드</strong>가 <strong>2차 삽화</strong> 또는 <strong>2차 만화</strong>일 때 실행됩니다.
        </p>
        <form
          ref={form}
          className="illust-form"
          onSubmit={event => { event.preventDefault(); if (!disabled) void autosave.retry(); }}
          onCompositionStart={() => setComposing(true)}
          onCompositionEnd={() => setComposing(false)}
        >
          <fieldset className="illust-form" disabled={disabled}>
            <label className="field">
              <span>작품 유형</span>
              <select
                value={draft.secondary_mode}
                onChange={event => setDraft({
                  ...draft,
                  secondary_mode: event.target.value === "crossover" ? "crossover" : "single",
                })}
              >
                <option value="single">단일 작품</option>
                <option value="crossover">크로스오버</option>
              </select>
            </label>

            {draft.secondary_mode === "single" ? <>
              <label className="field">
                <span>작품명</span>
                <input
                  value={draft.secondary_work_title}
                  maxLength={200}
                  placeholder="원작명 · 필요하면 시리즈나 편까지 입력 (예: 블루 아카이브)"
                  onChange={event => setDraft({ ...draft, secondary_work_title: event.target.value })}
                />
              </label>
              <p className="field-help">
                LLM이 알고 있는 작품의 세계관·시대·건축·기술 수준을 배경 묘사에 참고하며, 캐릭터 태그와 별도로 작품 태그 규칙을 적용합니다. 비워 두어도 저장되지만, 단일 작품 2차 오케스트레이션을 쓰려면 작품명을 입력하세요.
              </p>
            </> : <>
              <label className="field">
                <span>배경 장르 · 선택 사항</span>
                <select
                  value={customBg || !bgInStandard ? "__custom__" : draft.secondary_crossover_background}
                  onChange={event => {
                    const isCustom = event.target.value === "__custom__";
                    setCustomBg(isCustom);
                    if (!isCustom) {
                      setDraft({ ...draft, secondary_crossover_background: event.target.value });
                    }
                  }}
                >
                  {standardGenres.map(genre => <option key={genre} value={genre}>{genre || "Not specified"}</option>)}
                  <option value="__custom__">Custom</option>
                </select>
              </label>
              {(customBg || !bgInStandard) && <label className="field">
                <span>사용자 지정 배경 장르</span>
                <input
                  value={draft.secondary_crossover_background}
                  maxLength={200}
                  placeholder="예: 학원 도시, 차원 교차 판타지"
                  onChange={event => setDraft({ ...draft, secondary_crossover_background: event.target.value })}
                />
              </label>}
              <label className="field">
                <span>주요 등장 작품 · 선택 사항</span>
                <input
                  value={draft.secondary_crossover_works}
                  maxLength={600}
                  placeholder="예: 블루 아카이브, 동방 프로젝트, 원신 (쉼표로 구분)"
                  onChange={event => setDraft({ ...draft, secondary_crossover_works: event.target.value })}
                />
              </label>
              <p className="field-help">
                비워 두면 자유 크로스오버로 동작합니다. 입력한 배경 장르와 주요 등장 작품은 배경 참고와 동명이인 판별 힌트로만 사용하며, 배경 프롬프트에 작품명 태그를 강제로 넣지 않습니다.
              </p>
            </>}

            <div className="illust-secondary-policy-note">
              <strong>프롬프트 이름·외형 규칙</strong>
              <p className="field-help">
                이미지 이름 태그가 켜진 캐릭터는 <strong>단부루 이름 태그(이름 (작품명)) + 외형 태그</strong>를 함께 전달합니다. 이름 태그가 꺼진 오리지널·잡캐릭은 외형 태그만 전달하고 카드 저장명을 프롬프트에 삽입하지 않습니다.
              </p>
            </div>

            <IllustrationFeedback error={autosave.error || (dirty ? autosave.inputError : "")} />
            {autosave.error && <div className="illust-actions">
              <button type="button" className="button" disabled={autosave.busy} onClick={() => void autosave.retry()}>
                <RefreshCw size={14} />저장 다시 시도
              </button>
            </div>}
          </fieldset>
        </form>
        <div className="modal-actions">
          {onOpenNameTags && <button type="button" className="button secondary" disabled={disabled || autosave.busy} onClick={() => void finish(onOpenNameTags)}>
            <Tag size={14} />이름 태그 일괄 설정 열기
          </button>}
          <button type="button" className="button primary" disabled={autosave.busy || transitioning} onClick={() => void finish(onClose)}>닫기</button>
        </div>
      </div>
    </Panel>
  </Modal>;
}
