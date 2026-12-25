import { useEffect, useRef, useState } from "react";
import { Sparkles } from "lucide-react";
import { TagTextarea } from "./TagTextarea";
import { IllustrationFeedback } from "./IllustBackups";
import { useBotApi, useBotResource } from "./BotApiScope";
import { enc } from "./illustration";
import "./illust-secondary-bot.css";

type Candidate = { id: number; tag: string; description: string };
type Result = { tag: string; candidates: Candidate[]; source: string; reason: string; warning?: string };

export function IllustSecondaryBot({ botName, characterName, cardLabel, appearance, genderTag = "", nameTag, enabled, readOnly, onChange, onBusyChange }: {
  botName: string; characterName: string; cardLabel: string; appearance: string; genderTag?: string;
  nameTag: string; enabled: boolean; readOnly: boolean;
  onChange: (tag: string, enabled: boolean) => void; onBusyChange?: (busy: boolean) => void;
}) {
  const api = useBotApi();
  const secondarySettings = useBotResource(`bot_mode/secondary_settings?bot_name=${enc(botName)}`);
  const [name, setName] = useState(characterName);
  const [work, setWork] = useState("");
  const [workSeeded, setWorkSeeded] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    if (workSeeded || !secondarySettings.data) return;
    const defaultWork = secondarySettings.data.secondary_mode === "single"
      ? String(secondarySettings.data.secondary_work_title || "").trim()
      : "";
    if (defaultWork && !work) setWork(defaultWork);
    setWorkSeeded(true);
  }, [secondarySettings.data, workSeeded, work]);
  useEffect(() => {
    onBusyChange?.(busy);
  }, [busy, onBusyChange]);
  useEffect(() => () => {
    controller.current?.abort();
    onBusyChange?.(false);
  }, [onBusyChange]);

  async function findTag() {
    if (readOnly || controller.current || !name.trim()) return;
    const request = new AbortController();
    controller.current = request;
    setBusy(true); setError(""); setMessage(""); setResult(null);
    try {
      const response = await api.request("bot_mode/suggest_name_tag", {
        character: name.trim(), work: work.trim(), bot: botName, card_label: cardLabel,
        appearance: appearance.slice(0, 2000), gender_tag: genderTag.trim(),
      }, request.signal);
      if (request.signal.aborted) return;
      const next = response as Result;
      setResult(next);
      if (next.tag && next.candidates.some(item => item.tag === next.tag)) {
        onChange(next.tag, true);
        setMessage("찾은 태그를 입력하고 이름 태그 사용을 켰습니다. 확인 후 카드에 저장하세요.");
      } else {
        setMessage("기존 입력값을 유지했습니다. 작품명을 보충하거나 아래 후보에서 직접 선택하세요.");
      }
    } catch (e) {
      if (!request.signal.aborted) setError((e as Error).message);
    } finally {
      if (!request.signal.aborted) { controller.current = null; setBusy(false); }
    }
  }
  const disabled = readOnly || busy;
  const sourceDate = result?.source.match(/\d{4}-\d{2}-\d{2}/)?.[0];
  return <section className="illust-tag-secondary-panel illust-form" aria-label="2차봇 설정">
    <p className="field-help">캐릭터 이름으로 단부루 이름 태그를 찾습니다. 동명이인은 작품명을 함께 입력하세요. 대표 이미지는 필요하지 않습니다.</p>
    <label className="field"><span>검색할 캐릭터 이름</span><input value={name} maxLength={200} disabled={disabled} onChange={event => { setName(event.target.value); setResult(null); }} /></label>
    <label className="field"><span>작품명 · 선택 사항</span><input value={work} maxLength={200} placeholder="예: 블루 아카이브" disabled={disabled} onChange={event => { setWork(event.target.value); setResult(null); }} /></label>
    <button type="button" className="button primary" disabled={disabled || !name.trim()} onClick={() => void findTag()}><Sparkles size={14} />{busy ? "단부루 이름 태그 찾는 중…" : "단부루 이름 태그 자동 찾기"}</button>
    <div aria-live="polite"><IllustrationFeedback error={error} message={message} />
      {result?.warning && <p className="field-help" role="status">{result.warning}</p>}
      {result?.reason && <p>{result.reason}</p>}
    </div>
    {!!result?.candidates.length && <div className="illust-secondary-candidates" role="group" aria-label="단부루 캐릭터 태그 후보">
      {result.candidates.map(item => <button key={item.id} type="button" className={`button ${nameTag === item.tag ? "primary" : "secondary"}`} aria-pressed={nameTag === item.tag} disabled={disabled} onClick={() => {
        onChange(item.tag, true); setMessage("선택한 태그를 입력했습니다. 확인 후 카드에 저장하세요.");
      }}><strong>{item.tag}</strong><span>{item.description || "설명 없음"}</span></button>)}
    </div>}
    <p className="field-help">로컬 단부루 사전{sourceDate ? ` (${sourceDate})` : ""}에서 검색합니다. 확인되지 않은 태그는 직접 입력할 수 있습니다.</p>
    <label className="illust-check"><input type="checkbox" checked={enabled} disabled={disabled} onChange={event => onChange(nameTag, event.target.checked)} />이미지 이름 태그 사용</label>
    <TagTextarea label="이미지 이름 태그" ariaLabel="이미지 이름 태그" value={nameTag} onChange={next => onChange(next, !next.trim() && enabled ? false : enabled)} rows={2} disabled={disabled} />
    <p className="field-help">{!nameTag.trim() ? "비워 두고 저장하면 이미지 이름 태그 사용이 해제됩니다. " : ""}단부루 표준 <code>이름 (작품명)</code> 형식으로 입력합니다. 이미지의 CHAR에서만 적용하며, NAME·SPEAK에는 적용하지 않습니다.</p>
  </section>;
}
