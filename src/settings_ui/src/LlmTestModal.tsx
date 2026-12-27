import { useEffect, useRef, useState } from "react";
import { ImagePlus, Send, Square, X } from "lucide-react";
import { Badge, Modal } from "./components";
import { isDecisionService, isDecisionSlot, isRisuSlot, llmSp, llmSpProfile, llmSpReasoningSummary, llmSpWorkflow, llmSlotLabel, risuModelModeLabel, type LlmProvider, type LlmSlot } from "./llm";
import { cacheRatio } from "./llmLogs";

type TestImage = { name: string; mime: string; b64: string; size: number };
type DecisionQuestionMode = "noul" | "choice" | "score" | "json";
type TestResult = {
  phase: "idle" | "running" | "done" | "error" | "cancelled";
  text: string; error: string; elapsed: number;
  tokens: number | null; promptTokens: number | null; cachedTokens: number | null; cachedTokensEstimated: boolean; ttft: number | null; tps: number | null;
};
const emptyResult: TestResult = { phase: "idle", text: "", error: "", elapsed: 0, tokens: null, promptTokens: null, cachedTokens: null, cachedTokensEstimated: false, ttft: null, tps: null };

function buildDecisionQuestions(
  mode: DecisionQuestionMode,
  questionKey: string,
  instructions: string,
  trueCriteria: string,
  falseCriteria: string,
  choiceLines: string,
  scoreLines: string,
  rawJson: string,
): { questions: Record<string, Record<string, unknown>> | null; error: string } {
  if (mode === "json") {
    if (!rawJson.trim()) return { questions: null, error: "질문 JSON을 입력하세요." };
    try {
      const parsed = JSON.parse(rawJson);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed) || !Object.keys(parsed).length) {
        return { questions: null, error: "1개 이상의 질문을 담은 JSON 객체를 입력하세요." };
      }
      return { questions: parsed as Record<string, Record<string, unknown>>, error: "" };
    } catch {
      return { questions: null, error: "질문 JSON 문법을 확인하세요." };
    }
  }
  const key = questionKey.trim() || "decision";
  if (!/^[A-Za-z0-9_.-]+$/.test(key)) {
    return { questions: null, error: "질문 키는 영문·숫자·_·.·-만 사용할 수 있습니다." };
  }
  if (!instructions.trim()) {
    return { questions: null, error: "질문 내용(instructions)을 입력하세요." };
  }
  if (mode === "noul") {
    const question: Record<string, unknown> = { type: "noul", instructions: instructions.trim() };
    if (trueCriteria.trim() || falseCriteria.trim()) {
      question.criteria = {
        ...(trueCriteria.trim() ? { true: trueCriteria.trim() } : {}),
        ...(falseCriteria.trim() ? { false: falseCriteria.trim() } : {}),
      };
    }
    return { questions: { [key]: question }, error: "" };
  }
  if (mode === "choice") {
    const entries = choiceLines.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    const criteria: Record<string, string | null> = {};
    for (const line of entries) {
      const separator = line.indexOf(":");
      const optionKey = (separator === -1 ? line : line.slice(0, separator)).trim();
      const optionDesc = separator === -1 ? "" : line.slice(separator + 1).trim();
      if (optionKey) criteria[optionKey] = optionDesc || null;
    }
    if (Object.keys(criteria).length < 2) {
      return { questions: null, error: "선택(choice) 질문은 2개 이상의 선택지를 줄바꿈으로 입력하세요." };
    }
    return { questions: { [key]: { type: "choice", instructions: instructions.trim(), criteria } }, error: "" };
  }
  const levels = scoreLines.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  if (levels.length < 2 || levels.length > 10) {
    return { questions: null, error: "점수(score) 질문은 2~10단계 기준을 줄바꿈으로 입력하세요." };
  }
  return { questions: { [key]: { type: "score", instructions: instructions.trim(), criteria: levels } }, error: "" };
}

function readImage(file: File): Promise<TestImage> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ name: file.name, mime: file.type, size: file.size, b64: String(reader.result).split(",")[1] });
    reader.onerror = () => reject(new Error("이미지 파일을 읽을 수 없습니다."));
    reader.readAsDataURL(file);
  });
}

export function LlmTestModal({ slot, provider, isSaved, revision, onClose }: {
  slot: LlmSlot; provider?: LlmProvider; isSaved: boolean; revision: string; onClose: () => void;
}) {
  const [prompt, setPrompt] = useState("");
  const [decisionState, setDecisionState] = useState("");
  const [questionMode, setQuestionMode] = useState<DecisionQuestionMode>("noul");
  const [questionKey, setQuestionKey] = useState("decision");
  const [instructions, setInstructions] = useState("");
  const [trueCriteria, setTrueCriteria] = useState("");
  const [falseCriteria, setFalseCriteria] = useState("");
  const [choiceLines, setChoiceLines] = useState("");
  const [scoreLines, setScoreLines] = useState("");
  const [questionsJson, setQuestionsJson] = useState("");
  const [images, setImages] = useState<TestImage[]>([]);
  const [imageError, setImageError] = useState("");
  const [readingImages, setReadingImages] = useState(false);
  const [result, setResult] = useState<TestResult>(emptyResult);
  const controller = useRef<AbortController | null>(null);
  const imageInput = useRef<HTMLInputElement>(null);
  const started = useRef(0);
  const running = result.phase === "running";
  const workflow = !!llmSpProfile(slot.id);
  const spWorkflow = workflow ? llmSpWorkflow(slot.local_workflow) : null;
  const risuBridge = isRisuSlot(slot.id);
  const decisionSlot = isDecisionSlot(slot.id) || isDecisionService(provider?.service);
  const specialSlot = workflow || risuBridge;
  const maxImages = decisionSlot ? 4 : workflow ? Math.min(6, llmSp.max_images) : 6;
  const missing = !specialSlot && !provider ? "프로바이더를 선택하세요." : !specialSlot && !slot.model.trim() ? "모델명을 입력하세요." : !isSaved ? "설정이 저장된 후 테스트할 수 있습니다." : "";
  const builtDecision = decisionSlot
    ? buildDecisionQuestions(questionMode, questionKey, instructions, trueCriteria, falseCriteria, choiceLines, scoreLines, questionsJson)
    : { questions: null, error: "" };
  const decisionReady = !decisionSlot || (Boolean(decisionState.trim()) && Boolean(builtDecision.questions));
  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setResult((value) => ({ ...value, elapsed: (performance.now() - started.current) / 1000 })), 250);
    return () => clearInterval(timer);
  }, [running]);

  async function send() {
    if (controller.current || missing || readingImages) return;
    if (decisionSlot ? !decisionReady : !prompt.trim()) return;
    const current = new AbortController();
    controller.current = current;
    started.current = performance.now();
    setResult({ ...emptyResult, phase: "running" });
    let terminal = false;
    try {
      const payload = decisionSlot
        ? {
            target: slot.id,
            prompt: "",
            decision: { state: decisionState, questions: builtDecision.questions },
            images: images.map(({ b64, mime }) => ({ b64, mime })),
          }
        : {
            target: slot.id,
            prompt,
            images: images.map(({ b64, mime }) => ({ b64, mime })),
          };
      const response = await fetch("/api/setting/llm/test", {
        method: "POST", signal: current.signal, cache: "no-store",
        headers: { "Content-Type": "application/json", "X-Comfy-Settings": "1", "X-Comfy-Settings-Schema": "2", "If-Match": revision },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        throw new Error(error?.error || `테스트 요청에 실패했습니다. (HTTP ${response.status})`);
      }
      if (!response.body) throw new Error("응답을 읽을 수 없습니다.");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      try {
        while (true) {
          const chunk = await reader.read();
          buffer += decoder.decode(chunk.value, { stream: !chunk.done });
          let end: number;
          while ((end = buffer.indexOf("\n\n")) !== -1) {
            const frame = buffer.slice(0, end);
            buffer = buffer.slice(end + 2);
            const data = frame.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trim()).join("\n");
            if (!data) continue;
            const event = JSON.parse(data);
            if (event.type === "delta") {
              setResult((value) => ({ ...value, text: value.text + (event.text || ""), ttft: value.ttft ?? event.ttft ?? (performance.now() - started.current) / 1000 }));
            } else if (event.type === "done") {
              terminal = true;
              setResult((value) => ({ ...value, phase: "done", text: event.text, elapsed: event.elapsed,
                tokens: event.completion_tokens ?? null, promptTokens: event.prompt_tokens ?? null, cachedTokens: event.cached_tokens ?? null, cachedTokensEstimated: Boolean(event.cached_tokens_estimated), ttft: event.ttft ?? value.ttft, tps: event.tps ?? null }));
            } else if (event.type === "error") {
              terminal = true;
              setResult((value) => ({ ...value, phase: "error", error: event.error || "LLM 테스트에 실패했습니다." }));
            } else if (event.type === "cancelled") {
              terminal = true;
              setResult((value) => ({ ...value, phase: "cancelled" }));
            }
          }
          if (chunk.done) break;
        }
      } finally {
        reader.releaseLock();
      }
      if (!terminal) throw new Error("응답 연결이 중간에 끊겼습니다. 다시 테스트하세요.");
    } catch (error) {
      setResult((value) => ({ ...value, phase: current.signal.aborted ? "cancelled" : "error",
        error: current.signal.aborted ? "" : error instanceof Error ? error.message : "테스트 요청에 실패했습니다." }));
    } finally {
      if (controller.current === current) controller.current = null;
    }
  }

  return <Modal title={`${llmSlotLabel(slot.id)} 테스트`} onClose={onClose} working={running || readingImages}>
    <form className="form-stack" onSubmit={(event) => { event.preventDefault(); void send(); }}>
      <div className="llm-test-summary"><strong>{workflow ? "ComfyUI 워크플로우" : risuBridge ? "RisuAI 플러그인 브리지" : provider?.name || "프로바이더 미선택"}</strong><span>{spWorkflow ? `${spWorkflow.workflow_name} · ${llmSpReasoningSummary(slot)}` : risuBridge ? (slot.model.trim() || risuModelModeLabel(slot.risu_model_mode)) : slot.model || "모델 미설정"}</span><Badge>{decisionSlot ? "System One" : slot.stream ? "스트리밍" : "단일 응답"}</Badge></div>
      {decisionSlot ? <>
        <label className="field">평가 대상 (state)
          <textarea value={decisionState} onChange={(event) => setDecisionState(event.target.value)} placeholder="판단할 텍스트나 JSON 상태를 입력하세요" maxLength={32768} disabled={running} />
        </label>
        <div className="llm-fields">
          <label className="field">질문 유형
            <select value={questionMode} disabled={running} onChange={(event) => setQuestionMode(event.target.value as DecisionQuestionMode)}>
              <option value="noul">예/아니오 (noul)</option>
              <option value="choice">선택 (choice)</option>
              <option value="score">점수 (score)</option>
              <option value="json">직접 JSON 입력 (questions)</option>
            </select>
          </label>
          {questionMode !== "json" && <label className="field">질문 키
            <input value={questionKey} disabled={running} onChange={(event) => setQuestionKey(event.target.value)} placeholder="decision" maxLength={128} />
          </label>}
        </div>
        {questionMode === "json" ? (
          <label className="field">질문 JSON (questions)
            <textarea className="llm-json" value={questionsJson} disabled={running} spellCheck={false}
              onChange={(event) => setQuestionsJson(event.target.value)}
              placeholder='{"urgent": {"type": "noul", "instructions": "Does this require immediate attention?"}}' />
          </label>
        ) : <>
          <label className="field">질문 내용 (instructions)
            <input value={instructions} disabled={running} onChange={(event) => setInstructions(event.target.value)} placeholder="판단 모델에게 물을 질문을 입력하세요" />
          </label>
          {questionMode === "noul" && <div className="llm-fields">
            <label className="field">true 기준 (선택)
              <input value={trueCriteria} disabled={running} onChange={(event) => setTrueCriteria(event.target.value)} placeholder="비워두면 질문 내용만으로 판단" />
            </label>
            <label className="field">false 기준 (선택)
              <input value={falseCriteria} disabled={running} onChange={(event) => setFalseCriteria(event.target.value)} placeholder="비워두면 질문 내용만으로 판단" />
            </label>
          </div>}
          {questionMode === "choice" && <label className="field">선택지 (한 줄에 &quot;키: 설명&quot; 형식, 최소 2개)
            <textarea value={choiceLines} disabled={running} onChange={(event) => setChoiceLines(event.target.value)} placeholder={"billing: 결제 및 환불 문의\nbug: 소프트웨어 오류"} />
          </label>}
          {questionMode === "score" && <label className="field">점수 기준 (낮은 단계부터 한 줄씩, 2~10단계)
            <textarea value={scoreLines} disabled={running} onChange={(event) => setScoreLines(event.target.value)} placeholder={"영향 없음\n경미함\n심각함\n치명적"} />
          </label>}
        </>}
      </> : (
        <label className="field">테스트 메시지<textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="테스트할 메시지를 입력하세요" maxLength={32768} disabled={running} /></label>
      )}
      <div className="llm-test-actions">
        <button type="button" className="button secondary" disabled={running || readingImages} onClick={() => imageInput.current?.click()}><ImagePlus size={15} />{readingImages ? "이미지 읽는 중…" : "이미지 추가"}</button>
          <input ref={imageInput} hidden type="file" aria-label="테스트 이미지 추가" accept="image/png,image/jpeg,image/webp" multiple={maxImages > 1} disabled={running || readingImages} onChange={async (event) => {
            const files = Array.from(event.target.files || []); event.target.value = "";
            if (!files.length) return;
            if (images.length + files.length > maxImages || images.reduce((sum, image) => sum + image.size, 0) + files.reduce((sum, file) => sum + file.size, 0) > 8 * 1024 * 1024) {
              setImageError(`이미지는 최대 ${maxImages}장, 합계 8MB까지 추가할 수 있습니다.`); return;
            }
            if (files.some((file) => !["image/png", "image/jpeg", "image/webp"].includes(file.type))) { setImageError("PNG, JPEG, WebP 이미지를 선택하세요."); return; }
            setImageError(""); setReadingImages(true);
            try { const added = await Promise.all(files.map(readImage)); setImages((value) => [...value, ...added]); }
            catch (error) { setImageError(error instanceof Error ? error.message : "이미지 파일을 읽을 수 없습니다."); }
            finally { setReadingImages(false); }
          }} />
        {running ? <button key="stop" type="button" className="button danger" onClick={(event) => { event.preventDefault(); controller.current?.abort(); }}><Square size={14} />중지</button> :
          <button key="send" type="submit" className="button primary" disabled={!!missing || readingImages || (decisionSlot ? !decisionReady : !prompt.trim())}><Send size={15} />전송</button>}
      </div>
      {!!images.length && <ul className="llm-test-images">{images.map((image, index) => <li key={`${index}-${image.name}`}><span>{image.name}</span><button type="button" className="icon-button" aria-label={`${image.name} 제외`} disabled={running} onClick={() => setImages((value) => value.filter((_, item) => item !== index))}><X size={14} /></button></li>)}</ul>}
      {(missing || imageError || (decisionSlot && decisionState.trim() && builtDecision.error)) && <p className="llm-field-error" role="status">{missing || imageError || builtDecision.error}</p>}
      <div className="llm-test-stats"><span role="status">{{ idle: "대기", running: "응답 중…", done: "완료", error: "실패", cancelled: "중지됨" }[result.phase]}</span><span>경과 {result.elapsed.toFixed(1)}초</span><span title={result.cachedTokens != null && result.cachedTokensEstimated ? "프로바이더가 실제 캐시 토큰 수를 반환하지 않아 직전 호출과의 state 앞부분(프리픽스) 일치 비율로 추정한 값입니다." : undefined}>입력 {result.promptTokens ?? "—"}{result.cachedTokens != null ? ` · 캐시 ${result.cachedTokensEstimated ? "약 " : ""}${result.cachedTokens.toLocaleString("ko-KR")}${cacheRatio(result.cachedTokens, result.promptTokens)}` : ""} · 출력 {result.tokens ?? "—"} 토큰</span><span>첫 응답 {result.ttft === null ? "—" : `${result.ttft.toFixed(2)}초`}</span><span>{result.tps === null ? "—" : result.tps.toFixed(1)} 토큰/초</span></div>
      <pre className="llm-test-output" aria-label="테스트 응답" tabIndex={0}>{result.text || (running ? "응답을 기다리고 있습니다." : "테스트 응답이 여기에 표시됩니다.")}</pre>
      {result.error && <p className="llm-field-error" role="alert">{result.error}</p>}
    </form>
  </Modal>;
}
