import { useId, useState } from "react";
import { HeartHandshake, LoaderCircle, Send, ShieldCheck } from "lucide-react";
import reportAngelJoyful from "./assets/report-angel-joyful.webp";
import reportAngelProud from "./assets/report-angel-proud.webp";
import { Badge, Modal } from "./components";
import { IllustrationFeedback, IllustrationLoading } from "./IllustBackups";
import { flowStatusLabels } from "./IllustrationFlowHistory";
import { enc, illustrationRequest, query, useIllustrationAction, useIllustrationResource, type IllustrationData } from "./illustration";

export type IllustrationReportTarget =
  | { kind: "backup"; name: string }
  | { kind: "flow"; runId: string; flowLabel?: string; nodeId?: string; nodeLabel?: string };

const REPORT_MODE_LABELS: Record<string, string> = {
  anima: "ANIMA 삽화",
  moss: "MOSS 삽화",
  manga_moss: "MOSS 만화",
  manga_anima: "ANIMA 만화",
  composite: "합성 삽화",
  keyvis: "대표 이미지",
};

function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatProblemNode(entry: IllustrationData): string {
  const statusLabel = flowStatusLabels[entry.status] || entry.status || "";
  const parts: string[] = [];
  if (statusLabel) parts.push(statusLabel);
  if (Number(entry.failure_count) > 0) parts.push(`실패 ${entry.failure_count}회`);
  if (Number(entry.warning_count) > 0) parts.push(`경고 ${entry.warning_count}건`);
  if (Number(entry.diagnostic_count) > 0) parts.push(`복호화 진단 ${entry.diagnostic_count}건`);
  return `${entry.label || entry.node_id}${parts.length ? ` (${parts.join(" · ")})` : ""}`;
}

function formatTransportSetting(entry: IllustrationData): string {
  const parts = [
    entry.slot ? `[${entry.slot}]` : "",
    [entry.service, entry.model].filter(Boolean).join(" / "),
    entry.gemini_base64 ? "Base64 ON" : "Base64 OFF",
    entry.pdf_prompt
      ? `토큰 절약 ON (${entry.pdf_prompt_format === "image" ? "이미지" : "PDF"})`
      : "토큰 절약 OFF",
    entry.reasoning_effort ? `추론 ${entry.reasoning_effort}` : "",
  ].filter(Boolean);
  return parts.join(" · ");
}

export function IllustrationReportModal({ target, onClose }: { target: IllustrationReportTarget; onClose: () => void }) {
  const isFlow = target.kind === "flow";
  const previewPath = isFlow
    ? target.nodeId
      ? `illustration_flow/${enc(target.runId)}/report?${query({ node: target.nodeId })}`
      : `illustration_flow/${enc(target.runId)}/report`
    : `backups/${enc(target.name)}/report`;
  const preview = useIllustrationResource(previewPath);
  const action = useIllustrationAction();
  const [reportReason, setReportReason] = useState("");
  const [submittedStatus, setSubmittedStatus] = useState<"" | "accepted" | "duplicate">("");
  const [submittedId, setSubmittedId] = useState("");
  const reasonId = useId();
  const faqHeadingId = useId();
  const data = preview.data;
  const summary = data?.summary;
  const canSubmit = !!data?.can_report && !action.busy && !submittedStatus;
  const modalTitle = isFlow ? "삽화 흐름 제보" : "삽화 제보";

  async function submitReport() {
    if (!canSubmit) return;
    await action.run(async () => {
      const path = isFlow
        ? `illustration_flow/${enc(target.runId)}/report`
        : `backups/${enc(target.name)}/report`;
      const body = isFlow
        ? { report_reason: reportReason.trim(), ...(target.nodeId ? { node_id: target.nodeId } : {}) }
        : { report_reason: reportReason.trim() };
      const result = await illustrationRequest(path, body);
      if (result.status === "duplicate") {
        setSubmittedStatus("duplicate");
        setSubmittedId("");
      } else {
        setSubmittedStatus("accepted");
        setSubmittedId(String(result.report_id || ""));
      }
    }, "");
  }

  if (submittedStatus) {
    return <Modal title={modalTitle} onClose={onClose} backgroundable={false} className="illust-report-modal illust-report-modal-complete">
      <div className="illust-report-complete" role="status" aria-live="polite">
        <div className="illust-report-complete-portrait">
          <img src={reportAngelProud} alt="엄지를 치켜들고 윙크하는 엔젤" width={176} height={176} decoding="async" />
        </div>
        <h3 className="illust-report-complete-title"><HeartHandshake size={20} aria-hidden="true" />협조 감사합니다!</h3>
        <p className="illust-report-complete-text">
          {submittedStatus === "duplicate"
            ? "이미 동일한 내용의 제보가 접수되어 있어 중복 저장 없이 확인되었습니다."
            : isFlow
              ? "보내주신 흐름 제보는 막히는 단계와 응답 오류를 고쳐 더 안정적으로 삽화가 나오도록 개선하는 데 소중하게 활용하겠습니다."
              : "보내주신 제보는 다양한 채팅 스타일에 더 잘 맞는 디테일 프롬프트를 다듬는 데 소중하게 활용하겠습니다."}
        </p>
        {submittedId && <Badge tone="lavender">접수 번호 · {submittedId}</Badge>}
        <div className="illust-report-complete-actions">
          <button type="button" className="button primary" onClick={onClose}>닫기</button>
        </div>
      </div>
    </Modal>;
  }

  const flowLabel = isFlow ? (summary?.flow_label || target.flowLabel || target.runId) : "";
  const focusNodeLabel = isFlow ? (summary?.focus_node_label || target.nodeLabel || "") : "";
  const focusNodeStatus = isFlow ? (summary?.focus_node_status || "") : "";
  const problemNodes: IllustrationData[] = isFlow && Array.isArray(summary?.problem_nodes) ? summary.problem_nodes : [];
  const transportSettings: IllustrationData[] = isFlow && Array.isArray(summary?.llm_transport_settings) ? summary.llm_transport_settings : [];
  const uniqueCallNames: string[] = Array.from(new Set((summary?.detail_call_names || []).filter(Boolean)));

  return <Modal title={modalTitle} onClose={onClose} closeDisabled={action.busy} backgroundable={false} className="illust-report-modal">
    <form className="illust-report-form" onSubmit={event => { event.preventDefault(); void submitReport(); }}>
      <div className="illust-report-scroll">
        <section className="illust-report-hero" aria-label="제보 안내">
          <div className="illust-report-portrait">
            <img src={reportAngelJoyful} alt="밝게 웃는 엔젤" width={112} height={112} decoding="async" />
          </div>
          <div className="illust-report-hero-copy">
            <h3>{isFlow ? (focusNodeLabel ? "이 단계에서 막히거나 오류가 났나요?" : "중간에 막히거나 오류가 났나요?") : "채팅과 어긋난 삽화가 나왔나요?"}</h3>
            <p>{isFlow
              ? "잠깐 제보해 주시면 어느 단계에서 어떤 응답이 깨졌는지 확인해서, 덜 막히고 더 안정적으로 동작하도록 고치는 데 큰 도움이 됩니다!"
              : "잠깐 제보해 주시면 프롬프트의 취약점을 찾아 더 찰떡같은 삽화가 나오도록 개선하는 데 큰 도움이 됩니다!"}</p>
            {isFlow ? <>
              <span className="illust-report-target" title={flowLabel}>대상 흐름 · {flowLabel}</span>
              {focusNodeLabel && <span className="illust-report-target" title={focusNodeLabel}>선택한 노드 · {focusNodeLabel}{focusNodeStatus ? ` (${flowStatusLabels[focusNodeStatus] || focusNodeStatus})` : ""}</span>}
            </> : <span className="illust-report-target" title={target.name}>대상 백업 · {target.name}</span>}
          </div>
        </section>

        <section className="illust-report-faq" aria-labelledby={faqHeadingId}>
          <div className="illust-report-faq-title">
            <ShieldCheck size={15} aria-hidden="true" />
            <h4 id={faqHeadingId}>제보에 대해서</h4>
          </div>
          {isFlow ? <ol className="illust-report-faq-list">
            <li>
              <span className="illust-report-faq-num" aria-hidden="true">1</span>
              <div>
                <strong>분석은 어떻게 진행되나요?</strong>
                <ul>
                  <li>막힌 단계의 LLM 응답과 오류 기록을 보고, 어디서 응답 해석(파싱)이 깨졌는지 원인을 찾습니다.</li>
                  <li>필요한 경우 ZDR이 적용되는 AI로 1차 분석 후 직접 확인하고 수정합니다.</li>
                </ul>
              </div>
            </li>
            <li>
              <span className="illust-report-faq-num" aria-hidden="true">2</span>
              <div>
                <strong>익명인가요?</strong>
                <ul>
                  <li>완전히 익명이며 전송되는 정보는 채팅, 흐름의 LLM 입·출력과 오류 기록, 단계 프롬프트, 사용 중인 모델·Base64·토큰 절약 같은 기본 동작 설정뿐입니다.</li>
                  <li>이미지 파일과 API 키·접속 주소·개인 인증 정보는 전송되지 않습니다.</li>
                </ul>
              </div>
            </li>
            <li>
              <span className="illust-report-faq-num" aria-hidden="true">3</span>
              <div>
                <strong>이거 하면 뭐가 이득인가요?</strong>
                <ul>
                  <li>모델이나 설정마다 응답이 깨지는 방식이 달라 혼자서 다 잡기 어렵습니다. 실제 막힌 사례를 모아 주시면 훨씬 덜 실패하고 안정적으로 그려지도록 고치는 데 큰 도움이 됩니다.</li>
                </ul>
              </div>
            </li>
          </ol> : <ol className="illust-report-faq-list">
            <li>
              <span className="illust-report-faq-num" aria-hidden="true">1</span>
              <div>
                <strong>분석은 어떻게 진행되나요?</strong>
                <ul>
                  <li>ZDR이 적용되는 AI로 시나리오 선별하고 프롬프트의 취약점을 찾습니다.</li>
                  <li>AI로 1차 수정 후 직접 검수를 진행합니다.</li>
                </ul>
              </div>
            </li>
            <li>
              <span className="illust-report-faq-num" aria-hidden="true">2</span>
              <div>
                <strong>익명인가요?</strong>
                <ul>
                  <li>완전히 익명이며 전송되는 정보는 채팅, 디테일 노드의 결과, 디테일 프롬프트 뿐입니다.</li>
                </ul>
              </div>
            </li>
            <li>
              <span className="illust-report-faq-num" aria-hidden="true">3</span>
              <div>
                <strong>이거 하면 뭐가 이득인가요?</strong>
                <ul>
                  <li>디테일 프롬프트는 순전히 제 경험에 의해서 작성됩니다. 다양한 채팅 스타일을 수집하면, 보다 범용적인 디테일 프롬프트를 만드는데 도움이 됩니다.</li>
                </ul>
              </div>
            </li>
          </ol>}
        </section>

        {!data ? <IllustrationLoading error={preview.error} retry={preview.reload} /> : !data.can_report ? (
          <p className="field-error" role="alert">{data.reason_if_unavailable || (isFlow ? "이 흐름은 제보할 수 없습니다." : "이 백업은 제보할 수 없습니다.")}</p>
        ) : <>
          <section className="illust-report-summary" aria-label="전송 항목 요약">
            <div className="illust-report-summary-header">
              <strong>전송 항목 확인</strong>
              <div className="illust-report-badges">
                {summary?.mode && <Badge tone="lavender">{REPORT_MODE_LABELS[summary.mode] || summary.mode}</Badge>}
                {isFlow && summary?.flow_status && <Badge tone={summary.flow_status === "failed" ? "rose" : summary.flow_status === "completed" ? "green" : undefined}>{flowStatusLabels[summary.flow_status] || summary.flow_status}</Badge>}
                {summary?.payload_bytes > 0 && <Badge>{formatByteSize(summary.payload_bytes)}</Badge>}
              </div>
            </div>
            {isFlow ? <dl className="illust-report-list">
              {focusNodeLabel && <div><dt>선택한 노드</dt><dd>{focusNodeLabel}{focusNodeStatus ? ` (${flowStatusLabels[focusNodeStatus] || focusNodeStatus})` : ""}</dd></div>}
              <div><dt>오류·재시도 단계</dt><dd>{problemNodes.length ? problemNodes.map(formatProblemNode).join(", ") : "오류 없음 (전체 흐름)"}</dd></div>
              <div><dt>단계별 LLM 기록</dt><dd>{summary?.detail_count || 0}건{Number(summary?.failed_record_count) > 0 ? ` (오류·실패 ${summary.failed_record_count}건 포함)` : ""}{uniqueCallNames.length ? ` · ${uniqueCallNames.join(", ")}` : ""}</dd></div>
              <div><dt>채팅 원문</dt><dd>{summary?.has_chat ? `포함 (과거 ${(summary.past_context_chars || 0).toLocaleString()}자 · 현재 ${(summary.current_source_chars || 0).toLocaleString()}자)` : "별도 채팅 없음 (노드 입력 기준)"}</dd></div>
              {transportSettings.length > 0 && <div><dt>사용 중인 설정</dt><dd>{transportSettings.map(formatTransportSetting).join(" / ")}</dd></div>}
              <div><dt>단계 프롬프트</dt><dd>{summary?.detail_prompt_files?.length ? summary.detail_prompt_files.join(", ") : "없음"}</dd></div>
            </dl> : <dl className="illust-report-list">
              <div><dt>채팅 원문</dt><dd>{summary?.has_chat ? `포함 (과거 ${(summary.past_context_chars || 0).toLocaleString()}자 · 현재 ${(summary.current_source_chars || 0).toLocaleString()}자)` : "별도 채팅 없음 (디테일 입력 기준)"}</dd></div>
              <div><dt>디테일 결과</dt><dd>{summary?.detail_count || 0}건 ({(summary?.detail_call_names || []).join(", ")})</dd></div>
              <div><dt>디테일 프롬프트</dt><dd>{summary?.detail_prompt_files?.length ? summary.detail_prompt_files.join(", ") : "없음"}</dd></div>
            </dl>}
            <p className="field-help">{isFlow
              ? "이미지 파일과 API 키·접속 주소·개인 인증 설정은 전송되지 않습니다."
              : "이미지 파일과 개인 설정·API 키는 전송되지 않습니다."}</p>
            {summary?.trimmed_for_size && <p className="field-help">참고: 4 MB 한도에 맞추기 위해 일부 정상 단계의 중복 입력이나 추론 기록이 줄어들었습니다. 실패·선택 노드 기록은 우선 보존됩니다.</p>}
            {summary?.missing_trace_count > 0 && <p className="field-help">참고: 일부 이전 단계 기록({summary.missing_trace_count}건)은 보관 기간이 지나 제외됩니다.</p>}
          </section>

          <label className="field" htmlFor={reasonId}>
            <span>{isFlow ? "어떤 상황에서 막혔나요? (선택)" : "어느 부분이 어긋났나요? (선택)"}</span>
            <textarea
              id={reasonId}
              rows={2}
              maxLength={4000}
              value={reportReason}
              disabled={action.busy}
              onChange={event => setReportReason(event.target.value)}
              placeholder={isFlow
                ? "예: MANGA-CHARACTER-RESOLVE에서 계속 실패함 / Base64 복호화 오류가 반복됨 (비워 두고 바로 보내셔도 됩니다)"
                : "예: 채팅에서는 실외인데 실내로 그려짐 / 캐릭터 복장이 다름 (비워 두고 바로 보내셔도 됩니다)"}
            />
          </label>
        </>}
      </div>

      <footer className="illust-report-footer">
        <div className="illust-report-feedback">
          <IllustrationFeedback error={action.error} />
          {action.busy && <p className="field-help" role="status">제보 데이터를 안전하게 전송하고 있습니다…</p>}
        </div>
        <div className="illust-actions">
          <button type="button" className="button" disabled={action.busy} onClick={onClose}>닫기</button>
          {data?.can_report && <button type="submit" className="button primary" disabled={!canSubmit}>
            {action.busy ? <LoaderCircle size={14} className="illust-manual-spinner" /> : <Send size={14} />}
            {action.busy ? "전송 중…" : "제보 전송"}
          </button>}
        </div>
      </footer>
    </form>
  </Modal>;
}
