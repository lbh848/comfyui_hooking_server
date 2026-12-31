import { useState } from "react";
import { Copy, ExternalLink, KeyRound, Link2, RefreshCw, Unplug } from "lucide-react";
import { Badge, Modal, Panel, Toggle } from "./components";
import { ExternalConnectionGuide } from "./ExternalConnectionGuide";
import {
  connectionStatus,
  sidebarConnectionStatus,
  usesGateway,
  type ConnectionAction,
  type ConnectionKind,
  type ExternalConnections,
  type ExternalConnectionTab,
  type TunnelReachability,
} from "./externalConnection";
import "./external-connection.css";

// The LB plugin does not save a longer server address.
const PLUGIN_ADDRESS_MAX_LENGTH = 89;

export function ExternalConnectionStatus({
  connections,
  kind,
  sidebar = false,
}: {
  connections: ExternalConnections;
  kind: ConnectionKind;
  sidebar?: boolean;
}) {
  const status = sidebar && (kind === "tunnel" || kind === "tailscale")
    ? sidebarConnectionStatus(connections, kind)
    : connectionStatus(connections, kind);
  const error = connections.error
    || (usesGateway(kind) ? connections.data?.gateway.error : "")
    || (connections.feedback?.kind === kind && connections.feedback.error ? connections.feedback.message : "")
    || connections.data?.[kind]?.error || "";
  return <span className={`external-connection-status ${status.tone}`} title={error || undefined}><i aria-hidden="true" />{status.text}</span>;
}

function reachabilityMessage({ state, was_reachable }: TunnelReachability) {
  if (state === "pending") return "발급된 주소가 인터넷에 등록되기를 기다리고 있습니다. 접속되기까지 몇 분 걸릴 수 있습니다. 「연결됨」으로 바뀐 뒤 RisuAI에 주소를 입력하세요. 먼저 접속하면 조금 더 늦어질 수 있습니다. 「재발급」을 누르면 주소가 바뀌고 처음부터 다시 기다려야 합니다.";
  if (state === "reachable") return "이 PC에서 인터넷을 거쳐 이 주소에 접속되는 것을 확인했습니다. RisuAI에서의 연결은 Soya Comfy 플러그인의 「저장 및 연결 확인」으로 확인하세요.";
  if (state === "unverified") return `이 주소에 접속되는지 이 PC에서 확인하지 못했습니다. 주소에 문제가 있다는 뜻은 아닙니다.${was_reachable ? "" : " 새 주소는 접속되기까지 몇 분 걸릴 수 있습니다."} Soya Comfy 플러그인의 「저장 및 연결 확인」으로 확인해 보세요.`;
  return was_reachable
    ? "접속되던 주소에 지금은 접속되지 않습니다. 계속되면 「재발급」을 눌러 새 주소를 받으세요. 주소가 바뀌며, 접속되기까지 다시 몇 분 걸릴 수 있습니다."
    : "20분 넘게 기다렸지만 이 주소에 접속되지 않습니다. 「재발급」을 눌러 새 주소를 받아 보세요. 주소가 바뀌며, 접속되기까지 다시 몇 분 걸릴 수 있습니다.";
}

function ReachabilityNotice({ reachability }: { reachability: TunnelReachability }) {
  const { state, waited_seconds, last_checked_at, was_reachable } = reachability;
  const minutes = Math.floor(waited_seconds / 60);
  const details = [
    state !== "reachable" && !was_reachable && `기다린 시간 ${minutes ? `${minutes}분 ` : ""}${waited_seconds % 60}초`,
    last_checked_at && `마지막 확인 ${new Date(last_checked_at * 1000).toLocaleTimeString("ko-KR")}`,
  ].filter(Boolean);
  return <div className={`external-connection-reachability ${state}`}>
    <p role="status">{reachabilityMessage(reachability)}</p>
    {details.length > 0 && <p>{details.join(" · ")}</p>}
  </div>;
}

function ConnectionFeedbackArea({
  connections,
  kind,
  connected,
  autoStarting,
  pending,
}: {
  connections: ExternalConnections;
  kind: ConnectionKind;
  connected: boolean;
  autoStarting: boolean;
  pending: ConnectionAction | null;
}) {
  const state = connections.data?.[kind];
  const feedback = connections.feedback?.kind === kind ? connections.feedback : null;
  const error = connections.error
    || (usesGateway(kind) ? connections.data?.gateway.error : "")
    || (feedback?.error ? feedback.message : "")
    || state?.error;
  const enableUrl = (feedback?.error ? feedback.enableUrl : "") || state?.enable_url || "";
  const safeEnableUrl = !connected && enableUrl.startsWith("https://") ? enableUrl : "";
  const autoStartStatusText = kind === "workshop_tailscale"
    ? "시작 시 공방 고정 주소를 자동으로 발급하고 있습니다."
    : kind === "funnel" ? "시작 시 공개 고정 주소를 자동으로 발급하고 있습니다."
    : "시작 시 고정 주소를 자동으로 발급하고 있습니다.";
  const pendingText = pending === "stop" ? "연결을 종료하고 있습니다."
    : pending === "reissue-key" ? "키를 재발급하고 있습니다."
    : autoStarting && !pending ? autoStartStatusText
    : kind === "funnel" ? "주소를 발급하고 있습니다."
    : "주소를 발급하고 연결을 확인하고 있습니다.";
  return <>
    {error && <p className="external-connection-error" role="alert">{error}</p>}
    {safeEnableUrl && <div className="external-connection-enable">
      <a className="button secondary" href={safeEnableUrl} target="_blank" rel="noopener noreferrer">
        <ExternalLink size={15} />{safeEnableUrl.includes("/f/funnel") ? "Tailscale에서 Funnel 허용하기" : "Tailscale 설정 페이지 열기"}
      </a>
      <span className="external-connection-enable-url">{safeEnableUrl}</span>
    </div>}
    {(pending || autoStarting) && <p role="status">{pendingText}</p>}
    {!error && !pending && !autoStarting && feedback && <p role="status">{feedback.message}</p>}
  </>;
}

function FunnelPanel({ connections, copy }: { connections: ExternalConnections; copy: (text: string, copyLabel: string) => void }) {
  const [confirmingReissue, setConfirmingReissue] = useState(false);
  const state = connections.data?.funnel;
  const issued = state?.status === "running" && !!state.url;
  const autoStarting = !!state?.auto_starting && !issued;
  const pending = connections.busy?.kind === "funnel" ? connections.busy.action : null;
  const busy = !!connections.busy || !!connections.savingAutoStart;
  const naiCompatUrl = issued ? `${state.url!}/ai/generate-image` : "";
  return <Panel title="Tailscale Funnel" aside={<ExternalConnectionStatus connections={connections} kind="funnel" />}>
    <div className="external-connection-body">
      <p>인터넷 어디서나 삽화 요청을 보낼 수 있는 주소입니다. 이 PC에 Tailscale을 설치하고 로그인한 뒤 발급하세요. 주소를 사용하는 기기에는 Tailscale이 필요 없습니다.</p>
      <p>복사한 주소를 끝의 /api까지 그대로 RisuAI의 「ComfyUI 요청 URL」과 Soya Comfy 플러그인의 「서버 HTTPS 주소」에 붙여넣으세요. 내보낸 캐릭터 카드에 이 주소가 들어 있을 수 있으므로, 카드를 공유했다면 「키 재발급」을 누르세요.</p>
      <div className="external-connection-endpoint-row">
        <label className="field">공개 고정 주소<input className="external-connection-url" readOnly value={issued ? state.url! : ""} placeholder="발급 전" onFocus={event => event.target.select()} /></label>
        <button className="button secondary" disabled={!issued || !!connections.error} onClick={() => copy(state!.url!, "공개 고정 주소")}><Copy size={15} />복사</button>
      </div>
      <div className="external-connection-endpoint-row">
        <label className="field"><span className="external-connection-field-label">NAI → Comfy 엔드포인트<Badge tone="rose">Beta</Badge></span><input className="external-connection-url" readOnly value={naiCompatUrl} placeholder="발급 전" onFocus={event => event.target.select()} /></label>
        <button className="button secondary" disabled={!issued || !!connections.error} onClick={() => copy(naiCompatUrl, "NAI → Comfy 엔드포인트")}><Copy size={15} />복사</button>
      </div>
      {issued && state.url!.length > PLUGIN_ADDRESS_MAX_LENGTH && <p className="external-connection-error" role="alert">
        이 주소는 {state.url!.length}자로 {PLUGIN_ADDRESS_MAX_LENGTH}자를 넘어 Soya Comfy 플러그인에 저장되지 않습니다. 「연결 종료」를 누르고 Tailscale에서 이 PC의 기기 이름을 짧게 바꾼 뒤 「주소 발급」을 다시 누르세요. 이름을 바꾸면 고정 주소와 공방 고정 주소도 바뀌므로, 먼저 모두 연결 종료하세요.
      </p>}
      {issued && !pending && <p>처음 발급한 주소는 접속되기까지 몇 분 걸릴 수 있습니다.</p>}
      <div className="external-connection-actions">
        <button className="button primary" disabled={busy || autoStarting || !state || issued || state.status === "unavailable"}
          onClick={() => void connections.run("funnel", "start")}><Link2 size={15} />{pending === "start" ? "발급 중…" : autoStarting ? "자동 발급 중…" : "주소 발급"}</button>
        <button className="button" disabled={busy || !issued} onClick={() => setConfirmingReissue(true)}><KeyRound size={15} />{pending === "reissue-key" ? "재발급 중…" : "키 재발급"}</button>
        <button className="button danger" disabled={busy || autoStarting || !state || state.status === "stopped" || state.status === "unavailable"}
          onClick={() => void connections.run("funnel", "stop")}><Unplug size={15} />{pending === "stop" ? "종료 중…" : "연결 종료"}</button>
        <button className="button" disabled={busy} onClick={() => void connections.reload()}><RefreshCw size={15} />상태 새로고침</button>
        <label className="external-connection-auto-start" title="공방을 시작할 때 공개 고정 주소를 자동으로 발급합니다.">
          <Toggle label="공개 고정 주소 시작 시 자동으로 발급" checked={connections.data?.funnel_auto_start ?? false}
            disabled={busy || connections.data?.funnel_auto_start === undefined}
            onChange={value => void connections.setAutoStart("funnel", value)} />
          <span>시작 시 자동으로 발급</span>
        </label>
      </div>
      {connections.data && !state && <p>공방을 다시 시작하면 사용할 수 있습니다.</p>}
      <ConnectionFeedbackArea connections={connections} kind="funnel" connected={issued} autoStarting={autoStarting} pending={pending} />
    </div>
    {confirmingReissue && <Modal title="키 재발급" backgroundable={false} onClose={() => setConfirmingReissue(false)}>
      <div className="external-connection-body">
        <p>키를 재발급하면 지금 주소는 바로 사용할 수 없게 됩니다. 새 주소를 RisuAI와 Soya Comfy 플러그인에 다시 입력해야 합니다.</p>
        <div className="external-connection-actions">
          <button type="button" className="button" onClick={() => setConfirmingReissue(false)}>취소</button>
          <button type="button" className="button danger" disabled={busy} onClick={() => { setConfirmingReissue(false); void connections.run("funnel", "reissue-key"); }}>키 재발급</button>
        </div>
      </div>
    </Modal>}
  </Panel>;
}

export function ExternalConnectionPage({ connections, kind, notify }: { connections: ExternalConnections; kind: ExternalConnectionTab; notify: (message: string) => void }) {
  const state = connections.data?.[kind];
  const otherKind = kind === "tunnel" ? "tailscale" : "tunnel";
  const other = connections.data?.[otherKind];
  const connected = state?.status === "running" && !!state.url;
  const otherConnected = other?.status === "running";
  const autoStarting = kind === "tailscale" && !!state?.auto_starting && !connected;
  const guideUrl = (connected ? state.url : otherConnected ? other?.url : "") || "https://발급받은-주소.example.com";
  const pending = connections.busy?.kind === kind ? connections.busy.action : null;
  const busy = !!connections.busy || !!connections.savingAutoStart;
  const label = kind === "tunnel" ? "랜덤 주소" : "고정 주소";
  const naiCompatUrl = connected ? `${state.url!.replace(/\/+$/, "")}/ai/generate-image` : "";

  const workshopState = connections.data?.workshop_tailscale;
  const workshopConnected = workshopState?.status === "running" && !!workshopState.url;
  const workshopAutoStarting = !!workshopState?.auto_starting && !workshopConnected;
  const workshopPending = connections.busy?.kind === "workshop_tailscale" ? connections.busy.action : null;
  const workshopPort = connections.data?.workshop?.port ?? 28201;

  async function copy(text = state?.url, copyLabel = label) {
    if (!text) return;
    try { await navigator.clipboard.writeText(text); notify(`${copyLabel}가 복사되었습니다.`); }
    catch { notify("주소를 복사하지 못했습니다. 주소를 선택해서 직접 복사하세요."); }
  }
  if (kind === "funnel") return <div className="external-connection-page">
    <FunnelPanel connections={connections} copy={(text, copyLabel) => void copy(text, copyLabel)} />
    <Panel title="공유 및 연결 가이드"><ExternalConnectionGuide url={(connected ? state.url : "") || "https://발급받은-주소.ts.net/k/키/api"} /></Panel>
  </div>;
  return <div className="external-connection-page">
    <Panel title={kind === "tunnel" ? "Cloudflare Quick Tunnel" : "Tailscale Serve"} aside={<ExternalConnectionStatus connections={connections} kind={kind} />}>
      <div className="external-connection-body">
        <p>{kind === "tunnel" ? "주소를 발급하면 외부에서 삽화 요청을 보낼 수 있습니다. 새 주소는 접속되기까지 몇 분 걸릴 수 있으며, 재발급하면 주소가 변경됩니다." : `같은 tailnet에 연결된 기기에서 삽화 요청을 보낼 때 사용하는 고정 주소입니다. Tailscale을 설치하고 로그인한 뒤 발급하세요. (HTTPS :${connections.data?.gateway.port ?? 28202})`}</p>
        <div className="external-connection-endpoint-row">
          <label className="field">{label}<input className="external-connection-url" readOnly value={connected ? state.url! : ""} placeholder="발급 전" onFocus={event => event.target.select()} /></label>
          <button className="button secondary" disabled={!connected || !!connections.error} onClick={() => void copy()}><Copy size={15} />복사</button>
        </div>
        <div className="external-connection-endpoint-row">
          <label className="field"><span className="external-connection-field-label">NAI → Comfy 엔드포인트<Badge tone="rose">Beta</Badge></span><input className="external-connection-url" readOnly value={naiCompatUrl} placeholder="발급 전" onFocus={event => event.target.select()} /></label>
          <button className="button secondary" disabled={!connected || !!connections.error} onClick={() => void copy(naiCompatUrl, "NAI → Comfy 엔드포인트")}><Copy size={15} />복사</button>
        </div>
        {connected && state.reachability && !pending && !connections.error && <ReachabilityNotice reachability={state.reachability} />}
        {connected && state.unconfirmed_cloudflared_version && !pending && !connections.error && <p className="external-connection-note">최신 cloudflared를 확인하거나 내려받지 못해 {state.unconfirmed_cloudflared_version} 버전으로 발급한 주소입니다.</p>}
        <div className="external-connection-actions">
          <button className="button primary" disabled={busy || autoStarting || !state || connected || otherConnected || state.status === "unavailable" || connections.data?.gateway.status !== "running"}
            onClick={() => void connections.run(kind, "start")}><Link2 size={15} />{pending === "start" ? "발급 중…" : autoStarting ? "자동 발급 중…" : "주소 발급"}</button>
          {kind === "tunnel" && <button className="button" disabled={busy || !connected || otherConnected} onClick={() => void connections.run(kind, "restart")}><RefreshCw size={15} />{pending === "restart" ? "재발급 중…" : "재발급"}</button>}
          <button className="button danger" disabled={busy || autoStarting || !state || state.status === "stopped" || state.status === "unavailable"} onClick={() => void connections.run(kind, "stop")}><Unplug size={15} />{pending === "stop" ? "종료 중…" : "연결 종료"}</button>
          <button className="button" disabled={busy} onClick={() => void connections.reload(undefined, kind === "tunnel")}><RefreshCw size={15} />상태 새로고침</button>
          {kind === "tailscale" && <label className="external-connection-auto-start" title="공방을 시작할 때 고정 주소를 자동으로 발급합니다.">
            <Toggle label="시작 시 자동으로 발급" checked={connections.data?.tailscale_auto_start ?? false}
              disabled={busy || connections.data?.tailscale_auto_start === undefined}
              onChange={value => void connections.setAutoStart("tailscale", value)} />
            <span>시작 시 자동으로 발급</span>
          </label>}
        </div>
        {otherConnected && !connected && <p className="external-connection-note">{kind === "tunnel" ? "고정 주소" : "랜덤 주소"}의 연결을 먼저 종료한 뒤 발급하세요.</p>}
        <ConnectionFeedbackArea connections={connections} kind={kind} connected={connected} autoStarting={autoStarting} pending={pending} />
      </div>
    </Panel>
    {kind === "tailscale" && <Panel title="Comfy공방 고정 주소" aside={<ExternalConnectionStatus connections={connections} kind="workshop_tailscale" />}>
      <div className="external-connection-body">
        <p>{`같은 tailnet에 연결된 다른 기기에서 Comfy공방 화면 자체에 접속할 때 사용하는 선택형 고정 주소입니다. 발급하지 않으면 로컬 전용(127.0.0.1:${workshopPort})으로 유지되며, 삽화 고정 주소와 별도로 켜고 끌 수 있습니다. (HTTPS :${workshopPort})`}</p>
        <div className="external-connection-endpoint-row">
          <label className="field">공방 고정 주소<input className="external-connection-url" readOnly value={workshopConnected ? workshopState.url! : ""} placeholder="발급 전 (로컬 전용)" onFocus={event => event.target.select()} /></label>
          <button className="button secondary" disabled={!workshopConnected || !!connections.error} onClick={() => void copy(workshopState?.url, "공방 고정 주소")}><Copy size={15} />복사</button>
        </div>
        <div className="external-connection-actions">
          <button className="button primary" disabled={busy || workshopAutoStarting || !workshopState || workshopConnected || workshopState.status === "unavailable"}
            onClick={() => void connections.run("workshop_tailscale", "start")}><Link2 size={15} />{workshopPending === "start" ? "발급 중…" : workshopAutoStarting ? "자동 발급 중…" : "주소 발급"}</button>
          <button className="button danger" disabled={busy || workshopAutoStarting || !workshopState || workshopState.status === "stopped" || workshopState.status === "unavailable"}
            onClick={() => void connections.run("workshop_tailscale", "stop")}><Unplug size={15} />{workshopPending === "stop" ? "종료 중…" : "연결 종료"}</button>
          <button className="button" disabled={busy} onClick={() => void connections.reload()}><RefreshCw size={15} />상태 새로고침</button>
          <label className="external-connection-auto-start" title="공방을 시작할 때 공방 고정 주소를 자동으로 발급합니다. 끄면 직접 발급하기 전까지 로컬 전용으로 유지됩니다.">
            <Toggle label="공방 고정 주소 시작 시 자동으로 발급" checked={connections.data?.workshop_tailscale_auto_start ?? false}
              disabled={busy || connections.data?.workshop_tailscale_auto_start === undefined}
              onChange={value => void connections.setAutoStart("workshop_tailscale", value)} />
            <span>시작 시 자동으로 발급</span>
          </label>
        </div>
        <ConnectionFeedbackArea connections={connections} kind="workshop_tailscale" connected={workshopConnected} autoStarting={workshopAutoStarting} pending={workshopPending} />
      </div>
    </Panel>}
    <Panel title="공유 및 연결 가이드"><ExternalConnectionGuide url={guideUrl} /></Panel>
  </div>;
}
