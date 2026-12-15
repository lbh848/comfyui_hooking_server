import { useEffect, useId, useState, type ReactNode } from "react";
import { BookOpen, ExternalLink } from "lucide-react";
import { illustrationMedia, type IllustrationData } from "./illustration";
import { useVisibleOnce } from "./useVisibleOnce";
import "./illustration-mask-preview.css";

const regionColors = ["#ef4444", "#22c55e", "#3b82f6", "#f59e0b", "#a855f7", "#14b8a6", "#ec4899", "#84cc16"];
const maskChannels = ["R", "G", "B"];
export const maskRegionColor = (region: IllustrationData, index: number) => {
  const explicit = String(region.color || "").trim();
  if (explicit) return explicit;
  const channel = String(region.channel || "");
  const rgbIndex = channel.length === 1 ? "RGB".indexOf(channel) : -1;
  return regionColors[(rgbIndex >= 0 ? rgbIndex : index) % regionColors.length];
};

// Viewers of the same source and size share bytes, including in-flight reads.
// Release bytes when the last viewer closes so changing runs cannot retain them.
const previewImages = new Map<string, {
  users: number; controller: AbortController; url: string; error: string;
  ready: Promise<void>;
}>();

function usePreviewImage(path = "") {
  const [result, setResult] = useState({ path: "", url: "", error: "" });
  const inline = /^data:image\/(png|webp|jpeg);base64,/.test(path);
  useEffect(() => {
    if (!path || inline) return;
    const source = illustrationMedia(path);
    if (!source) { setResult({ path, url: "", error: "미리보기 경로를 확인할 수 없습니다." }); return; }
    let entry = previewImages.get(source);
    if (!entry) {
      const controller = new AbortController();
      const created = { users: 0, controller, url: "", error: "", ready: Promise.resolve() };
      created.ready = fetch(source, { signal: controller.signal, cache: "default", headers: { "X-Comfy-Settings": "1", "X-Comfy-Settings-Schema": "2" } })
        .then(async response => {
          if (!response.ok) throw new Error("미리보기를 불러올 수 없습니다.");
          const blob = await response.blob();
          if (!controller.signal.aborted) created.url = URL.createObjectURL(blob);
        }).catch(cause => { if (!controller.signal.aborted) created.error = cause.message; });
      entry = created; previewImages.set(source, entry);
    }
    entry.users++;
    let active = true;
    const receive = () => { if (active) setResult({ path, url: entry.url, error: entry.error }); };
    if (entry.url || entry.error) receive();
    void entry.ready.then(receive);
    return () => {
      active = false;
      if (--entry.users === 0) {
        previewImages.delete(source); entry.controller.abort();
        if (entry.url) URL.revokeObjectURL(entry.url);
      }
    };
  }, [path, inline]);
  const shared = previewImages.get(illustrationMedia(path));
  return inline ? { url: path, error: "" } : shared?.url ? shared : result.path === path ? result : { url: "", error: "" };
}

export function IllustrationMaskOverlay({ layout, maskUrl, faces = [], width = 100, height = 100, label, maskOpacity = .35, maskOutline = false, showRegions }: {
  layout?: IllustrationData | null; maskUrl?: string; faces?: IllustrationData[]; width?: number; height?: number; label?: string; maskOpacity?: number; maskOutline?: boolean; showRegions?: boolean;
}) {
  const filterId = `mask-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const renderRegions = showRegions ?? !maskUrl;
  return <svg className="illust-mask-overlay" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet" role={label ? "img" : undefined} aria-label={label} aria-hidden={label ? undefined : true}>
    {maskOutline && <defs>{maskChannels.map((channel, index) => <filter key={channel} id={`${filterId}-${channel}`}>
      <feColorMatrix type="matrix" values={`0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ${maskChannels.map(item => item === channel ? 1 : 0).join(" ")} 0 0`} result="shape" />
      <feMorphology in="shape" operator="dilate" radius={Math.max(width, height) * .004} result="dilated" />
      <feComposite in="dilated" in2="shape" operator="out" result="outline" />
      <feFlood floodColor={regionColors[index]} result="paint" />
      <feComposite in="paint" in2="outline" operator="in" />
    </filter>)}</defs>}
    {maskUrl && <image href={maskUrl} width={width} height={height} preserveAspectRatio="none" style={{ mixBlendMode: "screen", opacity: maskOpacity }} />}
    {maskUrl && maskOutline && maskChannels.map(channel => <image key={channel} href={maskUrl} width={width} height={height} preserveAspectRatio="none" filter={`url(#${filterId}-${channel})`} />)}
    {renderRegions && (layout?.regions || []).flatMap((region: IllustrationData, index: number) => (region.boxes?.length ? region.boxes : [region]).map((box: IllustrationData, boxIndex: number) =>
      <rect key={`${index}:${boxIndex}`} x={box.x * width} y={box.y * height} width={box.width * width} height={box.height * height} fill={maskRegionColor(region, index)} fillOpacity={maskUrl ? .08 : .28} stroke={maskRegionColor(region, index)} strokeWidth={maskUrl ? 2 : 1.5} vectorEffect="non-scaling-stroke"><title>{region.name}</title></rect>))}
    {(layout?.panels || []).map((panel: IllustrationData, index: number) => <g key={index}>
      <rect x={panel.x * width} y={panel.y * height} width={panel.width * width} height={panel.height * height} fill="none" stroke="#e2e8f0" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      <text x={panel.x * width + width * .01} y={panel.y * height + height * .04} fill="#e2e8f0" fontSize={Math.max(width, height) * .035}>{panel.panel}컷</text>
    </g>)}
    {layout?.dialogue_mask && <image href={`data:image/png;base64,${layout.dialogue_mask}`} width={width} height={height} preserveAspectRatio="none" style={{ mixBlendMode: "screen", opacity: .65 }}><title>대사 점유 영역</title></image>}
    {faces.map((face, index) => {
      const [x1, y1, x2, y2] = face.bbox;
      const fontSize = Math.max(width, height) * .04;
      return <g key={index}><rect x={x1 * width} y={y1 * height} width={(x2 - x1) * width} height={(y2 - y1) * height} fill="none" stroke="#fde047" strokeWidth={2} vectorEffect="non-scaling-stroke" />
        <text x={(x1 > .75 ? x2 : x1) * width} y={y1 * height > fontSize * 1.3 ? y1 * height - fontSize * .25 : y1 * height + fontSize} textAnchor={x1 > .75 ? "end" : "start"} fontSize={fontSize} fontWeight={700} fill="#fde047" stroke="#0f172a" strokeWidth={fontSize * .14} paintOrder="stroke">{face.name}</text></g>;
    })}
  </svg>;
}

export function IllustrationPreviewImage({ path, alt, layout, maskPath = "", faces = [], showMask = false, showFaces = false, showRegions, maskOpacity, maskOutline = false, thumbnail = false, onOpen, onSize }: {
  path: string; alt: string; layout?: IllustrationData | null; maskPath?: string; faces?: IllustrationData[];
  showMask?: boolean; showFaces?: boolean; showRegions?: boolean; maskOpacity?: number; maskOutline?: boolean; thumbnail?: boolean; onOpen?: () => void; onSize?: (width: number, height: number) => void;
}) {
  const imagePath = thumbnail && path.startsWith("/api/illustration_flow?") ? `${path}&thumbnail=1` : path;
  const { ref, visible } = useVisibleOnce<HTMLDivElement>(".illust-flow-viewport");
  const load = !thumbnail || visible;
  const source = usePreviewImage(load ? imagePath : ""), mask = usePreviewImage(load && showMask ? maskPath : "");
  const [size, setSize] = useState({ path: "", width: 100, height: 100 });
  const [failed, setFailed] = useState("");
  const loaded = size.path === path && failed !== source.url;
  const error = source.error || (failed && failed === source.url ? "이미지를 불러오지 못했습니다." : "");
  const overlayLayout = showRegions ? layout : showMask && !maskPath ? layout : showMask && mask.url ? layout : null;
  const content: ReactNode = source.url && !error ? <>
    <img src={source.url} alt={alt} decoding="async" onLoad={event => { const img = event.currentTarget; setSize({ path, width: img.naturalWidth, height: img.naturalHeight }); onSize?.(img.naturalWidth, img.naturalHeight); }} onError={() => setFailed(source.url)} />
    {loaded && (showMask || showFaces || showRegions) && <IllustrationMaskOverlay layout={overlayLayout} maskUrl={showMask ? mask.url : ""} faces={showFaces ? faces : []} width={size.width} height={size.height} maskOpacity={maskOpacity} maskOutline={maskOutline} showRegions={showRegions} />}
  </> : <span className="field-help">{error || "미리보기를 불러오는 중…"}</span>;
  return <><div ref={ref} className="illust-mask-image">{onOpen ? <button type="button" onClick={onOpen} aria-label={`${alt} 크게 보기`}>{content}</button> : content}</div>
    {showMask && maskPath && !mask.url && <span className="field-help" role="status">{mask.error || "마스크를 불러오는 중…"}</span>}</>;
}

export function buildMossMaskLegend(names?: unknown, document?: IllustrationData | null, entries?: unknown): IllustrationData | null {
  if (Array.isArray(entries) && entries.length > 0) {
    const regions = entries
      .filter((entry): entry is IllustrationData => !!entry && typeof entry === "object")
      .map((entry, index) => {
        const kind = String(entry.kind || "character").trim().toLowerCase();
        const name = String(entry.name || "").trim() || (kind === "object" ? `사물 ${index + 1}` : kind === "text" ? `말풍선 ${index + 1}` : `캐릭터 ${index + 1}`);
        const channel = kind === "object"
          ? "사물"
          : kind === "text"
            ? "말풍선"
            : String(entry.channel || (index < 3 ? maskChannels[index] : "캐릭터"));
        const color = String(entry.color || "").trim();
        return { name, channel, ...(color ? { color } : {}) };
      });
    if (regions.length) return { regions };
  }
  const ordered: string[] = [];
  const seen = new Set<string>();
  const pushName = (raw: unknown) => {
    const name = String(raw || "").trim();
    if (!name) return;
    const key = name.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    ordered.push(name);
  };
  if (Array.isArray(names)) names.forEach(pushName);
  if (!ordered.length && Array.isArray(document?.moss?.items)) {
    for (const item of document.moss.items) {
      if (item && typeof item === "object" && String(item.label || "").trim().toLowerCase() === "character") {
        pushName(item.name);
      }
    }
  }
  if (!ordered.length) return null;
  return {
    regions: ordered.slice(0, 3).map((name, index) => ({ name, channel: maskChannels[index] })),
  };
}

export function IllustrationMaskLegend({ layout }: { layout?: IllustrationData | null }) {
  return <div className="illust-mask-legend">{(layout?.regions || []).map((region: IllustrationData, index: number) => <span key={index}><i style={{ background: maskRegionColor(region, index) }} />{region.channel || (index < 3 ? "RGB"[index] : `R${index + 1}`)} · {region.name}</span>)}</div>;
}

const mossAttentionPapers = [
  {
    name: "DAAM",
    id: "arXiv:2210.04885",
    href: "https://arxiv.org/abs/2210.04885",
    title: "What the DAAM: Interpreting Stable Diffusion Using Cross Attention (arXiv:2210.04885)",
  },
  {
    name: "FreeFuse",
    id: "arXiv:2510.23515",
    href: "https://arxiv.org/abs/2510.23515",
    title: "FreeFuse: Multi-Subject LoRA Fusion via Adaptive Token-Level Routing at Test Time (arXiv:2510.23515)",
  },
] as const;

export function MossAttentionPaperLinks() {
  return <div className="illust-mask-papers" aria-label="실루엣 어텐션 참고 논문">
    <span className="illust-mask-papers-label"><BookOpen size={12} aria-hidden="true" />참고 논문</span>
    {mossAttentionPapers.map(paper => (
      <a
        key={paper.id}
        className="illust-mask-paper-link"
        href={paper.href}
        target="_blank"
        rel="noopener noreferrer"
        title={paper.title}
        aria-label={`${paper.name} (${paper.id}) 논문 보기 (새 탭)`}
      >
        <strong>{paper.name}</strong>
        <span>{paper.id}</span>
        <ExternalLink size={11} aria-hidden="true" />
      </a>
    ))}
  </div>;
}
