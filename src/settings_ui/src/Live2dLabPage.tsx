import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  Camera,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  FileArchive,
  FileImage,
  Film,
  FolderOpen,
  Layers,
  LoaderCircle,
  Pause,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Workflow,
} from "lucide-react";
import { Badge, Empty, Modal, Panel, Toggle } from "./components";
import { bytes } from "./formatBytes";
import { useWorkshopNavigation } from "./WorkshopNavigation";
import {
  cancelLive2dDecompose,
  deleteLive2dProject,
  exportLive2dAnimation,
  fetchLive2dAssets,
  fetchLive2dProject,
  fetchLive2dProjects,
  fetchLive2dStatus,
  importLive2dPsd,
  live2dAssetFileUrl,
  live2dProjectFileUrl,
  live2dProjectPartsZipUrl,
  live2dProjectPsdUrl,
  saveLive2dRigSettings,
  startLive2dDecompose,
  type Live2dAssetCharacter,
  type Live2dProjectDetail,
  type Live2dProjectSummary,
  type Live2dStatus,
  type MemoryMode,
  type Precision,
} from "./live2d/api";
import {
  DEFAULT_RIG_PARAMS,
  EXPRESSION_PRESETS,
  Live2dRigEngine,
  RIG_PARAM_RANGES,
  type RigAnchorHandle,
  type RigAutoKey,
  type RigBackground,
  type RigDiagnostics,
  type RigExpressionId,
  type RigLayerInfo,
  type RigParams,
} from "./live2d/rigEngine";
import "./live2d-lab.css";

type InspectorTab = "params" | "layers" | "export";
type InputSourceTab = "upload" | "asset";

const AUTO_LABELS: { key: RigAutoKey; label: string }[] = [
  { key: "idle", label: "호흡·아이들" },
  { key: "blink", label: "눈 깜빡임" },
  { key: "rand", label: "시선 이동" },
  { key: "talk", label: "입 움직임" },
  { key: "mouse", label: "마우스 추적" },
  { key: "phys", label: "머리카락 물리" },
];

const PARAM_GROUPS: { title: string; fields: { key: keyof RigParams; label: string; step: number }[] }[] = [
  {
    title: "고개 · 몸통",
    fields: [
      { key: "angleX", label: "고개 좌우", step: 0.02 },
      { key: "angleY", label: "고개 상하", step: 0.02 },
      { key: "angleZ", label: "고개 기울기", step: 0.02 },
      { key: "body", label: "몸통 흔들림", step: 0.02 },
    ],
  },
  {
    title: "눈 · 눈썹",
    fields: [
      { key: "eyeOpenL", label: "왼눈 개폐", step: 0.02 },
      { key: "eyeOpenR", label: "오른눈 개폐", step: 0.02 },
      { key: "eyeX", label: "시선 좌우", step: 0.02 },
      { key: "eyeY", label: "시선 상하", step: 0.02 },
      { key: "irisScale", label: "눈동자 크기", step: 0.02 },
      { key: "brow", label: "눈썹 상하", step: 0.02 },
    ],
  },
  {
    title: "입",
    fields: [
      { key: "mouthOpen", label: "입 열기", step: 0.02 },
      { key: "mouthForm", label: "입꼬리 모양", step: 0.02 },
      { key: "mouthScale", label: "입 크기", step: 0.02 },
    ],
  },
  {
    title: "물리 · 흔들림",
    fields: [
      { key: "fhAmp", label: "앞머리 흔들림", step: 0.05 },
      { key: "fhSoft", label: "앞머리 탄력", step: 0.05 },
      { key: "physAmp", label: "뒷머리 흔들림", step: 0.05 },
      { key: "soft", label: "뒷머리 탄력", step: 0.05 },
      { key: "accAmp", label: "장신구 흔들림", step: 0.05 },
      { key: "bust", label: "호흡 바운스", step: 0.05 },
      { key: "armY", label: "팔 움직임", step: 0.02 },
    ],
  },
];

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10000);
}

async function loadImageData(url: string): Promise<ImageData> {
  const img = new Image();
  img.crossOrigin = "anonymous";
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error(`레이어 이미지를 불러오지 못했습니다: ${url}`));
    img.src = url;
  });
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth || img.width;
  canvas.height = img.naturalHeight || img.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D 캔버스 컨텍스트를 생성하지 못했습니다.");
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

export function Live2dLabPage({ active, notify }: { active: boolean; notify: (message: string) => void }) {
  const { navigate } = useWorkshopNavigation();
  const [status, setStatus] = useState<Live2dStatus | null>(null);
  const [statusError, setStatusError] = useState("");
  const [projects, setProjects] = useState<Live2dProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<Live2dProjectDetail | null>(null);
  const [loadingProject, setLoadingProject] = useState(false);
  const [rigError, setRigError] = useState("");
  const [diagnostics, setDiagnostics] = useState<RigDiagnostics | null>(null);

  // Studio UI states synced from engine
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("params");
  const [params, setParams] = useState<RigParams>({ ...DEFAULT_RIG_PARAMS });
  const [activePreset, setActivePreset] = useState<RigExpressionId | null>(null);
  const [autoState, setAutoState] = useState<Record<RigAutoKey, boolean>>({
    idle: true,
    blink: true,
    rand: false,
    talk: false,
    mouse: true,
    phys: true,
  });
  const [background, setBackground] = useState<RigBackground>("checker");
  const [paused, setPaused] = useState(false);
  const [anchorMode, setAnchorMode] = useState(false);
  const [anchorHandles, setAnchorHandles] = useState<RigAnchorHandle[]>([]);
  const [rigLayers, setRigLayers] = useState<RigLayerInfo[]>([]);
  const [highlightLayerId, setHighlightLayerId] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [savingRig, setSavingRig] = useState(false);

  // New decomposition dialog
  const [decomposeOpen, setDecomposeOpen] = useState(false);
  const [inputTab, setInputTab] = useState<InputSourceTab>("upload");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState("");
  const [assetChars, setAssetChars] = useState<Live2dAssetCharacter[]>([]);
  const [assetLoading, setAssetLoading] = useState(false);
  const [selectedAssetChar, setSelectedAssetChar] = useState("");
  const [selectedAssetPath, setSelectedAssetPath] = useState("");
  const [jobName, setJobName] = useState("");
  const [precision, setPrecision] = useState<Precision>("bf16");
  const [memoryMode, setMemoryMode] = useState<MemoryMode>("auto");
  const [resolution, setResolution] = useState(1280);
  const [depthResolution, setDepthResolution] = useState(768);
  const [steps, setSteps] = useState(30);
  const [seed, setSeed] = useState(42);
  const [tblrSplit, setTblrSplit] = useState(true);
  const [garmentFbSplit, setGarmentFbSplit] = useState(false);
  const [submittingDecompose, setSubmittingDecompose] = useState(false);
  const [decomposeError, setDecomposeError] = useState("");

  // Export animation options
  const [exportFormat, setExportFormat] = useState<"webp" | "webm">("webp");
  const [exportDuration, setExportDuration] = useState(3.4);
  const [exportFps, setExportFps] = useState(20);
  const [exportMaxSize, setExportMaxSize] = useState(768);
  const [exportQuality, setExportQuality] = useState(82);
  const [exportBg, setExportBg] = useState<"transparent" | "dark" | "green">("transparent");
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState<{ current: number; total: number; label: string } | null>(null);

  // Delete confirmation
  const [deleteTarget, setDeleteTarget] = useState<Live2dProjectSummary | null>(null);
  const [deleting, setDeleting] = useState(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<SVGSVGElement | null>(null);
  const engineRef = useRef<Live2dRigEngine | null>(null);
  const psdInputRef = useRef<HTMLInputElement | null>(null);
  const prevJobStateRef = useRef<string>("idle");
  const logBoxRef = useRef<HTMLDivElement | null>(null);
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });

  const syncFromEngine = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    setParams({ ...engine.params });
    setActivePreset(engine.activePreset);
    setAutoState({ ...engine.auto });
    setBackground(engine.background);
    setPaused(engine.paused);
    setAnchorMode(engine.anchorMode);
    setRigLayers(engine.getLayers());
    setAnchorHandles(engine.getAnchorHandles());
    setDiagnostics(engine.getDiagnostics());
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const next = await fetchLive2dStatus();
      setStatus(next);
      setStatusError("");
      // Auto-prefer whichever precision is already installed
      setPrecision(prev => {
        if (next.precisions[prev]?.ready) return prev;
        if (next.precisions.bf16?.ready) return "bf16";
        if (next.precisions.nf4?.ready) return "nf4";
        return prev;
      });
    } catch (cause) {
      setStatusError(cause instanceof Error ? cause.message : "상태를 불러오지 못했습니다.");
    }
  }, []);

  const refreshProjects = useCallback(async () => {
    try {
      const { projects: list } = await fetchLive2dProjects();
      setProjects(list);
      return list;
    } catch {
      return [];
    }
  }, []);

  // Initialize WebGL rig engine once canvas mounts
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || engineRef.current) return;
    try {
      engineRef.current = new Live2dRigEngine(canvas);
    } catch (cause) {
      setRigError(cause instanceof Error ? cause.message : "WebGL 2.5D 엔진 초기화에 실패했습니다.");
    }
    return () => {
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  // Track stage container size so WebGL canvas and SVG anchor overlay share exact aspect-fitted pixel bounds
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      setStageSize(prev => (prev.w === w && prev.h === h ? prev : { w, h }));
    };
    measure();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", measure);
      return () => window.removeEventListener("resize", measure);
    }
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [active]);

  useEffect(() => {
    if (!active) return;
    void refreshStatus();
    void refreshProjects();
  }, [active, refreshStatus, refreshProjects]);

  // Poll status while a decomposition job is running
  useEffect(() => {
    if (!active) return;
    const isRunning = status?.job?.state === "running";
    const interval = isRunning ? 1500 : 10000;
    const timer = window.setInterval(() => {
      void refreshStatus();
    }, interval);
    return () => window.clearInterval(timer);
  }, [active, status?.job?.state, refreshStatus]);

  // Auto-open completed decomposition project
  const openProject = useCallback(async (projectId: string) => {
    const engine = engineRef.current;
    if (!engine) return;
    setLoadingProject(true);
    setRigError("");
    try {
      const { project } = await fetchLive2dProject(projectId);
      setActiveProject(project);
      if (project.has_psd) {
        const res = await fetch(live2dProjectFileUrl(project.id, "result.psd"), { cache: "no-store" });
        if (!res.ok) throw new Error(`PSD 파일을 불러오지 못했습니다. (HTTP ${res.status})`);
        const buf = await res.arrayBuffer();
        engine.loadFromPsdBuffer(buf);
      } else if (project.layers.length) {
        const loaded = await Promise.all(
          project.layers.map(async (layer) => ({
            name: layer.name,
            left: layer.left,
            top: layer.top,
            imageData: await loadImageData(live2dProjectFileUrl(project.id, `layers/${layer.file}`)),
          })),
        );
        engine.loadFromLayerImages(project.width, project.height, loaded);
      } else {
        throw new Error("이 프로젝트에는 리깅할 PSD 또는 파츠 레이어가 없습니다.");
      }
      engine.resetParams();
      if (project.rig_settings) {
        engine.restoreSettings(project.rig_settings);
      }
      setZoom(1);
      syncFromEngine();
    } catch (cause) {
      setRigError(cause instanceof Error ? cause.message : "2.5D 리깅 모델을 불러오지 못했습니다.");
    } finally {
      setLoadingProject(false);
    }
  }, [syncFromEngine]);

  useEffect(() => {
    const job = status?.job;
    if (!job) return;
    if (prevJobStateRef.current === "running" && job.state === "succeeded" && job.project_id) {
      notify("See-through 파츠 분해가 완료되었습니다. 2.5D 자동 리깅을 불러옵니다.");
      void refreshProjects().then(() => openProject(job.project_id));
    }
    prevJobStateRef.current = job.state;
  }, [status?.job, notify, refreshProjects, openProject]);

  useEffect(() => {
    if (logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [status?.job?.logs?.length]);

  useEffect(() => {
    if (!uploadFile) {
      setUploadPreviewUrl("");
      return;
    }
    const url = URL.createObjectURL(uploadFile);
    setUploadPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [uploadFile]);

  async function openDecomposeDialog() {
    setDecomposeError("");
    setDecomposeOpen(true);
    if (!assetChars.length) {
      setAssetLoading(true);
      try {
        const { characters } = await fetchLive2dAssets();
        setAssetChars(characters);
        if (characters.length && !selectedAssetChar) {
          setSelectedAssetChar(characters[0].character);
        }
      } catch {
        // ignore asset listing failure; upload tab still works
      } finally {
        setAssetLoading(false);
      }
    }
  }

  async function handleStartDecompose() {
    if (submittingDecompose) return;
    setDecomposeError("");
    if (inputTab === "upload" && !uploadFile) {
      setDecomposeError("분해할 캐릭터 이미지를 선택해 주세요.");
      return;
    }
    if (inputTab === "asset" && !selectedAssetPath) {
      setDecomposeError("에셋에서 캐릭터 이미지를 선택해 주세요.");
      return;
    }
    setSubmittingDecompose(true);
    try {
      const { job } = await startLive2dDecompose({
        file: inputTab === "upload" ? uploadFile : null,
        assetPath: inputTab === "asset" ? selectedAssetPath : "",
        name: jobName.trim() || undefined,
        precision,
        memoryMode,
        resolution,
        depthResolution,
        steps,
        seed,
        tblrSplit,
        garmentFbSplit,
      });
      setStatus(prev => (prev ? { ...prev, job } : prev));
      setDecomposeOpen(false);
      notify("See-through 파츠 분해를 시작했습니다.");
    } catch (cause) {
      setDecomposeError(cause instanceof Error ? cause.message : "분해 작업을 시작하지 못했습니다.");
    } finally {
      setSubmittingDecompose(false);
    }
  }

  async function handleCancelDecompose() {
    try {
      const { job } = await cancelLive2dDecompose();
      setStatus(prev => (prev ? { ...prev, job } : prev));
      notify("작업 중단을 요청했습니다.");
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "중단 요청에 실패했습니다.");
    }
  }

  async function handleImportPsd(file: File) {
    setRigError("");
    setLoadingProject(true);
    try {
      const { project } = await importLive2dPsd(file);
      notify(`PSD '${project.name}'을(를) 불러왔습니다.`);
      await refreshProjects();
      await openProject(project.id);
    } catch (cause) {
      setRigError(cause instanceof Error ? cause.message : "PSD를 가져오지 못했습니다.");
      setLoadingProject(false);
    }
  }

  async function handleSaveRig() {
    const engine = engineRef.current;
    if (!engine || !activeProject || savingRig) return;
    setSavingRig(true);
    try {
      const snapshot = engine.snapshotSettings();
      const { project } = await saveLive2dRigSettings(activeProject.id, snapshot as unknown as Record<string, unknown>);
      setActiveProject(project);
      notify("현재 2.5D 리깅·레이어·앵커 설정을 저장했습니다.");
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "설정을 저장하지 못했습니다.");
    } finally {
      setSavingRig(false);
    }
  }

  async function handleDeleteProject() {
    if (!deleteTarget || deleting) return;
    setDeleting(true);
    try {
      await deleteLive2dProject(deleteTarget.id);
      if (activeProject?.id === deleteTarget.id) {
        setActiveProject(null);
        setDiagnostics(null);
        setRigLayers([]);
        setAnchorHandles([]);
      }
      setDeleteTarget(null);
      await refreshProjects();
      notify("프로젝트를 삭제했습니다.");
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "프로젝트를 삭제하지 못했습니다.");
    } finally {
      setDeleting(false);
    }
  }

  async function handleExportAnimation() {
    const engine = engineRef.current;
    if (!engine || !activeProject || exporting) return;
    setExporting(true);
    setExportProgress({ current: 0, total: Math.round(exportDuration * exportFps), label: "2.5D 프레임 렌더링 중…" });
    try {
      // Fallback to browser MediaRecorder for WebM if FFmpeg is unavailable on backend
      if (exportFormat === "webm" && !status?.ffmpeg_ready && typeof MediaRecorder !== "undefined" && canvasRef.current) {
        const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find(m => MediaRecorder.isTypeSupported(m));
        if (!mime) throw new Error("이 브라우저에서 WebM 녹화를 지원하지 않으며 FFmpeg도 설치되어 있지 않습니다.");
        setExportProgress({ current: 0, total: 100, label: "브라우저 WebM 실시간 녹화 중…" });
        const stream = canvasRef.current.captureStream(exportFps);
        const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 4_000_000 });
        const chunks: BlobPart[] = [];
        rec.ondataavailable = (ev) => { if (ev.data.size > 0) chunks.push(ev.data); };
        const finished = new Promise<Blob>((resolve, reject) => {
          rec.onstop = () => resolve(new Blob(chunks, { type: mime }));
          rec.onerror = () => reject(new Error("WebM 녹화 중 오류가 발생했습니다."));
        });
        rec.start(200);
        const totalMs = Math.round(exportDuration * 1000);
        const started = performance.now();
        await new Promise<void>((resolve) => {
          const id = window.setInterval(() => {
            const pct = Math.min(100, Math.round(((performance.now() - started) / totalMs) * 100));
            setExportProgress({ current: pct, total: 100, label: `브라우저 WebM 녹화 중… (${pct}%)` });
            if (performance.now() - started >= totalMs) {
              window.clearInterval(id);
              resolve();
            }
          }, 120);
        });
        rec.stop();
        const blob = await finished;
        triggerDownload(blob, `${activeProject.name}_live2d.webm`);
        notify(`WebM 내보내기 완료 (${bytes(blob.size)})`);
        return;
      }

      const framesZip = await engine.renderLoopFramesZip({
        durationSec: exportDuration,
        fps: exportFps,
        maxSize: exportMaxSize,
        exportBg,
        onProgress: (current, total) => {
          setExportProgress({ current, total, label: `프레임 렌더링 중 (${current}/${total})…` });
        },
      });
      setExportProgress({
        current: 1,
        total: 1,
        label: exportFormat === "webp" ? "투명 Animated WebP 인코딩 중…" : "투명 VP9 WebM 인코딩 중…",
      });
      const blob = await exportLive2dAnimation({
        framesZip,
        format: exportFormat,
        fps: exportFps,
        quality: exportQuality,
        name: `${activeProject.name}_live2d`,
      });
      triggerDownload(blob, `${activeProject.name}_live2d.${exportFormat}`);
      notify(`${exportFormat === "webp" ? "투명 Animated WebP" : "투명 WebM"} 저장 완료 (${bytes(blob.size)})`);
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "애니메이션 내보내기에 실패했습니다.");
    } finally {
      setExporting(false);
      setExportProgress(null);
    }
  }

  async function handleExportPngSnapshot() {
    const engine = engineRef.current;
    if (!engine || !activeProject) return;
    try {
      const blob = await engine.captureSnapshotPng(exportBg);
      triggerDownload(blob, `${activeProject.name}_pose.png`);
      notify("현재 포즈 PNG 스냅샷을 저장했습니다.");
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "스냅샷 저장에 실패했습니다.");
    }
  }

  function handleExportCleanPsd() {
    const engine = engineRef.current;
    if (!engine || !activeProject) return;
    const blob = engine.writeCleanPsdBlob();
    if (!blob) {
      notify("정리할 PSD 데이터가 없습니다.");
      return;
    }
    triggerDownload(blob, `${activeProject.name}_clean.psd`);
    notify(`노이즈 정리 경량 PSD 저장 완료 (${bytes(blob.size)})`);
  }

  function startAnchorDrag(event: React.PointerEvent, handle: RigAnchorHandle) {
    const engine = engineRef.current;
    const svgEl = overlayRef.current;
    if (!engine || !svgEl) return;
    event.preventDefault();
    event.stopPropagation();
    const pointerId = event.pointerId;
    const rect = svgEl.getBoundingClientRect();
    const toPsd = (ev: PointerEvent | React.PointerEvent) => ({
      x: ((ev.clientX - rect.left) / Math.max(1, rect.width)) * engine.width,
      y: ((ev.clientY - rect.top) / Math.max(1, rect.height)) * engine.height,
    });
    const start = toPsd(event);
    const base = { dx: engine.anchorOffsets[handle.key]?.dx || 0, dy: engine.anchorOffsets[handle.key]?.dy || 0 };
    if (handle.cls === "close") {
      engine.anchorPreview = handle.key.includes("L") ? "L" : "R";
    }
    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      const p = toPsd(ev);
      const next: { dx?: number; dy?: number } = {};
      if (handle.axes.includes("dx")) next.dx = Math.round(base.dx + p.x - start.x);
      if (handle.axes.includes("dy")) next.dy = Math.round(base.dy + p.y - start.y);
      engine.setAnchorOffset(handle.key, next);
      setAnchorHandles(engine.getAnchorHandles());
    };
    const onUp = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      engine.anchorPreview = null;
      setAnchorHandles(engine.getAnchorHandles());
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  }

  const currentAssetItems = useMemo(
    () => assetChars.find(c => c.character === selectedAssetChar)?.items ?? [],
    [assetChars, selectedAssetChar],
  );
  const bf16 = status?.precisions?.bf16;
  const nf4 = status?.precisions?.nf4;
  const anyModelReady = Boolean(bf16?.ready || nf4?.ready);
  const job = status?.job;
  const jobRunning = job?.state === "running";
  const highlightedLayer = highlightLayerId ? rigLayers.find(l => l.id === highlightLayerId) : null;
  const fitBox = useMemo(() => {
    const mw = diagnostics?.width || 1024;
    const mh = diagnostics?.height || 1024;
    if (stageSize.w <= 0 || stageSize.h <= 0) return null;
    const s = Math.min(stageSize.w / mw, stageSize.h / mh);
    return { width: Math.max(1, Math.round(mw * s)), height: Math.max(1, Math.round(mh * s)) };
  }, [stageSize.w, stageSize.h, diagnostics?.width, diagnostics?.height]);
  const scaleUnit = diagnostics ? diagnostics.width / Math.max(1, (fitBox?.width || 560) * zoom) : 1;

  return <div className="live2d-lab">
    {/* 1. Readiness & ComfyUI Status */}
    <Panel title="See-through 준비 상태" aside={<button type="button" className="button secondary" onClick={() => void refreshStatus()}><RefreshCw size={14} />새로고침</button>}>
      {statusError && <p className="field-error" style={{ padding: "12px 18px 0" }} role="alert">{statusError}</p>}
      <div className="live2d-status-grid">
        <div className="live2d-status-card">
          <div className="live2d-status-card-top">
            <strong>BF16 모델 (고품질)</strong>
            <Badge tone={bf16?.ready ? "green" : "neutral"}>{bf16?.ready ? "설치 완료" : "미설치"}</Badge>
          </div>
          <small>{bf16 ? `${bytes(bf16.total_bytes)} · ${bf16.ready ? "바로 사용 가능 (저VRAM 시 Block Swap 지원)" : `누락 파일 ${bf16.missing_count}개`}` : "확인 중…"}</small>
        </div>
        <div className="live2d-status-card">
          <div className="live2d-status-card-top">
            <strong>NF4 양자화 모델 (저VRAM)</strong>
            <Badge tone={nf4?.ready ? "green" : "neutral"}>{nf4?.ready ? "설치 완료" : "미설치"}</Badge>
          </div>
          <small>{nf4 ? `${bytes(nf4.total_bytes)} · ${nf4.ready ? "바로 사용 가능 (8GB+ GPU 권장)" : `누락 파일 ${nf4.missing_count}개`}` : "확인 중…"}</small>
        </div>
        <div className="live2d-status-card">
          <div className="live2d-status-card-top">
            <strong>ComfyUI 연결 · 노드</strong>
            <Badge tone={status?.comfy.running && status?.comfy.node_available ? "green" : "rose"}>
              {status?.comfy.running ? (status.comfy.node_available ? "준비 완료" : "재시작 필요") : "미실행"}
            </Badge>
          </div>
          <small>
            {status?.comfy.running
              ? status.comfy.node_available
                ? `Comfy#${status.comfy.instance_id ?? 1} (${status.comfy.url}) 연결됨`
                : "See-through 노드를 불러오려면 Comfy 실행 관리에서 ComfyUI를 재시작하세요."
              : "분해 실행 시 Comfy 실행 관리에서 ComfyUI가 실행 중이어야 합니다."}
          </small>
        </div>
      </div>
      <div className="live2d-status-actions">
        <button type="button" className="button secondary" onClick={() => navigate("setting", "workflows", "tab=실험적")}>
          <Workflow size={14} />워크플로우 관리 → 실험적에서 모델 설치/정리
        </button>
        {(!status?.comfy.running || !status?.comfy.node_available) && <button type="button" className="button secondary" onClick={() => navigate("setting", "comfy-runtime")}>
          Comfy 실행 관리 열기
        </button>}
      </div>
    </Panel>

    {/* 2. Running job progress */}
    {job && job.state !== "idle" && <Panel title="See-through 파츠 분해 진행" aside={<Badge tone={job.state === "succeeded" ? "green" : job.state === "failed" ? "rose" : "lavender"}>{{ running: "진행 중", succeeded: "완료", failed: "실패", cancelled: "중단됨" }[job.state]}</Badge>}>
      <div className="panel-body form-stack">
        <div className="live2d-project-bar">
          <p role="status" style={{ margin: 0 }}>{job.phase || "준비 중…"}</p>
          {jobRunning && <button type="button" className="button secondary" disabled={job.cancel_requested} onClick={() => void handleCancelDecompose()}>
            <Square size={14} />{job.cancel_requested ? "중단 중…" : "작업 중단"}
          </button>}
        </div>
        {jobRunning && <progress className="install-progress" max={Math.max(1, job.total)} value={job.progress} />}
        {job.error && <p className="field-error" role="alert">{job.error}</p>}
        {!!job.logs?.length && <div className="install-console">
          <div ref={logBoxRef} className="install-console-output" role="log" aria-label="See-through 실행 로그">
            {job.logs.map(entry => <div key={entry.seq} className={entry.level === "error" ? "install-console-error" : undefined}>{entry.message}</div>)}
          </div>
        </div>}
      </div>
    </Panel>}

    {/* 3. Saved Projects & Create/Import actions */}
    <Panel
      title={`프로젝트 (${projects.length}개)`}
      aside={<div className="live2d-project-actions">
        <button type="button" className="button primary" disabled={jobRunning} onClick={() => void openDecomposeDialog()}>
          <Plus size={15} />새 캐릭터 분해
        </button>
        <button type="button" className="button secondary" disabled={loadingProject} onClick={() => psdInputRef.current?.click()}>
          <FolderOpen size={15} />PSD 직접 열기
        </button>
        <input
          ref={psdInputRef}
          type="file"
          accept=".psd"
          hidden
          onChange={event => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (file) void handleImportPsd(file);
          }}
        />
      </div>}
    >
      {projects.length ? <div className="live2d-project-strip">
        {projects.map(project => <div key={project.id} className={`live2d-project-card ${activeProject?.id === project.id ? "active" : ""}`}>
          <button type="button" style={{ display: "flex", alignItems: "center", gap: 10, flex: 1, minWidth: 0, textAlign: "left" }} onClick={() => void openProject(project.id)}>
            <span className="live2d-project-thumb">
              {project.has_preview
                ? <img src={live2dProjectFileUrl(project.id, "preview.png")} alt={project.name} />
                : <Layers size={20} />}
            </span>
            <span className="live2d-project-meta">
              <strong title={project.name}>{project.name}</strong>
              <small>{project.width}×{project.height} · {project.precision.toUpperCase()}{project.layer_count ? ` · ${project.layer_count}파츠` : ""}</small>
            </span>
          </button>
          <button type="button" className="icon-button" aria-label={`${project.name} 삭제`} onClick={() => setDeleteTarget(project)}>
            <Trash2 size={14} />
          </button>
        </div>)}
      </div> : <div className="panel-body">
        <Empty title="저장된 LiVE 2D 프로젝트가 없습니다">
          「새 캐릭터 분해」로 단일 캐릭터 이미지를 파츠 분해하거나, 이미 분해된 See-through PSD 파일을 「PSD 직접 열기」로 바로 리깅해 보세요.
        </Empty>
      </div>}
    </Panel>

    {/* 4. 2.5D Rigging Studio */}
    <div className="live2d-studio">
      <Panel className="live2d-stage-panel" title={activeProject ? `2.5D 실시간 미리보기 · ${activeProject.name}` : "2.5D 실시간 미리보기"} aside={diagnostics && <Badge tone="lavender">{diagnostics.layerCount}파츠 · 물리 {diagnostics.strandCount}가닥</Badge>}>
        <div className="live2d-stage-toolbar">
          <div className="live2d-toolbar-group">
            {(["checker", "dark", "green"] as RigBackground[]).map(bg => <button
              key={bg}
              type="button"
              className={`live2d-chip ${background === bg ? "active" : ""}`}
              aria-pressed={background === bg}
              onClick={() => {
                setBackground(bg);
                if (engineRef.current) engineRef.current.background = bg;
              }}
            >{{ checker: "투명 격자", dark: "다크", green: "그린스크린" }[bg]}</button>)}
          </div>
          <div className="live2d-toolbar-group">
            <button type="button" className="button secondary" disabled={!diagnostics} onClick={() => {
              const engine = engineRef.current;
              if (!engine) return;
              engine.paused = !engine.paused;
              setPaused(engine.paused);
            }}>
              {paused ? <Play size={14} /> : <Pause size={14} />}
              {paused ? "재생" : "일시정지"}
            </button>
            <button
              type="button"
              className={`button ${anchorMode ? "primary" : "secondary"}`}
              disabled={!diagnostics}
              aria-pressed={anchorMode}
              onClick={() => {
                const engine = engineRef.current;
                if (!engine) return;
                engine.anchorMode = !engine.anchorMode;
                setAnchorMode(engine.anchorMode);
                setAnchorHandles(engine.getAnchorHandles());
              }}
            >
              <Crosshair size={14} />앵커 편집
            </button>
            {anchorMode && <button type="button" className="button secondary" onClick={() => {
              engineRef.current?.resetAnchors();
              syncFromEngine();
              notify("앵커 위치를 자동 감지 기본값으로 되돌렸습니다.");
            }}><RotateCcw size={14} />앵커 초기화</button>}
            <button type="button" className="button secondary" disabled={!diagnostics} onClick={() => setZoom(z => z === 1 ? 1.5 : z === 1.5 ? 2 : 1)}>
              {Math.round(zoom * 100)}%
            </button>
            <button type="button" className="button primary" disabled={!activeProject || !diagnostics || savingRig} onClick={() => void handleSaveRig()}>
              <Save size={14} />{savingRig ? "저장 중…" : "설정 저장"}
            </button>
          </div>
        </div>

        <div
          ref={stageRef}
          className={`live2d-stage ${background}`}
          onMouseMove={event => {
            const engine = engineRef.current;
            if (!engine) return;
            const targetEl = canvasRef.current || event.currentTarget;
            const rect = targetEl.getBoundingClientRect();
            const u = (event.clientX - rect.left) / Math.max(1, rect.width);
            const v = (event.clientY - rect.top) / Math.max(1, rect.height);
            engine.setMouseUv(u, v, true);
          }}
          onMouseLeave={() => engineRef.current?.setMouse(0, 0, false)}
        >
          <div className="live2d-viewport">
            <div
              className="live2d-canvas-wrap"
              style={fitBox
                ? { width: fitBox.width, height: fitBox.height, transform: `scale(${zoom})` }
                : { transform: `scale(${zoom})` }}
            >
              <canvas ref={canvasRef} className="live2d-canvas" />
              <svg
                ref={overlayRef}
                className="live2d-overlay"
                viewBox={diagnostics ? `0 0 ${diagnostics.width} ${diagnostics.height}` : "0 0 1024 1024"}
              >
                {highlightedLayer && <rect
                  className="layer-box"
                  x={highlightedLayer.x}
                  y={highlightedLayer.y}
                  width={highlightedLayer.w}
                  height={highlightedLayer.h}
                  strokeWidth={2 * scaleUnit}
                />}
                {anchorMode && anchorHandles.map(handle => <g key={handle.key}>
                  {handle.guide && <line
                    className="guide"
                    x1={handle.guide[0]}
                    x2={handle.guide[1]}
                    y1={handle.y}
                    y2={handle.y}
                    strokeWidth={1.5 * scaleUnit}
                    strokeDasharray={`${5 * scaleUnit} ${4 * scaleUnit}`}
                  />}
                  <g
                    className={`handle ${handle.cls || ""}`}
                    tabIndex={0}
                    role="button"
                    aria-label={`${handle.label} 앵커 (드래그 또는 화살표 키로 이동)`}
                    onPointerDown={ev => startAnchorDrag(ev, handle)}
                    onKeyDown={ev => {
                      const step = ev.shiftKey ? 10 : 1;
                      const map: Record<string, [number, number]> = {
                        ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
                      };
                      const delta = map[ev.key];
                      const engine = engineRef.current;
                      if (!delta || !engine) return;
                      ev.preventDefault();
                      const curOff = engine.anchorOffsets[handle.key] || {};
                      const next: { dx?: number; dy?: number } = {};
                      if (handle.axes.includes("dx")) next.dx = (curOff.dx || 0) + delta[0];
                      if (handle.axes.includes("dy")) next.dy = (curOff.dy || 0) + delta[1];
                      engine.setAnchorOffset(handle.key, next);
                      setAnchorHandles(engine.getAnchorHandles());
                    }}
                  >
                    <circle cx={handle.x} cy={handle.y} r={8 * scaleUnit} strokeWidth={2.2 * scaleUnit} />
                    <text
                      x={handle.place === "left" ? handle.x - 12 * scaleUnit : (handle.place === "above" || handle.place === "below") ? handle.x : handle.x + 12 * scaleUnit}
                      y={handle.place === "above" ? handle.y - 13 * scaleUnit : handle.place === "below" ? handle.y + 21 * scaleUnit : handle.y + 4 * scaleUnit}
                      textAnchor={handle.place === "left" ? "end" : (handle.place === "above" || handle.place === "below") ? "middle" : "start"}
                      fontSize={13 * scaleUnit}
                      strokeWidth={3 * scaleUnit}
                    >
                      {handle.label}
                    </text>
                  </g>
                </g>)}
              </svg>
            </div>
          </div>

          {(loadingProject || (!diagnostics && !rigError)) && <div className="live2d-stage-empty">
            {loadingProject ? <>
              <LoaderCircle size={26} className="spin" />
              <strong>PSD 파츠를 분석하고 자동 리깅하는 중…</strong>
            </> : <>
              <Sparkles size={26} />
              <strong>프로젝트를 선택하거나 새 캐릭터를 분해하세요</strong>
              <small>See-through로 분해된 PSD 또는 직접 불러온 파츠 PSD가 이곳에서 실시간으로 움직입니다.</small>
            </>}
          </div>}
          {rigError && <div className="live2d-stage-empty">
            <p className="field-error" role="alert">{rigError}</p>
          </div>}
        </div>

        <div className="live2d-quickbar">
          <div className="live2d-chip-row">
            <span>표정</span>
            {(Object.keys(EXPRESSION_PRESETS) as RigExpressionId[]).map(id => <button
              key={id}
              type="button"
              disabled={!diagnostics}
              className={`live2d-chip ${activePreset === id ? "active" : ""}`}
              aria-pressed={activePreset === id}
              onClick={() => {
                engineRef.current?.applyExpression(id);
                syncFromEngine();
              }}
            >{EXPRESSION_PRESETS[id].label}</button>)}
          </div>
          <div className="live2d-chip-row">
            <span>자동 모션</span>
            {AUTO_LABELS.map(({ key, label }) => <button
              key={key}
              type="button"
              disabled={!diagnostics}
              className={`live2d-chip ${autoState[key] ? "active" : ""}`}
              aria-pressed={autoState[key]}
              onClick={() => {
                engineRef.current?.setAuto(key, !autoState[key]);
                syncFromEngine();
              }}
            >{label}</button>)}
          </div>
        </div>
      </Panel>

      {/* Right Inspector */}
      <div className="live2d-inspector">
        <Panel title="리깅 · 레이어 · 내보내기">
          <div style={{ padding: "12px 16px 0" }}>
            <div className="llm-tabs" role="tablist" aria-label="LiVE 2D 작업 탭">
              <button type="button" role="tab" aria-selected={inspectorTab === "params"} onClick={() => setInspectorTab("params")}>
                <SlidersHorizontal size={13} /> 파라미터
              </button>
              <button type="button" role="tab" aria-selected={inspectorTab === "layers"} onClick={() => setInspectorTab("layers")}>
                <Layers size={13} /> 레이어 ({rigLayers.length})
              </button>
              <button type="button" role="tab" aria-selected={inspectorTab === "export"} onClick={() => setInspectorTab("export")}>
                <Download size={13} /> 내보내기
              </button>
            </div>
          </div>

          <div className="live2d-inspector-body">
            {inspectorTab === "params" && <>
              <div style={{ display: "flex", justifyContent: "flex-end" }}>
                <button type="button" className="button secondary" disabled={!diagnostics} onClick={() => {
                  engineRef.current?.resetParams();
                  syncFromEngine();
                }}><RotateCcw size={14} />파라미터 초기화</button>
              </div>
              {PARAM_GROUPS.map(group => <div key={group.title} className="live2d-param-group">
                <h3>{group.title}</h3>
                {group.fields.map(field => {
                  const [min, max] = RIG_PARAM_RANGES[field.key];
                  const val = params[field.key];
                  return <label key={field.key} className="live2d-slider-row">
                    <span>{field.label}</span>
                    <input
                      type="range"
                      min={min}
                      max={max}
                      step={field.step}
                      disabled={!diagnostics}
                      value={val}
                      onChange={ev => {
                        engineRef.current?.setParam(field.key, Number(ev.target.value));
                        syncFromEngine();
                      }}
                    />
                    <output>{val.toFixed(2)}</output>
                  </label>;
                })}
              </div>)}
            </>}

            {inspectorTab === "layers" && <>
              {!rigLayers.length ? <Empty title="레이어가 없습니다">프로젝트를 열면 자동 리깅된 파츠 레이어가 표시됩니다.</Empty> : <div className="live2d-layer-list">
                <p className="field-help" style={{ margin: "0 0 4px" }}>
                  목록 아래쪽일수록 앞(위)에 그려집니다. ↑/↓로 겹침 순서를 바꾸고, 깊이 패럴랙스로 고개·몸 회전 시 입체 이동량을 조절합니다.
                </p>
                {rigLayers.map((layer, index) => <div
                  key={layer.id}
                  className="live2d-layer-card"
                  onMouseEnter={() => setHighlightLayerId(layer.id)}
                  onMouseLeave={() => setHighlightLayerId(null)}
                >
                  <div className="live2d-layer-card-top">
                    {layer.thumb && <img src={layer.thumb} alt={layer.name} className="live2d-layer-thumb" />}
                    <div className="live2d-layer-title">
                      <strong title={layer.name}>{layer.roleLabel} {layer.side ? `(${layer.side})` : ""}</strong>
                      <small>{layer.name}{layer.synthetic ? " · 자동 보완" : ""}{layer.hasPhysics ? ` · 물리 ${layer.strandCount}가닥` : ""}</small>
                    </div>
                    <button type="button" className="icon-button" title="뒤로 이동 (아래 레이어)" aria-label="뒤로 이동" disabled={index === 0} onClick={() => {
                      engineRef.current?.moveLayer(layer.id, -1);
                      syncFromEngine();
                    }}><ArrowUp size={14} /></button>
                    <button type="button" className="icon-button" title="앞으로 이동 (위 레이어)" aria-label="앞으로 이동" disabled={index === rigLayers.length - 1} onClick={() => {
                      engineRef.current?.moveLayer(layer.id, 1);
                      syncFromEngine();
                    }}><ArrowDown size={14} /></button>
                    <button type="button" className="icon-button" aria-label={layer.visible ? "레이어 숨기기" : "레이어 보이기"} onClick={() => {
                      engineRef.current?.updateLayer(layer.id, { visible: !layer.visible });
                      syncFromEngine();
                    }}>{layer.visible ? <Eye size={15} /> : <EyeOff size={15} />}</button>
                  </div>
                  <div className="live2d-layer-controls">
                    <label>
                      불투명도 ({Math.round(layer.opacity * 100)}%)
                      <input type="range" min={0} max={1} step={0.02} value={layer.opacity} onChange={ev => {
                        engineRef.current?.updateLayer(layer.id, { opacity: Number(ev.target.value) });
                        syncFromEngine();
                      }} />
                    </label>
                    <label>
                      깊이 패럴랙스 ({layer.depth.toFixed(2)})
                      <input type="range" min={0} max={2.5} step={0.05} value={layer.depth} onChange={ev => {
                        engineRef.current?.updateLayer(layer.id, { depth: Number(ev.target.value) });
                        syncFromEngine();
                      }} />
                    </label>
                  </div>
                </div>)}
              </div>}
            </>}

            {inspectorTab === "export" && <>
              <div className="live2d-export-card">
                <h3>움직이는 에셋 내보내기 (RisuAI 호환)</h3>
                <p className="field-help" style={{ margin: 0 }}>
                  투명 배경 Animated WebP는 RisuAI 캐릭터 에셋({`{{img::}}`} · {`{{asset::}}`})에서 별도 플러그인 없이 자동 루프 재생됩니다.
                </p>
                <div className="live2d-export-grid">
                  <label className="field">출력 형식
                    <select value={exportFormat} disabled={exporting} onChange={ev => setExportFormat(ev.target.value as "webp" | "webm")}>
                      <option value="webp">Animated WebP (투명 · RisuAI 추천)</option>
                      <option value="webm">WebM 영상 (VP9 투명 지원)</option>
                    </select>
                  </label>
                  <label className="field">배경
                    <select value={exportBg} disabled={exporting} onChange={ev => setExportBg(ev.target.value as "transparent" | "dark" | "green")}>
                      <option value="transparent">투명 배경</option>
                      <option value="dark">다크 배경</option>
                      <option value="green">그린스크린</option>
                    </select>
                  </label>
                  <label className="field">루프 길이 (초)
                    <input type="number" min={1.5} max={8} step={0.2} disabled={exporting} value={exportDuration} onChange={ev => setExportDuration(Number(ev.target.value))} />
                  </label>
                  <label className="field">FPS
                    <select value={exportFps} disabled={exporting} onChange={ev => setExportFps(Number(ev.target.value))}>
                      <option value={15}>15 fps (경량)</option>
                      <option value={20}>20 fps (균형)</option>
                      <option value={24}>24 fps (부드러움)</option>
                      <option value={30}>30 fps (고프레임)</option>
                    </select>
                  </label>
                  <label className="field">최대 해상도
                    <select value={exportMaxSize} disabled={exporting} onChange={ev => setExportMaxSize(Number(ev.target.value))}>
                      <option value={512}>512 px (에셋 경량)</option>
                      <option value={768}>768 px (권장)</option>
                      <option value={1024}>1024 px (고해상도)</option>
                      <option value={0}>원본 해상도</option>
                    </select>
                  </label>
                  <label className="field">품질 ({exportQuality})
                    <input type="range" min={50} max={98} step={2} disabled={exporting} value={exportQuality} onChange={ev => setExportQuality(Number(ev.target.value))} />
                  </label>
                </div>
                {exportProgress && <div className="form-stack">
                  <small>{exportProgress.label}</small>
                  <progress className="install-progress" max={Math.max(1, exportProgress.total)} value={exportProgress.current} />
                </div>}
                <div className="live2d-export-actions">
                  <button type="button" className="button primary" disabled={!diagnostics || !activeProject || exporting} onClick={() => void handleExportAnimation()}>
                    {exporting ? <LoaderCircle size={14} className="spin" /> : <Film size={14} />}
                    {exporting ? "인코딩 중…" : exportFormat === "webp" ? "투명 Animated WebP 내보내기" : "투명 WebM 내보내기"}
                  </button>
                  <button type="button" className="button secondary" disabled={!diagnostics || !activeProject || exporting} onClick={() => void handleExportPngSnapshot()}>
                    <Camera size={14} />현재 포즈 PNG
                  </button>
                </div>
              </div>

              <div className="live2d-export-card">
                <h3>PSD · 파츠 파일 내보내기</h3>
                <p className="field-help" style={{ margin: 0 }}>
                  Photoshop, Live2D Cubism, Anime2.5DRig 등에서 바로 열어 추가 리깅이나 리터칭할 수 있습니다.
                </p>
                <div className="live2d-export-actions">
                  {activeProject?.has_psd && <a className="button secondary" href={live2dProjectPsdUrl(activeProject.id)} download>
                    <FileImage size={14} />원본 PSD 다운로드
                  </a>}
                  <button type="button" className="button secondary" disabled={!diagnostics || !activeProject} onClick={handleExportCleanPsd}>
                    <Download size={14} />정리된 경량 PSD 저장
                  </button>
                  {activeProject && !!activeProject.layers.length && <a className="button secondary" href={live2dProjectPartsZipUrl(activeProject.id)} download>
                    <FileArchive size={14} />파츠 PNG ZIP 다운로드
                  </a>}
                </div>
              </div>
            </>}
          </div>
        </Panel>
      </div>
    </div>

    {/* Decompose Modal (explicit close only, no outside click dismissal) */}
    {decomposeOpen && <Modal title="새 캐릭터 See-through 파츠 분해" onClose={() => { if (!submittingDecompose) setDecomposeOpen(false); }} closeDisabled={submittingDecompose} working={submittingDecompose}>
      <div className="form-stack">
        {!anyModelReady && <div className="settings-feedback error" role="alert">
          <p>See-through BF16 또는 NF4 모델이 설치되어 있지 않습니다. 먼저 <strong>설정 → 워크플로우 관리 → 실험적</strong> 탭에서 원하는 정밀도의 워크플로우를 설치하세요.</p>
          <button type="button" className="button secondary" onClick={() => { setDecomposeOpen(false); navigate("setting", "workflows", "tab=실험적"); }}>
            워크플로우 관리(실험적)로 이동
          </button>
        </div>}

        <div className="llm-tabs" role="tablist" aria-label="입력 이미지 소스">
          <button type="button" role="tab" aria-selected={inputTab === "upload"} onClick={() => setInputTab("upload")}>
            <Upload size={13} /> 파일 업로드
          </button>
          <button type="button" role="tab" aria-selected={inputTab === "asset"} onClick={() => setInputTab("asset")}>
            <Layers size={13} /> 에셋에서 불러오기
          </button>
        </div>

        {inputTab === "upload" ? <div className="form-stack">
          <label className="field">캐릭터 이미지 (투명 배경 PNG/WebP 권장)
            <input type="file" accept="image/png,image/webp,image/jpeg" onChange={ev => {
              const f = ev.target.files?.[0] || null;
              setUploadFile(f);
              if (f && !jobName) setJobName(f.name.replace(/\.[^.]+$/, ""));
            }} />
          </label>
          {uploadPreviewUrl && <div className="live2d-upload-preview">
            <img src={uploadPreviewUrl} alt="선택한 이미지 미리보기" />
            <div><strong>{uploadFile?.name}</strong><p className="field-help">{bytes(uploadFile?.size || 0)}</p></div>
          </div>}
        </div> : <div className="live2d-asset-picker">
          {assetLoading ? <p role="status">에셋 캐릭터 목록을 불러오는 중…</p> : !assetChars.length ? <Empty title="에셋 이미지가 없습니다">에셋 생성에서 이미지를 먼저 준비하거나 파일 업로드를 사용하세요.</Empty> : <>
            <label className="field">캐릭터 선택
              <select value={selectedAssetChar} onChange={ev => { setSelectedAssetChar(ev.target.value); setSelectedAssetPath(""); }}>
                {assetChars.map(c => <option key={c.character} value={c.character}>{c.character} ({c.items.length})</option>)}
              </select>
            </label>
            <div className="live2d-asset-grid">
              {currentAssetItems.map(item => <button
                key={item.relative_path}
                type="button"
                className={`live2d-asset-option ${selectedAssetPath === item.relative_path ? "selected" : ""}`}
                onClick={() => {
                  setSelectedAssetPath(item.relative_path);
                  setJobName(`${selectedAssetChar}_${item.outfit}_${item.expression}`);
                }}
              >
                <img src={live2dAssetFileUrl(item.relative_path)} alt={`${item.outfit} ${item.expression}`} loading="lazy" />
                <small title={`${item.outfit} / ${item.expression}`}>{item.outfit}</small>
                <small>{item.expression}</small>
              </button>)}
            </div>
          </>}
        </div>}

        <label className="field">프로젝트 이름
          <input type="text" maxLength={80} placeholder="비워두면 파일명 사용" value={jobName} onChange={ev => setJobName(ev.target.value)} />
        </label>

        <div className="two-columns">
          <label className="field">모델 정밀도
            <select value={precision} onChange={ev => setPrecision(ev.target.value as Precision)}>
              <option value="bf16" disabled={!bf16?.ready}>BF16 (고품질 · 12.5GB){bf16?.ready ? "" : " — 미설치"}</option>
              <option value="nf4" disabled={!nf4?.ready}>NF4 양자화 (저VRAM · 5.3GB){nf4?.ready ? "" : " — 미설치"}</option>
            </select>
          </label>
          <label className="field">VRAM 메모리 모드
            <select value={memoryMode} onChange={ev => setMemoryMode(ev.target.value as MemoryMode)}>
              <option value="auto">자동 (14.5GB 미만 BF16은 Block Swap)</option>
              <option value="standard">표준 (최고 속도 · 16GB+ 권장)</option>
              <option value="block_swap" disabled={precision === "nf4"}>Block Swap (BF16 저VRAM ~8GB)</option>
              <option value="group_offload">Group Offload (최소 VRAM · 느림)</option>
            </select>
          </label>
        </div>

        <div className="two-columns">
          <label className="field">분해 해상도
            <select value={resolution} onChange={ev => setResolution(Number(ev.target.value))}>
              <option value={1024}>1024 px (빠름 · 저VRAM)</option>
              <option value={1280}>1280 px (기본 권장)</option>
              <option value={1536}>1536 px (고해상도)</option>
            </select>
          </label>
          <label className="field">깊이 추정 해상도
            <select value={depthResolution} onChange={ev => setDepthResolution(Number(ev.target.value))}>
              <option value={512}>512 px (저VRAM)</option>
              <option value={768}>768 px (기본 권장)</option>
              <option value={1024}>1024 px</option>
            </select>
          </label>
        </div>

        <div className="two-columns">
          <label className="field">추론 스텝 (10~50)
            <input type="number" min={10} max={50} value={steps} onChange={ev => setSteps(Number(ev.target.value))} />
          </label>
          <label className="field">시드
            <input type="number" min={0} max={2147483647} value={seed} onChange={ev => setSeed(Number(ev.target.value))} />
          </label>
        </div>

        <Toggle label="좌우 대칭 파츠 분리 (눈·귀·손 좌/우 자동 분리)" checked={tblrSplit} onChange={setTblrSplit} />
        <Toggle label="의상 앞/뒤 자동 분리 (망토·코트·트임 의상용)" checked={garmentFbSplit} onChange={setGarmentFbSplit} />

        {decomposeError && <p className="field-error" role="alert">{decomposeError}</p>}

        <div className="modal-actions">
          <button type="button" className="button secondary" disabled={submittingDecompose} onClick={() => setDecomposeOpen(false)}>취소</button>
          <button type="button" className="button primary" disabled={submittingDecompose || !status?.precisions?.[precision]?.ready} onClick={() => void handleStartDecompose()}>
            {submittingDecompose ? <LoaderCircle size={14} className="spin" /> : <Sparkles size={14} />}
            {submittingDecompose ? "요청 중…" : "분해 시작"}
          </button>
        </div>
      </div>
    </Modal>}

    {/* Delete Project Confirmation Modal */}
    {deleteTarget && <Modal title="프로젝트 삭제" onClose={() => { if (!deleting) setDeleteTarget(null); }} closeDisabled={deleting} working={deleting}>
      <div className="form-stack">
        <p><strong>{deleteTarget.name}</strong> 프로젝트와 분해된 PSD·파츠 파일을 삭제할까요?</p>
        <div className="modal-actions">
          <button type="button" className="button secondary" disabled={deleting} onClick={() => setDeleteTarget(null)}>취소</button>
          <button type="button" className="button danger" disabled={deleting} onClick={() => void handleDeleteProject()}>
            <Trash2 size={14} />{deleting ? "삭제 중…" : "삭제"}
          </button>
        </div>
      </div>
    </Modal>}
  </div>;
}
