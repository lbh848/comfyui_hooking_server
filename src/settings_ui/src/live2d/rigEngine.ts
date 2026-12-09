/*
 * Real-time 2.5D rigging & animation engine for Comfy공방 실험실 (LiVE 2D 화).
 * Powered by Anime2.5DRig core (MIT License, Copyright (c) 2026 hakoniwa).
 */
import { zipSync } from "fflate";
import { getRigVendor } from "./vendorBridge";

export type RigExpressionId =
  | "neutral"
  | "smile"
  | "usume"
  | "surprise"
  | "jito"
  | "winkL"
  | "winkR";

export type RigAutoKey = "idle" | "blink" | "rand" | "talk" | "mouse" | "phys";
export type RigBackground = "checker" | "dark" | "green";

export interface RigParams {
  angleX: number;
  angleY: number;
  angleZ: number;
  eyeOpenL: number;
  eyeOpenR: number;
  eyeX: number;
  eyeY: number;
  brow: number;
  mouthOpen: number;
  mouthForm: number;
  mouthCY: number;
  body: number;
  physAmp: number;
  soft: number;
  browAngL: number;
  browAngR: number;
  browAngSym: number;
  bangL: number;
  bangC: number;
  bangR: number;
  armY: number;
  armPos: number;
  bust: number;
  bustY: number;
  irisScale: number;
  mouthEase: number;
  eyeEase: number;
  fhAmp: number;
  fhSoft: number;
  eyeCY: number;
  eyeCAng: number;
  mouthCAng: number;
  eyeScaleL: number;
  eyeScaleR: number;
  mouthScale: number;
  accAmp: number;
}

export const DEFAULT_RIG_PARAMS: RigParams = {
  angleX: 0,
  angleY: 0,
  angleZ: 0,
  eyeOpenL: 1,
  eyeOpenR: 1,
  eyeX: 0,
  eyeY: 0,
  brow: 0,
  mouthOpen: 0,
  mouthForm: 0,
  mouthCY: 0,
  body: 0,
  physAmp: 2,
  soft: 2,
  browAngL: 0,
  browAngR: 0,
  browAngSym: 0,
  bangL: 0,
  bangC: 0,
  bangR: 0,
  armY: 0,
  armPos: 0,
  bust: 2.5,
  bustY: 1,
  irisScale: 1,
  mouthEase: 0.72,
  eyeEase: 0.3,
  fhAmp: 2,
  fhSoft: 0.4,
  eyeCY: 0,
  eyeCAng: 0,
  mouthCAng: 0,
  eyeScaleL: 1,
  eyeScaleR: 1,
  mouthScale: 1,
  accAmp: 1,
};

export const RIG_PARAM_RANGES: Record<keyof RigParams, [number, number]> = {
  angleX: [-1, 1],
  angleY: [-1, 1],
  angleZ: [-1, 1],
  eyeOpenL: [0, 1],
  eyeOpenR: [0, 1],
  eyeX: [-1, 1],
  eyeY: [-1, 1],
  brow: [-1, 1],
  mouthOpen: [0, 1],
  mouthForm: [-1, 1],
  mouthCY: [-1, 1],
  body: [-1, 1],
  physAmp: [0, 5],
  soft: [0, 5],
  browAngL: [-1, 1],
  browAngR: [-1, 1],
  browAngSym: [-1, 1],
  bangL: [-1, 1],
  bangC: [-1, 1],
  bangR: [-1, 1],
  armY: [-1, 1],
  armPos: [-1, 1],
  bust: [0, 5],
  bustY: [-1, 2],
  irisScale: [0.5, 1.4],
  mouthEase: [0, 1],
  eyeEase: [0, 1],
  fhAmp: [0, 5],
  fhSoft: [0, 2],
  eyeCY: [-1, 1],
  eyeCAng: [-1, 1],
  mouthCAng: [-1, 1],
  eyeScaleL: [0.6, 1.5],
  eyeScaleR: [0.6, 1.5],
  mouthScale: [0.6, 1.5],
  accAmp: [0, 4],
};

export const EXPRESSION_PRESETS: Record<
  RigExpressionId,
  { label: string; values: Partial<RigParams> }
> = {
  neutral: {
    label: "기본",
    values: { eyeOpenL: 1, eyeOpenR: 1, brow: 0, mouthOpen: 0, mouthForm: 0, irisScale: 1 },
  },
  smile: {
    label: "미소",
    values: { eyeOpenL: 0, eyeOpenR: 0, brow: 0.45, mouthOpen: 0, mouthForm: 0.9, irisScale: 1 },
  },
  usume: {
    label: "실눈 웃음",
    values: { eyeOpenL: 0.5, eyeOpenR: 0.5, brow: 0.35, mouthOpen: 1, mouthForm: 0.8, irisScale: 1 },
  },
  surprise: {
    label: "놀람",
    values: { eyeOpenL: 1, eyeOpenR: 1, brow: 1, mouthOpen: 0.75, mouthForm: -0.1, irisScale: 0.7 },
  },
  jito: {
    label: "지토",
    values: { eyeOpenL: 0.4, eyeOpenR: 0.4, brow: -0.6, mouthOpen: 0, mouthForm: -0.4, irisScale: 1 },
  },
  winkL: {
    label: "왼쪽 윙크",
    values: { eyeOpenL: 0, eyeOpenR: 1, brow: 0.2, mouthOpen: 0.4, mouthForm: 0.7, irisScale: 1 },
  },
  winkR: {
    label: "오른쪽 윙크",
    values: { eyeOpenL: 1, eyeOpenR: 0, brow: 0.2, mouthOpen: 0.4, mouthForm: 0.7, irisScale: 1 },
  },
};

export const ROLE_LABELS_KO: Record<string, string> = {
  "front hair": "앞머리",
  "back hair": "뒷머리",
  "side hair": "옆머리",
  ahoge: "바보털",
  hair: "머리카락",
  face: "얼굴",
  facedetail: "볼/얼굴 디테일",
  eyewhite: "흰자",
  irides: "눈동자",
  eyelash: "속눈썹",
  eyebrow: "눈썹",
  eye_close: "감은 눈",
  eye_close2: "감은 눈(길게)",
  mouth_open: "벌린 입",
  mouth_close: "닫힌 입",
  nose: "코",
  ears: "귀",
  earwear: "귀장식",
  neck: "목",
  neckwear: "목장식",
  topwear: "상의/몸통",
  topwear_back: "상의/망토(뒤)",
  bottomwear: "하의",
  bottomwear_back: "하의(뒤)",
  handwear: "팔/손",
  legwear: "다리",
  footwear: "신발",
  headwear: "머리장식",
  eyewear: "안경",
  tail: "꼬리",
  wings: "날개",
  objects: "소품",
};

export interface RigLayerInfo {
  id: string;
  name: string;
  baseName: string;
  roleLabel: string;
  side: string | null;
  group: string;
  visible: boolean;
  opacity: number;
  depth: number;
  defaultDepth: number;
  x: number;
  y: number;
  w: number;
  h: number;
  synthetic: boolean;
  hasPhysics: boolean;
  strandCount: number;
  thumb: string;
}

export interface RigAnchorHandle {
  key: string;
  label: string;
  x: number;
  y: number;
  axes: ("dx" | "dy")[];
  cls?: string;
  guide?: [number, number];
  place?: "left" | "above" | "right" | "below";
}

export interface RigAnchorOffsets {
  [key: string]: { dx?: number; dy?: number };
}

export interface RigSavedSettings {
  params: RigParams;
  preset: RigExpressionId | null;
  auto: Record<RigAutoKey, boolean>;
  background: RigBackground;
  anchors: RigAnchorOffsets;
  layers: { id: string; visible: boolean; opacity: number; depth: number }[];
}

export interface RigDiagnostics {
  layerCount: number;
  strandCount: number;
  width: number;
  height: number;
  warnings: string[];
}

const FRONTISH: Record<string, number> = { "front hair": 1, "side hair": 1, ahoge: 1 };

function clamp(v: number, a: number, b: number): number {
  return v < a ? a : v > b ? b : v;
}

function smooth(t: number): number {
  const c = clamp(t, 0, 1);
  return c * c * (3 - 2 * c);
}

function makeThumb(img: ImageData): string {
  try {
    const s = Math.min(1, 64 / Math.max(img.width, img.height));
    const tw = Math.max(1, Math.round(img.width * s));
    const th = Math.max(1, Math.round(img.height * s));
    const full = document.createElement("canvas");
    full.width = img.width;
    full.height = img.height;
    full.getContext("2d")?.putImageData(img, 0, 0);
    const t = document.createElement("canvas");
    t.width = tw;
    t.height = th;
    const ctx = t.getContext("2d");
    if (!ctx) return "";
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(full, 0, 0, tw, th);
    return t.toDataURL("image/png");
  } catch {
    return "";
  }
}

export class Live2dRigEngine {
  private canvas: HTMLCanvasElement;
  private gl: WebGLRenderingContext;
  private renderer: any;
  private vendor = getRigVendor();

  public width = 1024;
  public height = 1024;
  private layers: any[] = [];
  private currentRig: any = null;
  private lastPsd: any = null;
  private baseAnchors: any = null;
  private A: any = null;
  private FS = 1;
  private NP: any = null;
  private BP: any = null;
  private FC: any = null;
  private CHEST: any = null;
  private hasEyeClose2 = false;
  private maskFailed = false;

  public params: RigParams = { ...DEFAULT_RIG_PARAMS };
  private cur: RigParams = { ...DEFAULT_RIG_PARAMS };
  public activePreset: RigExpressionId | null = null;
  public auto: Record<RigAutoKey, boolean> = {
    idle: true,
    blink: true,
    rand: false,
    talk: false,
    mouse: true,
    phys: true,
  };
  public background: RigBackground = "checker";
  public anchorOffsets: RigAnchorOffsets = {};
  public anchorMode = false;
  public anchorPreview: "L" | "R" | null = null;
  public paused = false;

  private mouse = { x: 0, y: 0, in: false };
  private bounce = { x: 0, v: 0, dy: 0 };
  private blinkT = -1;
  private blinkVariant = 1;
  private blinkBounceStarted = false;
  private irisBounceT = -1;
  private nextBlink = 1800;
  private rnd = { ax: 0, ay: 0, az: 0, bd: 0, ex: 0, ey: 0 };
  private nextRnd = 0;
  private talkOn = false;
  private talkV = 0;
  private talkTgt = 0;
  private nextTalkState = 0;
  private nextSyl = 0;

  private rafId = 0;
  private lastTime = 0;
  private simTime = 0;
  private lastFrame: any = null;
  private dirty = true;
  private disposed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl", {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) {
      throw new Error("이 브라우저에서 WebGL을 사용할 수 없습니다. 하드웨어 가속을 확인해 주세요.");
    }
    this.gl = gl;
    this.renderer = this.vendor.RigRenderer.create(gl);
    this.startLoop();
  }

  public dispose(): void {
    this.disposed = true;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.clearLayers();
  }

  private clearLayers(): void {
    for (const L of this.layers) {
      try {
        this.renderer.dispose(L);
      } catch {
        // ignore WebGL cleanup failures on unmount
      }
    }
    this.layers = [];
  }

  public loadFromPsdBuffer(buffer: ArrayBuffer): RigDiagnostics {
    const { agPsd, RigRuntime, Rigger, GenericParts } = this.vendor;
    RigRuntime.validateHeader(buffer);
    const options = { useImageData: true, skipThumbnail: true, skipCompositeImageData: true };
    const headerOnly = agPsd.readPsd(new Uint8Array(buffer), { ...options, skipLayerImageData: true });
    Rigger.validatePsd(headerOnly);
    const psd = agPsd.readPsd(new Uint8Array(buffer), { ...options, skipCompositeImageData: false });
    Rigger.cleanPsdLayers(psd);
    const generic = GenericParts
      ? { eyeL: GenericParts.get("eyeL"), eyeR: GenericParts.get("eyeR"), mouth: GenericParts.get("mouth") }
      : undefined;
    const rig = Rigger.buildRig(psd, generic ? { generic } : {});
    this.lastPsd = psd;
    this.applyRig(rig);
    return this.getDiagnostics();
  }

  public loadFromLayerImages(
    width: number,
    height: number,
    entries: { name: string; left: number; top: number; imageData: ImageData }[],
  ): RigDiagnostics {
    const { Rigger, GenericParts } = this.vendor;
    const syntheticPsd = {
      width,
      height,
      children: entries.map((e) => ({
        name: e.name,
        left: e.left,
        top: e.top,
        right: e.left + e.imageData.width,
        bottom: e.top + e.imageData.height,
        hidden: false,
        opacity: 1,
        imageData: e.imageData,
      })),
    };
    Rigger.cleanPsdLayers(syntheticPsd);
    const generic = GenericParts
      ? { eyeL: GenericParts.get("eyeL"), eyeR: GenericParts.get("eyeR"), mouth: GenericParts.get("mouth") }
      : undefined;
    const rig = Rigger.buildRig(syntheticPsd, generic ? { generic } : {});
    this.lastPsd = syntheticPsd;
    this.applyRig(rig);
    return this.getDiagnostics();
  }

  private applyRig(rig: any): void {
    const { RigRuntime, Rigger } = this.vendor;
    const prepared: any[] = [];
    const W = rig.canvas.w;
    const maxTexture = this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE);
    const maxViewport = this.gl.getParameter(this.gl.MAX_VIEWPORT_DIMS);
    if (W > maxViewport[0] || rig.canvas.h > maxViewport[1] || W > maxTexture || rig.canvas.h > maxTexture) {
      throw new Error(`모델 크기가 현재 GPU 텍스처 한도(${Math.min(maxViewport[0], maxTexture)}px)를 초과합니다.`);
    }

    try {
      for (const Lr of rig.layers) {
        const L: any = Object.assign({ visible: true, opacity: 1 }, Lr, {
          id: `${Lr.z}:${Lr.name}`,
        });
        delete L.img;
        L.defaultDepth = L.depth;
        L.defaultOpacity = L.opacity;
        prepared.push(L);

        const cell = (L.phys ? 30 : 42) * Math.max(0.6, W / 768);
        const { nx, ny } = RigRuntime.meshSize(L.w, L.h, cell);
        const nv = (nx + 1) * (ny + 1);
        const base = new Float32Array(nv * 2);
        const uv = new Float32Array(nv * 2);
        let k = 0;
        for (let j = 0; j <= ny; j++) {
          for (let i = 0; i <= nx; i++) {
            base[k] = L.x + (L.w * i) / nx;
            base[k + 1] = L.y + (L.h * j) / ny;
            uv[k] = i / nx;
            uv[k + 1] = j / ny;
            k += 2;
          }
        }
        const idx = new Uint16Array(nx * ny * 6);
        let q = 0;
        for (let j = 0; j < ny; j++) {
          for (let i = 0; i < nx; i++) {
            const a = j * (nx + 1) + i;
            const b = a + 1;
            const c = a + nx + 1;
            const d = c + 1;
            idx[q++] = a;
            idx[q++] = b;
            idx[q++] = c;
            idx[q++] = b;
            idx[q++] = d;
            idx[q++] = c;
          }
        }
        L.base = base;
        L.cur = new Float32Array(base);
        L.bn = Rigger.baseName(L.name.replace(/_(l|r)$/, ""));

        if (L.strands && L.strands.length) {
          const S = L.strands;
          const nS = S.length;
          let spacing = 120;
          if (nS > 1) {
            const ds: number[] = [];
            for (let s = 1; s < nS; s++) ds.push(S[s].x - S[s - 1].x);
            ds.sort((a, b) => a - b);
            spacing = ds[ds.length >> 1];
          }
          const sig = Math.max(1, spacing * 0.6);
          L.sw = new Float32Array(nv * nS);
          L.su = new Float32Array(nv);
          L.spr = S.map((_: unknown, i: number) => ({
            stiff: { x: 0, v: 0, dx: 0 },
            soft: { x: 0, v: 0, dx: 0 },
            phase: i * 1.37 + L.z,
          }));
          for (let v = 0; v < nv; v++) {
            const x = base[v * 2];
            const y = base[v * 2 + 1];
            let tot = 0;
            for (let s = 0; s < nS; s++) {
              const w = Math.exp(-Math.pow((x - S[s].x) / sig, 2));
              L.sw[v * nS + s] = w;
              tot += w;
            }
            let rY = 0;
            let tY = 0;
            if (tot > 1e-6) {
              for (let s = 0; s < nS; s++) {
                L.sw[v * nS + s] /= tot;
                rY += L.sw[v * nS + s] * S[s].rootY;
                tY += L.sw[v * nS + s] * S[s].tipY;
              }
            } else {
              L.sw[v * nS] = 1;
              rY = S[0].rootY;
              tY = S[0].tipY;
            }
            L.su[v] = clamp((y - rY) / Math.max(1, tY - rY), 0, 1);
          }
        }
        const image = new ImageData(new Uint8ClampedArray(Lr.img.data), Lr.img.width, Lr.img.height);
        L.thumb = makeThumb(image);
        this.renderer.upload(L, { positions: L.cur, uvs: uv, indices: idx, image });
      }
    } catch (err) {
      prepared.forEach((L) => this.renderer.dispose(L));
      throw err;
    }

    this.clearLayers();
    this.layers = prepared;
    this.currentRig = rig;
    this.width = rig.canvas.w;
    this.height = rig.canvas.h;
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    this.baseAnchors = JSON.parse(JSON.stringify(rig.anchors));
    this.anchorOffsets = {};
    this.applyAnchors();
    this.bounce = { x: 0, v: 0, dy: 0 };
    this.lastFrame = null;
    this.blinkT = -1;
    this.blinkVariant = 1;
    this.irisBounceT = -1;
    this.hasEyeClose2 = this.layers.some((L) => L.bn === "eye_close2");
    this.maskFailed = false;
    this.simTime = 0;
    this.nextBlink = 1800;
    this.dirty = true;
  }

  private buildBangWeights(L: any): void {
    if (L.bn !== "front hair" || !L.su || !this.A) {
      L.bw = null;
      return;
    }
    const fw = this.A.face.x1 - this.A.face.x0;
    const fcx = this.A.face.cx;
    const f = 36;
    const b1 = fcx - fw * 0.22;
    const b2 = fcx + fw * 0.22;
    const nv = L.base.length / 2;
    L.bw = new Float32Array(nv * 3);
    for (let v = 0; v < nv; v++) {
      const x = L.base[v * 2];
      const s1 = smooth((x - b1) / f + 0.5);
      const s2 = smooth((x - b2) / f + 0.5);
      L.bw[v * 3] = 1 - s1;
      L.bw[v * 3 + 1] = s1 * (1 - s2);
      L.bw[v * 3 + 2] = s2;
    }
  }

  public applyAnchors(): void {
    if (!this.baseAnchors) return;
    const a = JSON.parse(JSON.stringify(this.baseAnchors));
    const o = this.anchorOffsets;
    const off = (k: string) => o[k] || {};
    a.face.cx += off("face").dx || 0;
    a.face.cy += off("face").dy || 0;
    for (const s of ["L", "R"]) {
      const e = a[`eye${s}`];
      if (!e) continue;
      e.icx += off(`eye${s}`).dx || 0;
      e.icy += off(`eye${s}`).dy || 0;
      e.closeY += off(`eye${s}Close`).dy || 0;
    }
    const m = off("mouth");
    for (const k of ["cx", "x0", "x1"]) a.mouth[k] += m.dx || 0;
    for (const k of ["cy", "y0", "y1"]) a.mouth[k] += m.dy || 0;
    a.neckPivot.cx += off("neck").dx || 0;
    a.neckPivot.cy += off("neck").dy || 0;

    this.A = a;
    this.FS = a.faceScale;
    this.NP = a.neckPivot;
    this.BP = a.bodyPivot;
    this.FC = { x: a.face.cx, y: a.face.cy };
    const ch = off("chest");
    const fh = a.face.y1 - a.face.y0;
    this.CHEST = {
      cx: this.NP.cx + (ch.dx || 0),
      cy: a.neckBottom + fh * 0.6 + (ch.dy || 0),
      rx: Math.max(1, (a.face.x1 - a.face.x0) * 0.6),
      ry: Math.max(1, fh * 0.45),
    };
    for (const L of this.layers) this.buildBangWeights(L);
    this.dirty = true;
  }

  public setAnchorOffset(key: string, offset: { dx?: number; dy?: number }): void {
    const clean = this.vendor.RigRuntime.anchors({ [key]: offset }, Math.max(this.width, this.height));
    if (clean[key]) this.anchorOffsets[key] = clean[key];
    else delete this.anchorOffsets[key];
    this.applyAnchors();
  }

  public resetAnchors(): void {
    this.anchorOffsets = {};
    this.applyAnchors();
  }

  public getAnchorHandles(): RigAnchorHandle[] {
    if (!this.A || !this.NP) return [];
    const out: RigAnchorHandle[] = [
      { key: "face", label: "얼굴 중심", x: this.A.face.cx, y: this.A.face.cy, axes: ["dx", "dy"], place: "below" },
    ];
    for (const s of ["L", "R"] as const) {
      const e = this.A[`eye${s}`];
      if (!e) continue;
      const name = s === "L" ? "왼눈" : "오른눈";
      out.push({ key: `eye${s}`, label: name, x: e.icx, y: e.icy, axes: ["dx", "dy"], place: "above" });
      out.push({
        key: `eye${s}Close`,
        label: `${name} 감김선`,
        x: s === "L" ? e.x0 - 4 : e.x1 + 4,
        y: e.closeY,
        axes: ["dy"],
        cls: "close",
        guide: [e.x0, e.x1],
        place: s === "L" ? "left" : "right",
      });
    }
    out.push({ key: "mouth", label: "입", x: this.A.mouth.cx, y: this.A.mouth.cy, axes: ["dx", "dy"] });
    out.push({ key: "neck", label: "목 회전축", x: this.NP.cx, y: this.NP.cy, axes: ["dx", "dy"] });
    if (this.layers.some((L) => L.bn === "topwear") && this.CHEST) {
      out.push({
        key: "chest",
        label: "가슴",
        x: this.CHEST.cx,
        y: this.CHEST.cy + this.params.bustY * 70 * this.FS,
        axes: ["dx", "dy"],
        cls: "chest",
      });
    }
    return out;
  }

  public getDiagnostics(): RigDiagnostics {
    const strandCount = this.layers.reduce((sum, L) => sum + (L.strands ? L.strands.length : 0), 0);
    return {
      layerCount: this.layers.length,
      strandCount,
      width: this.width,
      height: this.height,
      warnings: Array.isArray(this.currentRig?.warnings) ? [...this.currentRig.warnings] : [],
    };
  }

  public getLayers(): RigLayerInfo[] {
    return this.layers.map((L) => ({
      id: L.id,
      name: L.name,
      baseName: L.bn,
      roleLabel: ROLE_LABELS_KO[L.bn] || L.bn,
      side: L.side || null,
      group: L.group || "body",
      visible: !!L.visible,
      opacity: Number(L.opacity ?? 1),
      depth: Number(L.depth ?? 1),
      defaultDepth: Number(L.defaultDepth ?? 1),
      x: L.x,
      y: L.y,
      w: L.w,
      h: L.h,
      synthetic: !!L.synthetic,
      hasPhysics: !!(L.strands && L.strands.length),
      strandCount: L.strands ? L.strands.length : 0,
      thumb: L.thumb || "",
    }));
  }

  public updateLayer(
    id: string,
    patch: { visible?: boolean; opacity?: number; depth?: number },
  ): void {
    const L = this.layers.find((item) => item.id === id);
    if (!L) return;
    if (patch.visible !== undefined) L.visible = !!patch.visible;
    if (patch.opacity !== undefined) L.opacity = clamp(patch.opacity, 0, 1);
    if (patch.depth !== undefined) L.depth = clamp(patch.depth, 0, 2.5);
    this.dirty = true;
  }

  public moveLayer(id: string, delta: -1 | 1): void {
    const idx = this.layers.findIndex((item) => item.id === id);
    if (idx < 0) return;
    const next = idx + delta;
    if (next < 0 || next >= this.layers.length) return;
    const copy = [...this.layers];
    const [moved] = copy.splice(idx, 1);
    copy.splice(next, 0, moved);
    this.layers = copy;
    this.dirty = true;
  }

  public setParam<K extends keyof RigParams>(key: K, value: number): void {
    const [lo, hi] = RIG_PARAM_RANGES[key];
    const clamped = clamp(value, lo, hi);
    this.params[key] = clamped;
    if (this.paused && this.lastFrame) this.lastFrame[key] = clamped;
    this.activePreset = null;
    this.dirty = true;
  }

  public applyExpression(id: RigExpressionId | null): void {
    const nextValues = !id || this.activePreset === id
      ? EXPRESSION_PRESETS.neutral.values
      : EXPRESSION_PRESETS[id].values;
    this.activePreset = !id || this.activePreset === id ? null : id;
    Object.assign(this.params, nextValues);
    this.blinkT = -1;
    this.blinkVariant = 1;
    if (this.paused && this.lastFrame) {
      Object.assign(this.cur, nextValues);
      Object.assign(this.lastFrame, nextValues);
    }
    this.dirty = true;
  }

  public resetParams(): void {
    this.params = { ...DEFAULT_RIG_PARAMS };
    this.cur = { ...DEFAULT_RIG_PARAMS };
    this.activePreset = null;
    this.blinkT = -1;
    this.blinkVariant = 1;
    if (this.paused && this.lastFrame) {
      Object.assign(this.lastFrame, DEFAULT_RIG_PARAMS);
    }
    this.dirty = true;
  }

  public setAuto(key: RigAutoKey, enabled: boolean): void {
    this.auto[key] = enabled;
    if (key === "blink" && !enabled) {
      this.blinkT = -1;
      this.blinkVariant = 1;
      this.irisBounceT = -1;
    }
    this.dirty = true;
  }

  public setMouse(nx: number, ny: number, inside: boolean): void {
    this.mouse.x = clamp(nx, -1.5, 1.5);
    this.mouse.y = clamp(ny, -1.5, 1.5);
    this.mouse.in = inside;
  }

  public setMouseUv(u: number, v: number, inside: boolean): void {
    const cx = this.FC && this.width > 0 ? this.FC.x / this.width : 0.5;
    const cy = this.FC && this.height > 0 ? this.FC.y / this.height : 0.5;
    this.setMouse((u - cx) * 2, (v - cy) * 2, inside);
  }

  public snapshotSettings(): RigSavedSettings {
    return {
      params: { ...this.params },
      preset: this.activePreset,
      auto: { ...this.auto },
      background: this.background,
      anchors: JSON.parse(JSON.stringify(this.anchorOffsets)),
      layers: this.layers.map((L) => ({
        id: L.id,
        visible: !!L.visible,
        opacity: Number(L.opacity ?? 1),
        depth: Number(L.depth ?? 1),
      })),
    };
  }

  public restoreSettings(saved: Record<string, unknown> | null): void {
    if (!saved || typeof saved !== "object") return;
    const s = saved as Partial<RigSavedSettings>;
    if (s.params && typeof s.params === "object") {
      for (const key of Object.keys(DEFAULT_RIG_PARAMS) as (keyof RigParams)[]) {
        const val = (s.params as unknown as Record<string, unknown>)[key];
        if (typeof val === "number" && Number.isFinite(val)) {
          const [lo, hi] = RIG_PARAM_RANGES[key];
          this.params[key] = clamp(val, lo, hi);
        }
      }
      this.cur = { ...this.params };
    }
    if (s.preset && s.preset in EXPRESSION_PRESETS) {
      this.activePreset = s.preset;
    }
    if (s.auto && typeof s.auto === "object") {
      for (const key of ["idle", "blink", "rand", "talk", "mouse", "phys"] as RigAutoKey[]) {
        if (typeof s.auto[key] === "boolean") this.auto[key] = s.auto[key];
      }
    }
    if (s.background && ["checker", "dark", "green"].includes(s.background)) {
      this.background = s.background;
    }
    if (s.anchors && typeof s.anchors === "object") {
      this.anchorOffsets = this.vendor.RigRuntime.anchors(s.anchors, Math.max(this.width, this.height));
      this.applyAnchors();
    }
    if (Array.isArray(s.layers) && this.layers.length) {
      const byId = new Map(this.layers.map((L) => [L.id, L]));
      const recMap = new Map(s.layers.map((r) => [r.id, r]));
      const orderedIds = this.vendor.RigRuntime.mergeLayerOrder(
        this.layers.map((L) => L.id),
        s.layers.map((r) => r.id),
      );
      this.layers = orderedIds
        .map((id: string) => {
          const L = byId.get(id);
          if (!L) return null;
          const r = recMap.get(id);
          if (r) {
            L.visible = !!r.visible;
            L.opacity = clamp(Number(r.opacity ?? 1), 0, 1);
            L.depth = clamp(Number(r.depth ?? L.defaultDepth), 0, 2.5);
          }
          return L;
        })
        .filter(Boolean);
    }
    this.dirty = true;
  }

  public writeCleanPsdBlob(): Blob | null {
    if (!this.lastPsd) return null;
    const out = this.vendor.agPsd.writePsd(this.lastPsd, { generateThumbnail: false });
    return new Blob([out], { type: "application/octet-stream" });
  }

  public captureSnapshotPng(bg: "transparent" | "dark" | "green" = "transparent"): Promise<Blob> {
    return new Promise((resolve, reject) => {
      if (!this.layers.length || !this.A) {
        reject(new Error("먼저 리깅된 모델을 불러와 주세요."));
        return;
      }
      const pose = this.lastFrame || this.computeRestPose(1 / 60);
      this.renderPose(pose, bg);
      this.canvas.toBlob((blob) => {
        this.dirty = true;
        if (blob) resolve(blob);
        else reject(new Error("PNG 스냅샷을 생성하지 못했습니다."));
      }, "image/png");
    });
  }

  public async renderLoopFramesZip(options: {
    durationSec: number;
    fps: number;
    maxSize: number;
    exportBg: "transparent" | "dark" | "green";
    onProgress?: (current: number, total: number) => void;
  }): Promise<Uint8Array> {
    if (!this.layers.length || !this.A) {
      throw new Error("먼저 모델을 불러와 주세요.");
    }
    const fps = clamp(Math.round(options.fps), 10, 60);
    const durationSec = clamp(options.durationSec, 1.5, 8);
    const totalFrames = Math.max(12, Math.round(durationSec * fps));
    const dt = 1 / fps;

    // Scale output canvas if requested
    const scale = options.maxSize > 0 ? Math.min(1, options.maxSize / Math.max(this.width, this.height)) : 1;
    const outW = Math.max(64, Math.round((this.width * scale) / 2) * 2);
    const outH = Math.max(64, Math.round((this.height * scale) / 2) * 2);
    const outCanvas = document.createElement("canvas");
    outCanvas.width = outW;
    outCanvas.height = outH;
    const outCtx = outCanvas.getContext("2d");
    if (!outCtx) throw new Error("프레임 인코딩용 2D 컨텍스트를 생성하지 못했습니다.");

    const wasPaused = this.paused;
    const wasAnchorMode = this.anchorMode;
    this.paused = true;
    this.anchorMode = false;

    const files: Record<string, Uint8Array> = {};
    const omega = (2 * Math.PI) / durationSec;
    const blinkAt = durationSec * 0.42;

    try {
      // Warm up spring physics for 1 full cycle so start and end match smoothly
      const warmupSteps = Math.min(totalFrames, Math.round(fps * 1.5));
      for (let i = 0; i < warmupSteps; i++) {
        const t = (i - warmupSteps) * dt;
        this.stepPeriodicPose(t, dt, omega, -1);
      }

      for (let i = 0; i < totalFrames; i++) {
        const t = i * dt;
        const pose = this.stepPeriodicPose(t, dt, omega, this.auto.blink && !this.activePreset ? blinkAt : -1);
        this.renderPose(pose, options.exportBg);
        outCtx.clearRect(0, 0, outW, outH);
        outCtx.drawImage(this.canvas, 0, 0, outW, outH);
        const blob = await new Promise<Blob | null>((res) => outCanvas.toBlob(res, "image/png"));
        if (!blob) throw new Error("프레임 PNG 변환에 실패했습니다.");
        files[`frame_${String(i).padStart(4, "0")}.png`] = new Uint8Array(await blob.arrayBuffer());
        options.onProgress?.(i + 1, totalFrames);
        // Yield briefly every 6 frames so browser UI updates cleanly
        if (i % 6 === 5) await new Promise((r) => setTimeout(r, 0));
      }

      return zipSync(files, { level: 0 });
    } finally {
      this.paused = wasPaused;
      this.anchorMode = wasAnchorMode;
      this.dirty = true;
    }
  }

  private stepPeriodicPose(t: number, dt: number, omega: number, blinkAt: number): any {
    const e: any = { ...this.params };
    if (this.auto.idle) {
      e.angleX = clamp(e.angleX + 0.14 * Math.sin(omega * t) + 0.04 * Math.sin(2 * omega * t), -1, 1);
      e.angleY = clamp(e.angleY + 0.08 * Math.sin(omega * t + 1.4), -1, 1);
      e.angleZ = clamp(e.angleZ + 0.07 * Math.sin(omega * t + 0.5), -1, 1);
      e.body = clamp(e.body + 0.09 * Math.sin(omega * t + 2.0), -1, 1);
    }
    if (this.auto.talk && !this.activePreset) {
      const talkWave = Math.max(0, Math.sin(3 * omega * t) * Math.sin(omega * t));
      e.mouthOpen = clamp(Math.max(e.mouthOpen, talkWave * 0.72), 0, 1);
    }
    e.irisBounceX = 1;
    e.irisBounceY = 1;
    if (blinkAt >= 0) {
      const d = t - blinkAt;
      const hold = 0.12;
      if (d >= 0 && d < 0.08 + hold + 0.16) {
        let v = 1;
        if (d < 0.08) v = 1 - d / 0.08;
        else if (d < 0.08 + hold) v = 0;
        else v = (d - 0.08 - hold) / 0.16;
        e.eyeOpenL = Math.min(e.eyeOpenL, v);
        e.eyeOpenR = Math.min(e.eyeOpenR, v);
      }
    }
    e.breath = 0.5 + 0.5 * Math.sin(omega * t);
    e.breathHead = 0.5 + 0.5 * Math.sin(omega * t - 0.5);
    this.updateSprings(e, t, dt, this.auto.idle, omega);
    return e;
  }

  private fadeAlpha(L: any, e: any, alt: { L: boolean; R: boolean }): number {
    if (!L.fade) return 1;
    if (L.fade === "eyeOpen") {
      const v = L.side === "L" ? e.eyeOpenL : e.eyeOpenR;
      return smooth((v - (0.1 + e.eyeEase * 0.45)) / 0.15);
    }
    if (L.fade === "eyeClose" || L.fade === "eyeClose2") {
      const alternate = this.blinkVariant === 2 && alt[L.side as "L" | "R"];
      if ((L.fade === "eyeClose2") !== alternate) return 0;
      const v = L.side === "L" ? e.eyeOpenL : e.eyeOpenR;
      return 1 - smooth((v - (0.1 + e.eyeEase * 0.45)) / 0.15);
    }
    if (L.fade === "mouthOpen") return smooth((e.mouthOpen - (0.05 + e.mouthEase * 0.35)) / 0.12);
    if (L.fade === "mouthClose") return 1 - smooth((e.mouthOpen - (0.05 + e.mouthEase * 0.35)) / 0.12);
    return 1;
  }

  private deform(L: any, e: any): void {
    const b: Float32Array = L.base;
    const o: Float32Array = L.cur;
    const n = b.length;
    const isHead = L.group === "head";
    const az = e.angleZ * 0.07;
    const cz = Math.cos(az);
    const sz = Math.sin(az);
    const ab = e.body * 0.028;
    const cb = Math.cos(ab);
    const sb = Math.sin(ab);
    const bn = L.bn;
    const eyeSide = L.side;
    const EA = eyeSide === "L" ? this.A.eyeL : eyeSide === "R" ? this.A.eyeR : null;
    const vOpen = eyeSide === "L" ? e.eyeOpenL : e.eyeOpenR;
    const mo = e.mouthOpen;
    const mHalfW = (this.A.mouth.x1 - this.A.mouth.x0) / 2;
    const nS = L.strands ? L.strands.length : 0;
    const bcx = L.x + L.w / 2;
    const bcy = L.y + L.h / 2;
    const kind = L.phys === "sway" ? "acc" : FRONTISH[bn] ? "fh" : "bh";
    const physOn = nS && this.auto.phys && L.su;
    const ampK = kind === "acc" ? e.accAmp * 1.4 : kind === "fh" ? e.fhAmp : e.physAmp;
    const softK = kind === "acc" ? 0.8 : kind === "fh" ? e.fhSoft : e.soft;
    const powA = kind === "acc" ? 1.2 : kind === "fh" ? 1.8 : 2.1;
    const isFrontHair = bn === "front hair";
    const faceY0 = this.A.face.y0;
    const faceH = Math.max(1, this.A.face.y1 - faceY0);
    const eyeTop = this.A.eyeL && this.A.eyeR
      ? Math.min(this.A.eyeL.y0, this.A.eyeR.y0)
      : (this.A.eyeL?.y0 ?? this.A.eyeR?.y0 ?? (faceY0 + faceH * 0.52));
    const crownSpan = Math.max(1, eyeTop - faceY0);

    for (let k = 0; k < n; k += 2) {
      let x = b[k];
      let y = b[k + 1];
      const vi = k >> 1;

      if (EA && (bn === "eye_close" || bn === "eye_close2")) {
        const sE = eyeSide === "L" ? e.eyeScaleL : e.eyeScaleR;
        if (sE !== 1) {
          const cxE = (EA.x0 + EA.x1) / 2;
          const cyE = (EA.y0 + EA.y1) / 2;
          x = cxE + (x - cxE) * sE;
          y = cyE + (y - cyE) * sE;
        }
      }
      if (bn === "mouth_open" || bn === "mouth_close") {
        const sM = e.mouthScale;
        if (sM !== 1) {
          x = this.A.mouth.cx + (x - this.A.mouth.cx) * sM;
          y = this.A.mouth.cy + (y - this.A.mouth.cy) * sM;
        }
      }
      if (L.fade === "eyeOpen" && EA) {
        if (bn === "irides") {
          const isc = e.irisScale;
          const ibx = e.irisBounceX || 1;
          const iby = e.irisBounceY || 1;
          x = EA.icx + (x - EA.icx) * isc * ibx;
          y = EA.icy + (y - EA.icy) * isc * iby;
          x += e.eyeX * 11 * this.FS;
          y -= e.eyeY * 6 * this.FS;
          const tl = smooth((0.32 - vOpen) / 0.32);
          y = EA.closeY + (y - EA.closeY) * (1 - 0.8 * tl);
        } else {
          y = EA.closeY + (y - EA.closeY) * (1 - 0.85 * (1 - vOpen));
        }
      }
      if ((L.fade === "eyeClose" || L.fade === "eyeClose2") && EA) {
        y -= vOpen * 3;
        y += e.eyeCY * 14 * this.FS;
        const thE = e.eyeCAng * 0.3 * (eyeSide === "L" ? 1 : -1);
        if (thE) {
          const ct = Math.cos(thE);
          const st = Math.sin(thE);
          const rx = x - bcx;
          const ry = y - bcy;
          x = bcx + rx * ct - ry * st;
          y = bcy + rx * st + ry * ct;
        }
      }
      if (bn === "eyebrow") {
        y += (-e.brow * 9 + (1 - vOpen) * 3.5) * this.FS;
        const th = (eyeSide === "L" ? e.browAngL + e.browAngSym : e.browAngR - e.browAngSym) * 0.3;
        if (th) {
          const ct = Math.cos(th);
          const st = Math.sin(th);
          const rx = x - bcx;
          const ry = y - bcy;
          x = bcx + rx * ct - ry * st;
          y = bcy + rx * st + ry * ct;
        }
      }
      if (L.fade === "mouthOpen") {
        y = this.A.mouth.y0 + (y - this.A.mouth.y0) * (0.5 + 0.5 * mo);
        const q = Math.pow(Math.abs(x - this.A.mouth.cx) / (mHalfW + 4), 1.5);
        y -= e.mouthForm * 6 * this.FS * (q - 0.35);
      }
      if (L.fade === "mouthClose") {
        y += e.mouthCY * 14 * this.FS;
        const thM = e.mouthCAng * 0.35;
        if (thM) {
          const ct = Math.cos(thM);
          const st = Math.sin(thM);
          const rx = x - this.A.mouth.cx;
          const ry = y - this.A.mouth.cy;
          x = this.A.mouth.cx + rx * ct - ry * st;
          y = this.A.mouth.cy + rx * st + ry * ct;
        }
      }
      if (bn === "face" && y > this.A.mouth.cy) {
        y += mo * 6 * this.FS * smooth((y - this.A.mouth.cy) / Math.max(1, this.A.face.y1 - this.A.mouth.cy));
      }

      let hw = isHead ? 1 : L.group === "body" ? 0.16 : 0;
      if (bn === "neck") {
        hw = 0.55 * smooth((this.A.neckBottom - y) / Math.max(1, this.A.neckBottom - this.A.neckTop));
      }
      if (hw > 0) {
        const rx = x - this.NP.cx;
        const ry = y - this.NP.cy;
        const rx2 = rx * cz - ry * sz;
        const ry2 = rx * sz + ry * cz;
        x += (rx2 - rx) * hw;
        y += (ry2 - ry) * hw;
        let dd = L.depth;
        if (isFrontHair) {
          // Anchor the upper crown of front hair closely to the skull depth so turning left/right
          // never slides the hair cap off the bald top of See-through's face layer, while keeping
          // full parallax on the bangs and hanging side locks below the brow line.
          const bangMix = smooth((y - (faceY0 + crownSpan * 0.2)) / Math.max(1, crownSpan * 0.85));
          dd = 1.0 + (L.depth - 1.0) * (0.1 + 0.9 * bangMix);
        }
        const depthW = isHead ? hw : L.group === "body" ? 0.42 : hw;
        x += this.FS * (
          hw * (e.angleX * 14 + e.angleX * (this.NP.cy - y) * 0.028)
          + depthW * e.angleX * 40 * (dd - 1)
          + (L.group === "body" ? e.body * 24 * (dd - 0.9) : 0)
        );
        y += this.FS * (
          -hw * e.angleY * 9
          - depthW * e.angleY * (30 * (dd - 1) + (dd - 1) * (y - this.FC.y) * 0.05)
        );
      }

      y -= (L.group === "body" ? e.breath * 2.0 : e.breathHead * 1.6) * this.FS;
      if (bn === "topwear" && y < this.CHEST.cy) {
        y -= e.breath * 2.2 * this.FS * smooth((this.CHEST.cy - y) / (this.CHEST.ry * 2));
      }
      if (bn === "topwear") {
        x = this.NP.cx + (x - this.NP.cx) * (1 + e.breath * 0.003);
        const gx = (x - this.CHEST.cx) / this.CHEST.rx;
        const gy = (y - (this.CHEST.cy + e.bustY * 70 * this.FS)) / this.CHEST.ry;
        y += this.bounce.dy * e.bust * Math.exp(-gx * gx - gy * gy);
      }
      if (bn === "handwear") {
        const w = smooth(((y - L.y) / L.h) * 1.15);
        y -= e.armY * 30 * this.FS * w;
        y += e.armPos * 40 * this.FS;
        x += e.armY * 6 * this.FS * w * (x < this.NP.cx ? 1 : -1);
      }
      if (L.bw) {
        const m = Math.pow(L.su[vi], 1.4) * 22 * this.FS;
        x += (e.bangL * L.bw[vi * 3] + e.bangC * L.bw[vi * 3 + 1] + e.bangR * L.bw[vi * 3 + 2]) * m;
      }
      if (physOn) {
        const u = kind === "fh" ? Math.min(1, L.su[vi] * 1.6) : L.su[vi];
        const amp = Math.pow(u, powA) * ampK;
        const softMix = Math.min(1, Math.pow(u, 1.2) * softK);
        let dx = 0;
        for (let s = 0; s < nS; s++) {
          const w = L.sw[vi * nS + s];
          if (w < 0.001) continue;
          const sp = L.spr[s];
          dx += w * (sp.stiff.dx * (1 - softMix) + sp.soft.dx * softMix);
        }
        x += dx * amp;
        y += Math.abs(dx) * amp * 0.12;
      }
      o[k] = x;
      o[k + 1] = y;
    }

    if (Math.abs(ab) > 1e-4) {
      for (let k = 0; k < n; k += 2) {
        const rx = o[k] - this.BP.cx;
        const ry = o[k + 1] - this.BP.cy;
        o[k] = this.BP.cx + rx * cb - ry * sb;
        o[k + 1] = this.BP.cy + rx * sb + ry * cb;
      }
    }
  }

  private updateSprings(e: any, t: number, dt: number, wind: boolean, omega?: number): void {
    const RT = this.vendor.RigRuntime;
    const headDX = (e.angleX * 14 + e.angleZ * 0.07 * (this.NP.cy - this.FC.y)) * this.FS;
    const bodyDX = e.body * 0.028 * (this.BP.cy - this.NP.cy) * 0.35 + e.angleX * 14 * 0.16 * this.FS;
    for (const L of this.layers) {
      if (!L.spr) continue;
      const base = L.group === "head" ? headDX : bodyDX;
      const windScale = L.phys === "sway" && L.group !== "head" ? 2.5 : 1;
      for (const sp of L.spr) {
        let w = 0;
        if (wind) {
          w = omega
            ? (1.6 * Math.sin(omega * t + sp.phase) + 0.9 * Math.sin(2 * omega * t + sp.phase * 2.1)) * windScale
            : (1.8 * Math.sin(t * 0.8 + sp.phase) + 1.0 * Math.sin(t * 1.9 + sp.phase * 2.3)) * windScale;
        }
        const txv = base + w * this.FS;
        RT.spring(sp.stiff, txv, 70, 9, dt);
        sp.stiff.dx = -(sp.stiff.x - txv) * 2.2;
        RT.spring(sp.soft, txv, 16, 1.3, dt);
        sp.soft.dx = -(sp.soft.x - txv) * 3.0;
      }
    }
    const bustTgt = (e.breath * 3.0 - e.angleY * 6.0 + e.body * 4.0) * this.FS;
    RT.spring(this.bounce, bustTgt, 140, 4.2, dt);
    this.bounce.dy = -(this.bounce.x - bustTgt) * 3.0;
  }

  private computeRestPose(dt: number): any {
    const e: any = {
      ...this.params,
      angleX: 0,
      angleY: 0,
      angleZ: 0,
      body: 0,
      eyeX: 0,
      eyeY: 0,
      irisBounceX: 1,
      irisBounceY: 1,
      breath: 0,
      breathHead: 0,
    };
    if (this.anchorPreview === "L") e.eyeOpenL = 0;
    if (this.anchorPreview === "R") e.eyeOpenR = 0;
    this.updateSprings(e, 0, dt, false);
    return e;
  }

  private stepLivePose(nowMs: number, dt: number): any {
    if (this.anchorMode) return this.computeRestPose(dt);
    const t = nowMs / 1000;
    const tgt: RigParams = { ...this.params };

    if (this.auto.mouse && this.mouse.in) {
      tgt.angleX = clamp(this.mouse.x * 0.9, -1, 1);
      tgt.angleY = clamp(-this.mouse.y * 0.7, -1, 1);
      tgt.eyeX = clamp(this.mouse.x * 1.2, -1, 1);
      tgt.eyeY = clamp(-this.mouse.y * 0.8, -1, 1);
    }
    if (this.auto.idle) {
      tgt.angleX += 0.13 * Math.sin(t * 0.42) + 0.05 * Math.sin(t * 1.13);
      tgt.angleY += 0.08 * Math.sin(t * 0.31 + 1.7);
      tgt.angleZ += 0.07 * Math.sin(t * 0.23 + 0.5);
      tgt.body += 0.1 * Math.sin(t * 0.19 + 2.1);
    }
    if (this.auto.rand) {
      if (nowMs > this.nextRnd) {
        this.nextRnd = nowMs + 1400 + Math.random() * 2600;
        this.rnd = {
          ax: (Math.random() * 2 - 1) * 0.55,
          ay: (Math.random() * 2 - 1) * 0.4,
          az: (Math.random() * 2 - 1) * 0.35,
          bd: (Math.random() * 2 - 1) * 0.3,
          ex: (Math.random() * 2 - 1) * 0.6,
          ey: (Math.random() * 2 - 1) * 0.35,
        };
      }
      tgt.angleX = clamp(tgt.angleX + this.rnd.ax, -1, 1);
      tgt.angleY = clamp(tgt.angleY + this.rnd.ay, -1, 1);
      tgt.angleZ = clamp(tgt.angleZ + this.rnd.az, -1, 1);
      tgt.body = clamp(tgt.body + this.rnd.bd, -1, 1);
      tgt.eyeX = clamp(tgt.eyeX + this.rnd.ex, -1, 1);
      tgt.eyeY = clamp(tgt.eyeY + this.rnd.ey, -1, 1);
    }
    if (this.auto.talk && !this.activePreset) {
      if (nowMs > this.nextTalkState) {
        this.talkOn = !this.talkOn;
        this.nextTalkState = nowMs + (this.talkOn ? 1200 + Math.random() * 2200 : 600 + Math.random() * 1800);
      }
      if (this.talkOn && nowMs > this.nextSyl) {
        this.nextSyl = nowMs + 70 + Math.random() * 110;
        this.talkTgt = Math.random() < 0.25 ? 0.04 : 0.25 + Math.random() * 0.75;
      }
      if (!this.talkOn) this.talkTgt = 0;
      this.talkV += (this.talkTgt - this.talkV) * Math.min(1, dt * 22);
      tgt.mouthOpen = Math.max(tgt.mouthOpen, this.talkV);
    }
    if (this.auto.blink && !this.activePreset) {
      if (this.blinkT < 0 && nowMs > this.nextBlink) {
        this.blinkT = 0;
        this.blinkBounceStarted = false;
        this.blinkVariant = this.hasEyeClose2 && Math.random() < 0.2 ? 2 : 1;
        this.nextBlink = nowMs + 1600 + Math.random() * 3800;
        if (Math.random() < 0.18) this.nextBlink = nowMs + 280;
      }
      if (this.blinkT >= 0) {
        this.blinkT += dt;
        const d = this.blinkT;
        const hold = this.blinkVariant === 2 ? 3.4 : 0.34;
        let v: number;
        if (d < 0.08) v = 1 - d / 0.08;
        else if (d < 0.08 + hold) v = 0;
        else if (d < 0.24 + hold) {
          v = (d - 0.08 - hold) / 0.16;
          if (!this.blinkBounceStarted && v > 0.12) {
            this.blinkBounceStarted = true;
            this.irisBounceT = 0;
          }
        } else {
          v = 1;
          this.blinkT = -1;
        }
        tgt.eyeOpenL = Math.min(tgt.eyeOpenL, v);
        tgt.eyeOpenR = Math.min(tgt.eyeOpenR, v);
      }
    }
    if (this.irisBounceT >= 0) {
      this.irisBounceT += dt;
      if (this.irisBounceT > 0.52) this.irisBounceT = -1;
    }

    const kSmooth = 1 - Math.exp(-dt * 14);
    for (const key of Object.keys(this.cur) as (keyof RigParams)[]) {
      const [lo, hi] = RIG_PARAM_RANGES[key];
      const clamped = clamp(tgt[key], lo, hi);
      this.cur[key] += (clamped - this.cur[key]) * kSmooth;
    }

    const e: any = { ...this.cur, irisBounceX: 1, irisBounceY: 1 };
    if (this.irisBounceT >= 0) {
      const p = this.irisBounceT / 0.52;
      const damp = Math.exp(-2.2 * p);
      const scale = 1 + 0.18 * Math.sin(p * Math.PI * 4) * damp;
      const squash = 0.1 * Math.sin(p * Math.PI * 4 + Math.PI / 2) * damp;
      e.irisBounceX = scale * (1 + squash);
      e.irisBounceY = scale * (1 - squash);
    }
    e.breath = 0.5 + 0.5 * Math.sin((t * 2 * Math.PI) / 3.4);
    e.breathHead = 0.5 + 0.5 * Math.sin((t * 2 * Math.PI) / 3.4 - 0.6);
    this.updateSprings(e, t, dt, this.auto.idle);
    return e;
  }

  private renderPose(e: any, bgOverride?: "transparent" | "dark" | "green"): void {
    const alt = { L: false, R: false };
    for (const L of this.layers) {
      if (L.fade === "eyeClose2" && L.side && L.visible && L.opacity > 0) {
        alt[L.side as "L" | "R"] = true;
      }
    }
    const items: any[] = [];
    const masks: any[] = [];
    for (const L of this.layers) {
      const isMask = L.bn === "eyewhite" && !!L.side;
      const alpha = L.visible ? this.fadeAlpha(L, e, alt) * L.opacity : 0;
      if (alpha < 0.004 && !isMask) continue;
      this.deform(L, e);
      this.renderer.positions(L, L.cur);
      if (isMask) masks.push({ L, side: L.side });
      if (alpha >= 0.004) items.push({ L, alpha, clip: L.bn === "irides" && L.side ? L.side : null });
    }
    const bgColor =
      bgOverride === "green"
        ? [0, 177 / 255, 64 / 255, 1]
        : bgOverride === "dark"
          ? [20 / 255, 21 / 255, 28 / 255, 1]
          : [0, 0, 0, 0];
    const frame = {
      width: this.width,
      height: this.height,
      background: bgColor,
      masks: this.maskFailed ? [] : masks,
      items,
    };
    try {
      this.renderer.draw(frame);
    } catch {
      this.maskFailed = true;
      frame.masks = [];
      this.renderer.draw(frame);
    }
  }

  private startLoop(): void {
    this.lastTime = performance.now();
    const tick = (now: number) => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(tick);
      const dt = Math.max(0, Math.min(0.05, (now - this.lastTime) / 1000));
      this.lastTime = now;
      if (!this.layers.length || !this.A) return;
      if (this.anchorMode || !this.paused || !this.lastFrame) {
        this.simTime += dt * 1000;
        this.lastFrame = this.stepLivePose(this.simTime, dt);
        this.dirty = true;
      }
      if (this.dirty) {
        this.renderPose(this.lastFrame, "transparent");
        this.dirty = false;
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }
}
