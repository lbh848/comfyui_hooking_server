// Clean bridge to MIT-licensed Anime2.5DRig core modules and ag-psd.
// Uses raw script evaluation into globalThis once so UMD/IIFE wrappers never
// conflict with Vite strict ESM bundling or pollute React state.

import agPsdRaw from "./vendor/ag-psd.min.js?raw";
import runtimeRaw from "./vendor/runtime.js?raw";
import genericPartsRaw from "./vendor/genericparts.js?raw";
import riggerRaw from "./vendor/rigger.js?raw";
import rendererRaw from "./vendor/renderer.js?raw";

export interface RigVendorBundle {
  agPsd: any;
  RigRuntime: any;
  GenericParts: any;
  Rigger: any;
  RigRenderer: any;
}

let cached: RigVendorBundle | null = null;

function execScript(code: string): void {
  const fn = new Function(code);
  fn.call(globalThis);
}

export function getRigVendor(): RigVendorBundle {
  if (cached) return cached;
  const g = globalThis as Record<string, any>;
  if (!g.agPsd) execScript(agPsdRaw);
  if (!g.RigRuntime) execScript(runtimeRaw);
  if (!g.GenericParts) execScript(genericPartsRaw);
  if (!g.Rigger) execScript(riggerRaw);
  if (!g.RigRenderer) execScript(rendererRaw);

  if (!g.agPsd || !g.RigRuntime || !g.Rigger || !g.RigRenderer) {
    throw new Error("2.5D 리깅 엔진 모듈을 초기화하지 못했습니다.");
  }
  cached = {
    agPsd: g.agPsd,
    RigRuntime: g.RigRuntime,
    GenericParts: g.GenericParts,
    Rigger: g.Rigger,
    RigRenderer: g.RigRenderer,
  };
  return cached;
}
