import { Download } from "lucide-react";
import { useMemo, useState } from "react";

type StructuredPrompt = {
  body: Record<string, unknown>;
  full: Record<string, unknown>;
  assets?: Record<string, unknown>;
};

export function illustrationPromptDocument(value: unknown) {
  let document = value;
  if (typeof value === "string" && value.trimStart().startsWith("{")) {
    try { document = JSON.parse(value); } catch { /* Keep unstructured saved prompts readable. */ }
  }
  return document && typeof document === "object" && "schema" in document && document.schema === "soya.illustration.v2"
    ? document as { schema: string; fields: Record<string, unknown>; assets?: Record<string, unknown> } : null;
}

function structuredPromptDocument(value: unknown): StructuredPrompt | null {
  let document = value;
  if (typeof value === "string" && value.trimStart().startsWith("{")) {
    try { document = JSON.parse(value); } catch { /* Keep unstructured saved prompts readable. */ }
  }
  if (!document || typeof document !== "object" || Array.isArray(document)) return null;
  const record = document as Record<string, unknown>;
  if (record.schema === "soya.illustration.v2" && record.fields && typeof record.fields === "object") {
    return {
      body: { schema: record.schema, fields: record.fields },
      full: record,
      assets: record.assets && typeof record.assets === "object" ? record.assets as Record<string, unknown> : undefined,
    };
  }
  if (record.moss && typeof record.moss === "object" && record.workflow && typeof record.workflow === "object") {
    return {
      body: { moss: record.moss, workflow: record.workflow },
      full: record,
      assets: record.assets && typeof record.assets === "object" ? record.assets as Record<string, unknown> : undefined,
    };
  }
  return null;
}

function previewAssets(assets?: Record<string, unknown>) {
  if (!assets) return {};
  return Object.fromEntries(Object.entries(assets).map(([key, entry]) => {
    if (entry && typeof entry === "object" && "data" in entry && typeof (entry as Record<string, unknown>).data === "string") {
      const { data, ...rest } = entry as Record<string, unknown>;
      return [key, { ...rest, bytes: Math.floor((data as string).length * 3 / 4), data: `<base64 ${(data as string).length} chars>` }];
    }
    return [key, entry];
  }));
}

export function IllustrationPrompt({ value, label = "최종 JSON", title }: { value: unknown; label?: string; title?: string }) {
  const payload = useMemo(() => structuredPromptDocument(value), [value]);
  const [assetsOpen, setAssetsOpen] = useState(false);
  const text = useMemo(() => payload ? JSON.stringify(payload.body, null, 2)
    : typeof value === "string" ? value : JSON.stringify(value ?? {}, null, 2), [payload, value]);
  const assetsText = useMemo(() => assetsOpen && payload ? JSON.stringify(previewAssets(payload.assets), null, 2) : "", [assetsOpen, payload]);
  return <section className="illust-json-prompt">
    <header><h4>{title || (payload ? "최종 JSON" : label)}</h4>{payload && <button type="button" className="button" onClick={() => {
      const url = URL.createObjectURL(new Blob([JSON.stringify(payload.full, null, 2)], { type: "application/json" }));
      const link = window.document.createElement("a"); link.href = url; link.download = "illustration-prompt.json"; link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    }}><Download size={13} />JSON 다운로드</button>}</header>
    <pre className="illust-text" tabIndex={0}>{text || "비어 있습니다."}</pre>
    {payload && <details className="illust-json-assets" open={assetsOpen} onToggle={event => setAssetsOpen(event.currentTarget.open)}><summary>첨부 데이터 (assets) · {Object.keys(payload.assets || {}).length}개</summary>{assetsOpen && <pre className="illust-text" tabIndex={0}>{assetsText}</pre>}</details>}
  </section>;
}
