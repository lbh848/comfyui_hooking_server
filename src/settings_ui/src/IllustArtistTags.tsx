import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, ArrowUp, GripVertical, Plus, RefreshCw, Trash2 } from "lucide-react";
import { Badge, Empty, Modal, Toggle } from "./components";
import { TagTextarea } from "./TagTextarea";
import { presetRequest, valueText, type PresetCatalog } from "./presets";

export type CommonArtistTagEntry = {
  name?: string;
  BASE?: string;
  tags?: string;
  enabled?: boolean;
};

type ArtistPresetOption = {
  name: string;
  scope: "builtin" | "local";
  tagsText: string;
};

const MAX_NAME_LENGTH = 120;
const MAX_TAGS_LENGTH = 4000;

export function IllustArtistTags({
  profile,
  value,
  readOnly,
  context,
  onChange,
}: {
  profile: string;
  value: CommonArtistTagEntry[];
  readOnly: boolean;
  context?: "asset" | "bg_asset";
  onChange: (value: CommonArtistTagEntry[]) => void;
}) {
  const supportsMoss = profile === "moss";
  const supportsSdxl = profile === "v3" || profile === "anima_ilxl" || profile === "ilxl";
  const defaultBase = supportsMoss ? "moss" : "anima";

  const [query, setQuery] = useState("");
  const [pickerOpen, setPickerOpen] = useState(false);
  const [catalog, setCatalog] = useState<PresetCatalog | null>(null);
  const [presetsLoading, setPresetsLoading] = useState(false);
  const [presetsError, setPresetsError] = useState("");
  const [presetsRevision, setPresetsRevision] = useState(0);
  const [message, setMessage] = useState("");
  const [dragging, setDragging] = useState<{ index: number; name: string } | null>(null);
  const [dropIndex, setDropIndex] = useState<number | null>(null);

  const rowIdsRef = useRef<string[]>([]);
  while (rowIdsRef.current.length < value.length) {
    rowIdsRef.current.push(crypto.randomUUID());
  }
  if (rowIdsRef.current.length > value.length) {
    rowIdsRef.current.length = value.length;
  }

  const hasNamedEntry = value.some(item => (item.name || "").trim().length > 0);
  const shouldLoadPresets = pickerOpen || hasNamedEntry || presetsRevision > 0;

  useEffect(() => {
    if (!shouldLoadPresets) return;
    const controller = new AbortController();
    setPresetsLoading(true);
    setPresetsError("");
    void presetRequest<PresetCatalog>("", undefined, undefined, controller.signal)
      .then(data => {
        if (!controller.signal.aborted) {
          setCatalog(data);
          setPresetsError("");
        }
      })
      .catch(cause => {
        if (!controller.signal.aborted) {
          setPresetsError(cause instanceof Error ? cause.message : "아티스트 프리셋을 불러오지 못했습니다.");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setPresetsLoading(false);
        }
      });
    return () => {
      controller.abort();
    };
  }, [shouldLoadPresets, presetsRevision]);

  const presetEntries = useMemo(() => {
    if (!catalog) return [];
    const items: ArtistPresetOption[] = [];
    for (const [scope, source] of [
      ["builtin", catalog.builtin?.artist_presets],
      ["local", catalog.active?.artist_presets],
    ] as const) {
      for (const [name, raw] of Object.entries(source || {})) {
        items.push({ name, scope, tagsText: valueText(raw) });
      }
    }
    return items.sort((a, b) => a.name.localeCompare(b.name, "ko", { numeric: true }));
  }, [catalog]);

  const filteredPresets = useMemo(() => {
    const keyword = query.trim().toLocaleLowerCase("ko");
    if (!keyword) return presetEntries;
    return presetEntries.filter(
      preset =>
        preset.name.toLocaleLowerCase("ko").includes(keyword) ||
        preset.tagsText.toLocaleLowerCase("ko").includes(keyword),
    );
  }, [presetEntries, query]);

  const description =
    context === "asset"
      ? "이 그림 모델로 생성하는 모든 에셋에 적용할 공통 아티스트 태그입니다. 공통 LoRA 트리거 뒤, 그림체 프리셋 아티스트 태그 앞에 함께 적용됩니다."
      : context === "bg_asset"
        ? "이 그림 모델로 생성하는 모든 배경 에셋에 적용할 공통 아티스트 태그입니다. 공통 LoRA 트리거 뒤, 배경 그림체 프리셋 아티스트 태그 앞에 함께 적용됩니다."
        : "이 그림 모델로 생성하는 모든 장면에 적용할 공통 아티스트 태그입니다. 공통 LoRA 트리거 뒤, 봇 설정의 아티스트 태그 앞에 함께 적용됩니다.";

  function findMatchedPreset(name: string): ArtistPresetOption | undefined {
    const trimmed = name.trim();
    if (!trimmed) return undefined;
    return (
      presetEntries.find(preset => preset.scope === "local" && preset.name === trimmed) ||
      presetEntries.find(preset => preset.scope === "builtin" && preset.name === trimmed)
    );
  }

  function isPresetAdded(preset: ArtistPresetOption) {
    return value.some(
      item => (item.name || "").trim() === preset.name && (item.BASE || defaultBase) === defaultBase,
    );
  }

  function addEntry(entry: CommonArtistTagEntry, notice: string) {
    if (readOnly) return;
    rowIdsRef.current = [...rowIdsRef.current, crypto.randomUUID()];
    onChange([...value, entry]);
    setMessage(notice);
  }

  function addPreset(preset: ArtistPresetOption) {
    if (readOnly || isPresetAdded(preset)) return;
    addEntry(
      {
        name: preset.name.slice(0, MAX_NAME_LENGTH),
        BASE: defaultBase,
        tags: preset.tagsText.slice(0, MAX_TAGS_LENGTH),
        enabled: true,
      },
      `${preset.name}을 추가했습니다.`,
    );
    setPickerOpen(false);
  }

  function addDirect() {
    addEntry(
      {
        name: "",
        BASE: defaultBase,
        tags: "",
        enabled: true,
      },
      "직접 입력 항목을 추가했습니다.",
    );
  }

  function change(index: number, patch: Partial<CommonArtistTagEntry>) {
    if (readOnly) return;
    onChange(value.map((item, i) => (i === index ? { ...item, ...patch } : item)));
  }

  function move(index: number, offset: number, displayName: string) {
    if (readOnly) return;
    const target = index + offset;
    if (target < 0 || target >= value.length || target === index) return;
    const next = [...value];
    const [item] = next.splice(index, 1);
    next.splice(target, 0, item);
    const nextIds = [...rowIdsRef.current];
    const [id] = nextIds.splice(index, 1);
    nextIds.splice(target, 0, id);
    rowIdsRef.current = nextIds;
    onChange(next);
    setMessage(`${displayName}을 ${target + 1}번째로 이동했습니다.`);
  }

  function remove(index: number, displayName: string) {
    if (readOnly) return;
    rowIdsRef.current = rowIdsRef.current.filter((_, i) => i !== index);
    onChange(value.filter((_, i) => i !== index));
    setMessage(`${displayName}을 제거했습니다.`);
  }

  function refreshPresets() {
    setPresetsRevision(current => current + 1);
  }

  return (
    <div className="illust-form">
      <p className="field-help">{description}</p>
      <p className="illust-success" role="status">{message}</p>
      <div className="illust-lora-entry-heading">
        <h3 className="illust-lora-heading">적용할 아티스트 태그 · {value.length}개</h3>
        <div className="illust-actions">
          <button
            type="button"
            className="button"
            disabled={readOnly}
            onClick={() => {
              setQuery("");
              setPickerOpen(true);
            }}
          >
            <Plus size={14} />프리셋에서 추가
          </button>
          <button
            type="button"
            className="button"
            disabled={readOnly}
            onClick={addDirect}
          >
            <Plus size={14} />직접 추가
          </button>
        </div>
      </div>
      {!value.length && (
        <p className="field-help">프리셋에서 추가 또는 직접 추가 버튼으로 사용할 아티스트 태그를 등록하세요.</p>
      )}
      {value.length > 1 && (
        <p className="field-help">손잡이를 끌거나 위·아래 버튼으로 순서를 변경하세요.</p>
      )}
      <ol className="illust-lora-selected" aria-label="공통 아티스트 태그 적용 순서">
        {value.map((item, index) => {
          const rowId = rowIdsRef.current[index];
          const displayName = (item.name || "").trim() || "직접 입력";
          const enabled = item.enabled !== false;
          const base = item.BASE || defaultBase;
          const matchedPreset = findMatchedPreset(item.name || "");
          const dropPosition =
            dragging && dropIndex === index && dragging.index !== index
              ? dragging.index > index
                ? "drop-before"
                : "drop-after"
              : "";
          return (
            <li
              className={`illust-lora-entry ${enabled ? "" : "is-off"} ${dragging?.index === index ? "dragging" : ""} ${dropPosition}`}
              key={rowId}
              aria-label={`${displayName} 설정`}
              onDragOver={event => {
                if (dragging && !readOnly) {
                  event.preventDefault();
                  event.dataTransfer.dropEffect = "move";
                  setDropIndex(index);
                }
              }}
              onDrop={event => {
                if (!dragging || readOnly) return;
                event.preventDefault();
                move(dragging.index, index - dragging.index, dragging.name);
                setDragging(null);
                setDropIndex(null);
              }}
            >
              <div className="illust-lora-entry-heading">
                <div className="illust-lora-identity">
                  <button
                    type="button"
                    className="icon-button illust-lora-drag-handle"
                    draggable={!readOnly && value.length > 1}
                    disabled={readOnly || value.length < 2}
                    aria-label={`${displayName} 드래그하여 순서 변경`}
                    title="끌어서 순서 변경"
                    onDragStart={event => {
                      if (readOnly) return;
                      event.dataTransfer.effectAllowed = "move";
                      event.dataTransfer.setData("text/plain", displayName);
                      const row = event.currentTarget.closest<HTMLElement>(".illust-lora-entry");
                      if (row) {
                        const rect = row.getBoundingClientRect();
                        event.dataTransfer.setDragImage(row, event.clientX - rect.left, event.clientY - rect.top);
                      }
                      setDragging({ index, name: displayName });
                      setDropIndex(index);
                    }}
                    onDragEnd={() => {
                      setDragging(null);
                      setDropIndex(null);
                    }}
                  >
                    <GripVertical size={20} />
                  </button>
                  <h4>{index + 1}. {displayName}</h4>
                  <Toggle
                    label={`${displayName} 사용`}
                    checked={enabled}
                    disabled={readOnly}
                    onChange={next => {
                      change(index, { enabled: next });
                      setMessage(next ? `${displayName}을 켰습니다.` : `${displayName}을 껐습니다. 생성 시 적용하지 않습니다.`);
                    }}
                  />
                </div>
                <div className="illust-actions">
                  <button
                    type="button"
                    className="button"
                    disabled={readOnly || index === 0}
                    aria-label={`${displayName} 위로 이동`}
                    onClick={() => move(index, -1, displayName)}
                  >
                    <ArrowUp size={14} />위
                  </button>
                  <button
                    type="button"
                    className="button"
                    disabled={readOnly || index === value.length - 1}
                    aria-label={`${displayName} 아래로 이동`}
                    onClick={() => move(index, 1, displayName)}
                  >
                    <ArrowDown size={14} />아래
                  </button>
                  <button
                    type="button"
                    className="button danger"
                    disabled={readOnly}
                    aria-label={`${displayName} 제거`}
                    onClick={() => remove(index, displayName)}
                  >
                    <Trash2 size={14} />제거
                  </button>
                </div>
              </div>
              <div className="illust-fields">
                <label className="field">
                  이름
                  <input
                    type="text"
                    maxLength={MAX_NAME_LENGTH}
                    value={item.name || ""}
                    readOnly={readOnly}
                    placeholder="예: 메인 작가, 스케치 화풍 (선택)"
                    onChange={event => change(index, { name: event.target.value })}
                  />
                </label>
                <label className="field">
                  계열
                  <select
                    value={base}
                    disabled={readOnly}
                    onChange={event => change(index, { BASE: event.target.value })}
                  >
                    {(!supportsMoss || base === "anima") && <option value="anima">ANIMA</option>}
                    {(supportsSdxl || base === "sdxl") && <option value="sdxl">ILXL / SDXL</option>}
                    {(supportsMoss || base === "moss") && <option value="moss">MOSS</option>}
                  </select>
                </label>
              </div>
              <TagTextarea
                label="아티스트 태그"
                rows={2}
                value={item.tags || ""}
                readOnly={readOnly}
                placeholder="적용할 아티스트 태그를 입력하세요 (예: @artist_name, (@style:0.8))"
                onChange={tags => change(index, { tags: tags.slice(0, MAX_TAGS_LENGTH) })}
              />
              {matchedPreset && (
                <button
                  type="button"
                  className="button"
                  disabled={readOnly || presetsLoading}
                  onClick={() => {
                    change(index, { tags: matchedPreset.tagsText.slice(0, MAX_TAGS_LENGTH) });
                    setMessage(`${matchedPreset.name}의 프리셋 태그를 불러왔습니다.`);
                  }}
                >
                  <RefreshCw size={14} />프리셋 태그 불러오기
                </button>
              )}
            </li>
          );
        })}
      </ol>
      {pickerOpen && !readOnly && (
        <Modal
          title="아티스트 프리셋 추가"
          className="illust-lora-picker-modal"
          backgroundable={false}
          onClose={() => setPickerOpen(false)}
        >
          <div className="illust-form">
            <p className="field-help">프리셋 관리에 저장된 아티스트 프리셋을 검색합니다.</p>
            <div className="illust-lora-search">
              <label className="field">
                아티스트 프리셋 검색
                <input
                  type="search"
                  value={query}
                  placeholder="이름 또는 태그로 검색"
                  onChange={event => setQuery(event.target.value)}
                  onKeyDown={event => {
                    if (event.key === "Enter") event.preventDefault();
                  }}
                />
              </label>
              <button
                type="button"
                className="button"
                disabled={presetsLoading}
                onClick={refreshPresets}
              >
                <RefreshCw size={14} />목록 새로고침
              </button>
            </div>
            {presetsError && <p className="field-error" role="alert">{presetsError}</p>}
            {presetsLoading ? (
              <p role="status">아티스트 프리셋 목록을 불러오는 중입니다…</p>
            ) : filteredPresets.length ? (
              <>
                <div className="illust-lora-results-toolbar">
                  <p className="field-help">
                    검색 결과 {filteredPresets.length}개 · 선택하면 프리셋 태그가 채워지며 추가 후 자유롭게 수정할 수 있습니다.
                  </p>
                </div>
                <ul className="illust-lora-results" aria-label="아티스트 프리셋 검색 결과">
                  {filteredPresets.map(preset => {
                    const added = isPresetAdded(preset);
                    return (
                      <li key={`${preset.scope}:${preset.name}`}>
                        <div className="illust-lora-summary">
                          <strong>
                            {preset.name} <Badge>{preset.scope === "builtin" ? "배포" : "사용자"}</Badge>
                          </strong>
                          <span title={preset.tagsText}>{preset.tagsText || "태그 없음"}</span>
                        </div>
                        <button
                          type="button"
                          className="button"
                          disabled={added}
                          aria-label={`${preset.name} 선택`}
                          onClick={() => addPreset(preset)}
                        >
                          <Plus size={14} />{added ? "추가됨" : "선택"}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </>
            ) : (
              !presetsError && (
                <Empty title="검색된 아티스트 프리셋이 없습니다">
                  {query.trim()
                    ? "검색어를 바꿔보세요."
                    : "프리셋 관리에서 아티스트 프리셋을 추가하거나 직접 추가 버튼을 사용하세요."}
                </Empty>
              )
            )}
            <div className="modal-actions">
              <button type="button" className="button" onClick={() => setPickerOpen(false)}>취소</button>
            </div>
          </div>
        </Modal>
      )}
    </div>
  );
}
