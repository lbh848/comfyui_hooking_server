import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Check, LoaderCircle, RotateCw, Sparkles, Square } from "lucide-react";
import { Badge, Empty, Modal } from "./components";
import { assetMedia, assetRequest, type AssetRecord } from "./asset";
import { bgAssetMedia, bgAssetRequest } from "./bgAsset";
import { useUnsavedChanges } from "./unsavedChanges";
import { AutoRepresentativeModeModal, type AutoRepresentativeSelectionMode } from "./AutoRepresentativeModeModal";
import "../../frontend/static/bot_rep_batch.js";

export type AutoRepresentativeScope =
  | { workspace: "asset"; character: string; outfit: string; expression: string }
  | { workspace: "bg_asset"; theme: string; place: string; atmosphere: string };

type ScopeMode = "folder" | "place" | "entity";

type PlannedFolder = {
  key: string;
  level2: string;
  level3: string;
  image_count: number;
  current_representative: string;
  has_representative: boolean;
};

type PlanState = {
  total_folders: number;
  existing_representative_count: number;
  missing_representative_count: number;
  folders: PlannedFolder[];
  max_concurrency: number;
  llm_configured: boolean;
  decision_configured: boolean;
  decision_reason: string;
  decision_model: string;
  decision_max_concurrency: number;
};

type FolderResultState = {
  status: "queued" | "running" | "selected" | "skipped" | "failed" | "stopped";
  filename: string;
  reason: string;
  automaticSingle?: boolean;
};

function folderKey(level2: string, level3: string) {
  return JSON.stringify([level2, level3]);
}

function defaultScopeMode(scope: AutoRepresentativeScope): ScopeMode {
  if (scope.workspace === "asset") {
    return scope.outfit && scope.expression ? "folder" : "entity";
  }
  if (scope.place && scope.atmosphere) return "folder";
  if (scope.place) return "place";
  return "entity";
}

function buildScopePayload(scope: AutoRepresentativeScope, mode: ScopeMode): Record<string, string> {
  if (scope.workspace === "asset") {
    if (mode === "folder" && scope.outfit && scope.expression) {
      return { character: scope.character, outfit: scope.outfit, expression: scope.expression };
    }
    return { character: scope.character };
  }
  if (mode === "folder" && scope.place && scope.atmosphere) {
    return { theme: scope.theme, place: scope.place, atmosphere: scope.atmosphere };
  }
  if (mode === "place" && scope.place) {
    return { theme: scope.theme, place: scope.place };
  }
  return { theme: scope.theme };
}

function describeScope(scope: AutoRepresentativeScope, mode: ScopeMode): string {
  if (scope.workspace === "asset") {
    if (mode === "folder" && scope.outfit && scope.expression) {
      return `${scope.character} / ${scope.outfit} / ${scope.expression}`;
    }
    return `캐릭터 “${scope.character}” 전체`;
  }
  if (mode === "folder" && scope.place && scope.atmosphere) {
    return `${scope.theme} / ${scope.place} / ${scope.atmosphere}`;
  }
  if (mode === "place" && scope.place) {
    return `${scope.theme} / ${scope.place}`;
  }
  return `테마 “${scope.theme}” 전체`;
}

export function AssetAutoRepresentativeModal({
  scope,
  onClose,
  onUpdated,
  onNotify,
}: {
  scope: AutoRepresentativeScope;
  onClose: () => void;
  onUpdated: () => void;
  onNotify?: (message: string) => void;
}) {
  const isBg = scope.workspace === "bg_asset";
  const entityName = isBg ? scope.theme : scope.character;
  const modalTitle = `${entityName} · 자동 대표 설정`;

  const [scopeMode, setScopeMode] = useState<ScopeMode>(() => defaultScopeMode(scope));
  const [plan, setPlan] = useState<PlanState | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [skipExisting, setSkipExisting] = useState(true);

  const [running, setRunning] = useState(false);
  const [refreshingTransport, setRefreshingTransport] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [finished, setFinished] = useState(false);
  const [runTargets, setRunTargets] = useState<PlannedFolder[]>([]);
  const [results, setResults] = useState<Record<string, FolderResultState>>({});
  const [progress, setProgress] = useState({ done: 0, total: 0 });
  const [summaryMessage, setSummaryMessage] = useState("");
  const [pendingTargets, setPendingTargets] = useState<PlannedFolder[] | null>(null);
  const [activeSelectionMode, setActiveSelectionMode] = useState<AutoRepresentativeSelectionMode | null>(null);
  const stopRef = useRef(false);
  const dirtyUpdatedRef = useRef(false);

  const requestApi = useCallback(
    (endpoint: "plan" | "select" | "transport", body: Record<string, unknown>, signal?: AbortSignal) => (
      isBg
        ? bgAssetRequest(`auto-representative/${endpoint}`, body, signal)
        : assetRequest(`asset/auto-representative/${endpoint}`, body, signal)
    ),
    [isBg],
  );

  const mediaUrl = useCallback(
    (level2: string, level3: string, filename: string) => (
      isBg
        ? bgAssetMedia(scope.theme, level2, level3, filename)
        : assetMedia(scope.character, level2, level3, filename)
    ),
    [isBg, scope],
  );

  useUnsavedChanges({
    label: modalTitle,
    modalTitle,
    busy: running,
    busyLabel: "자동 대표 이미지 선정 중",
  });

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    setPlan(null);
    setFinished(false);
    setRunTargets([]);
    setResults({});
    setSummaryMessage("");
    setPendingTargets(null);
    setActiveSelectionMode(null);
    const payload = buildScopePayload(scope, scopeMode);
    void requestApi("plan", payload, controller.signal)
      .then((response: AssetRecord) => {
        if (controller.signal.aborted) return;
        const folders: PlannedFolder[] = (response.folders || []).map((item: AssetRecord) => {
          const level2 = String(isBg ? item.place : item.outfit || "");
          const level3 = String(isBg ? item.atmosphere : item.expression || "");
          return {
            key: folderKey(level2, level3),
            level2,
            level3,
            image_count: Number(item.image_count) || 0,
            current_representative: String(item.current_representative || ""),
            has_representative: !!item.has_representative,
          };
        });
        const nextPlan: PlanState = {
          total_folders: Number(response.total_folders) || folders.length,
          existing_representative_count: Number(response.existing_representative_count) || 0,
          missing_representative_count: Number(response.missing_representative_count) || 0,
          folders,
          max_concurrency: Math.max(1, Number(response.max_concurrency) || 1),
          llm_configured: response.llm_configured !== false,
          decision_configured: Boolean(response.decision_configured),
          decision_reason: String(response.decision_reason || ""),
          decision_model: String(response.decision_model || ""),
          decision_max_concurrency: Math.max(1, Number(response.decision_max_concurrency) || 1),
        };
        setPlan(nextPlan);
        // When opening on a single folder that already has a representative, default to re-selecting it.
        setSkipExisting(nextPlan.total_folders > 1 || nextPlan.missing_representative_count > 0);
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) {
          setError(cause instanceof Error ? cause.message : String(cause));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [isBg, requestApi, scope, scopeMode]);

  const existingCount = useMemo(
    () => (plan ? plan.folders.filter(folder => folder.has_representative).length : 0),
    [plan],
  );

  const targets = useMemo(() => {
    if (!plan) return [];
    return skipExisting ? plan.folders.filter(folder => !folder.has_representative) : plan.folders;
  }, [plan, skipExisting]);

  const needsLlm = useMemo(() => targets.some(folder => folder.image_count > 1), [targets]);

  const scopeOptions = useMemo(() => {
    const options: { id: ScopeMode; label: string }[] = [];
    if (scope.workspace === "asset") {
      if (scope.outfit && scope.expression) {
        options.push({ id: "folder", label: `현재 폴더 (${scope.outfit} / ${scope.expression})` });
        options.push({ id: "entity", label: `캐릭터 전체 (${scope.character})` });
      }
    } else {
      if (scope.place && scope.atmosphere) {
        options.push({ id: "folder", label: `현재 시간대 (${scope.place} / ${scope.atmosphere})` });
        options.push({ id: "place", label: `현재 장소 (${scope.place})` });
        options.push({ id: "entity", label: `테마 전체 (${scope.theme})` });
      } else if (scope.place) {
        options.push({ id: "place", label: `현재 장소 (${scope.place})` });
        options.push({ id: "entity", label: `테마 전체 (${scope.theme})` });
      }
    }
    return options;
  }, [scope]);

  const failedTargets = useMemo(
    () => runTargets.filter(folder => results[folder.key]?.status === "failed"),
    [runTargets, results],
  );

  async function refreshTransport() {
    if (!plan) {
      return { max_concurrency: 1, decision_max_concurrency: 1 };
    }
    try {
      const response = await requestApi("transport", {});
      const next = {
        max_concurrency: Math.max(1, Number(response.max_concurrency) || 1),
        decision_max_concurrency: Math.max(1, Number(response.decision_max_concurrency) || 1),
        llm_configured: response.llm_configured !== false,
        decision_configured: Boolean(response.decision_configured),
        decision_reason: String(response.decision_reason || ""),
        decision_model: String(response.decision_model || ""),
      };
      setPlan(previous => previous ? { ...previous, ...next } : previous);
      return {
        max_concurrency: next.max_concurrency,
        decision_max_concurrency: next.decision_max_concurrency,
      };
    } catch {
      return {
        max_concurrency: plan.max_concurrency,
        decision_max_concurrency: plan.decision_max_concurrency,
      };
    }
  }

  async function openModeModal(nextTargets: PlannedFolder[]) {
    if (!plan || !nextTargets.length || running || refreshingTransport) return;
    setRefreshingTransport(true);
    try {
      await refreshTransport();
      setPendingTargets(nextTargets);
    } finally {
      setRefreshingTransport(false);
    }
  }

  async function executeBatch(batchTargets: PlannedFolder[], selectionMode: AutoRepresentativeSelectionMode) {
    if (!plan || !batchTargets.length || running) return;
    setActiveSelectionMode(selectionMode);
    setRunning(true);
    setStopping(false);
    setFinished(false);
    setError("");
    setSummaryMessage("");
    stopRef.current = false;
    setRunTargets(batchTargets);
    setProgress({ done: 0, total: batchTargets.length });
    setResults(Object.fromEntries(
      batchTargets.map(folder => [folder.key, { status: "queued", filename: folder.current_representative, reason: "대기 중" }]),
    ));

    let selectedCount = 0;
    let skippedCount = 0;
    let failedCount = 0;
    let doneCount = 0;

    try {
      const transport = await refreshTransport();
      const concurrency = selectionMode === "decision"
        ? transport.decision_max_concurrency
        : transport.max_concurrency;
      await ComfyRepBatch.runLimited(
        batchTargets.map(folder => async () => {
          if (stopRef.current) return;
          setResults(current => ({
            ...current,
            [folder.key]: { status: "running", filename: folder.current_representative, reason: folder.image_count <= 1 ? "대표 이미지 설정 중…" : "후보 비교 중…" },
          }));
          try {
            const payload = isBg
              ? { theme: scope.theme, place: folder.level2, atmosphere: folder.level3, skip_existing: skipExisting, selection_mode: selectionMode }
              : { character: scope.character, outfit: folder.level2, expression: folder.level3, skip_existing: skipExisting, selection_mode: selectionMode };
            const response = await requestApi("select", payload);
            const status = response.status === "skipped" ? "skipped" : "selected";
            const filename = String(response.filename || "");
            const reason = String(response.reason || "");
            if (status === "selected") {
              selectedCount++;
              dirtyUpdatedRef.current = true;
            } else {
              skippedCount++;
            }
            setResults(current => ({
              ...current,
              [folder.key]: {
                status,
                filename,
                reason,
                automaticSingle: !!response.automatic_single,
              },
            }));
            if (status === "selected" && filename) {
              setPlan(previous => previous ? {
                ...previous,
                folders: previous.folders.map(item => item.key === folder.key
                  ? { ...item, current_representative: filename, has_representative: true }
                  : item),
              } : previous);
            }
          } catch (cause) {
            failedCount++;
            const message = cause instanceof Error ? cause.message : String(cause);
            setResults(current => ({
              ...current,
              [folder.key]: { status: "failed", filename: folder.current_representative, reason: message },
            }));
          } finally {
            doneCount++;
            setProgress({ done: doneCount, total: batchTargets.length });
          }
        }),
        concurrency,
      );

      if (stopRef.current) {
        setResults(current => {
          const next = { ...current };
          for (const folder of batchTargets) {
            if (next[folder.key]?.status === "queued") {
              next[folder.key] = { status: "stopped", filename: folder.current_representative, reason: "중단되어 건너뛰었습니다." };
            }
          }
          return next;
        });
      }

      const parts = [`${selectedCount}개 설정`];
      if (skippedCount > 0) parts.push(`${skippedCount}개 건너뜀`);
      if (failedCount > 0) parts.push(`${failedCount}개 실패`);
      if (stopRef.current) parts.push("중단됨");
      const summary = parts.join(" · ");
      setSummaryMessage(summary);
      setFinished(true);
      if (selectedCount > 0) {
        onUpdated();
      }
      onNotify?.(`${entityName} 자동 대표 설정 완료 (${summary})`);
    } finally {
      setRunning(false);
      setStopping(false);
    }
  }

  function handleStop() {
    if (!running || stopping) return;
    stopRef.current = true;
    setStopping(true);
  }

  function handleClose() {
    if (running) return;
    if (dirtyUpdatedRef.current) {
      dirtyUpdatedRef.current = false;
      onUpdated();
    }
    onClose();
  }

  const hasAnyModel = !!plan && (plan.llm_configured || plan.decision_configured);
  const canStart = !loading && !running && !refreshingTransport && !!plan && targets.length > 0 && (!needsLlm || hasAnyModel);

  return (
    <Modal
      title={modalTitle}
      className="asset-modal asset-auto-rep-modal"
      backgroundable
      working={running}
      closeDisabled={running}
      onClose={handleClose}
    >
      <div className="asset-auto-rep-body">
        <div className="asset-auto-rep-header">
          <div className="asset-auto-rep-target">
            <strong>{describeScope(scope, scopeMode)}</strong>
            {plan && (
              <div className="asset-auto-rep-badges">
                <Badge tone="rose">대상 {targets.length}개</Badge>
                {existingCount > 0 && (
                  <Badge tone="neutral">대표 있음 {existingCount}개</Badge>
                )}
              </div>
            )}
          </div>
          {scopeOptions.length > 1 && !running && !finished && (
            <div className="asset-auto-rep-scopes" role="group" aria-label="자동 대표 설정 범위">
              {scopeOptions.map(option => (
                <button
                  key={option.id}
                  type="button"
                  className="button"
                  aria-pressed={scopeMode === option.id}
                  disabled={loading}
                  onClick={() => setScopeMode(option.id)}
                >
                  {option.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {loading && <p className="field-help" role="status">대상 폴더를 확인하는 중…</p>}
        {error && <p className="settings-feedback error" role="alert">{error}</p>}

        {!loading && plan && plan.total_folders === 0 && (
          <Empty title="대표를 설정할 이미지가 없습니다">
            선택한 범위의 폴더에 생성된 이미지가 없습니다.
          </Empty>
        )}

        {!loading && plan && plan.total_folders > 0 && (
          <>
            {!running && !finished && (
              <div className="asset-auto-rep-options">
                <label className="asset-auto-rep-check">
                  <input
                    type="checkbox"
                    checked={skipExisting}
                    onChange={event => setSkipExisting(event.target.checked)}
                  />
                  <span>이미 대표 이미지가 있는 폴더는 건너뛰기</span>
                </label>
                <p className="field-help">
                  각 폴더에서 결함이 적은 가장 깔끔한 이미지를 자동으로 골라 대표 이미지로 즉시 저장합니다. 후보가 1장인 폴더는 LLM 호출 없이 바로 지정합니다.
                </p>
                <p className="field-help">
                  Decision: LLM API 관리 → LLM 설정 → 판단 모델
                </p>
                <p className="field-help">
                  Legacy: LLM API 관리 → 외부 LLM 분기 → 에셋 관리 → 에셋·배경 자동 대표 설정
                </p>
                {!hasAnyModel && needsLlm && (
                  <p className="settings-feedback error" role="alert">
                    사용할 Decision 모델과 Legacy 비전 LLM이 모두 지정되지 않았습니다. LLM API 관리 → LLM 설정 → 판단 모델 또는 외부 LLM 분기 → 에셋 관리 → 에셋·배경 자동 대표 설정에서 먼저 설정하세요.
                  </p>
                )}
                {targets.length === 0 && (
                  <p className="field-help" role="status">
                    모든 대상 폴더에 이미 대표 이미지가 있습니다. 다시 선정하려면 위 체크를 해제하세요.
                  </p>
                )}
              </div>
            )}

            {(running || finished) && (
              <section className="asset-auto-rep-progress" aria-live="polite">
                <div className="asset-auto-rep-progress-row">
                  <strong>{running ? (stopping ? "중단하는 중…" : "대표 이미지를 자동으로 설정하고 있습니다") : "자동 대표 설정 완료"} {activeSelectionMode && <Badge tone={activeSelectionMode === "decision" ? "lavender" : "neutral"}>{activeSelectionMode === "decision" ? "Decision" : "Legacy"}</Badge>}</strong>
                  <span>{progress.done} / {progress.total}개</span>
                </div>
                <progress max={Math.max(progress.total, 1)} value={progress.done} aria-label="자동 대표 설정 진행률" />
                <p className="field-help">
                  {running
                    ? "상단의 백그라운드 버튼으로 내려도 작업이 계속됩니다. 하단 작업 표시에서 다시 열 수 있습니다."
                    : summaryMessage}
                </p>
              </section>
            )}

            {runTargets.length > 0 && (
              <ul className="asset-auto-rep-results" aria-label="폴더별 자동 대표 설정 결과">
                {runTargets.map(folder => {
                  const item = results[folder.key];
                  const status = item?.status || "queued";
                  const thumbUrl = item?.filename ? mediaUrl(folder.level2, folder.level3, item.filename) : "";
                  return (
                    <li key={folder.key} className={`asset-auto-rep-item is-${status}`}>
                      <div className="asset-auto-rep-thumb">
                        {thumbUrl ? <img loading="lazy" src={thumbUrl} alt={`${folder.level2} / ${folder.level3}`} /> : <span>-</span>}
                      </div>
                      <div className="asset-auto-rep-info">
                        <div className="asset-auto-rep-item-head">
                          <strong>{folder.level2} / {folder.level3}</strong>
                          <span className="asset-auto-rep-count">{folder.image_count}장</span>
                          {status === "running" && <Badge tone="lavender"><LoaderCircle size={12} className="spin" />분석 중</Badge>}
                          {status === "selected" && <Badge tone="green"><Check size={12} />{item?.automaticSingle ? "단독 설정" : "설정 완료"}</Badge>}
                          {status === "skipped" && <Badge tone="neutral">건너뜀</Badge>}
                          {status === "failed" && <Badge tone="rose">실패</Badge>}
                          {status === "stopped" && <Badge tone="neutral">중단됨</Badge>}
                          {status === "queued" && <Badge tone="neutral">대기</Badge>}
                        </div>
                        <p className={`asset-auto-rep-reason${status === "failed" ? " is-error" : ""}`}>
                          {item?.reason || ""}
                        </p>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </>
        )}
      </div>

      <div className="modal-actions asset-auto-rep-footer">
        {running ? (
          <button type="button" className="button danger" disabled={stopping} onClick={handleStop}>
            <Square size={14} />{stopping ? "중단 중…" : "중단"}
          </button>
        ) : finished ? (
          <>
            {failedTargets.length > 0 && (
              <button type="button" className="button secondary" disabled={refreshingTransport} onClick={() => { void openModeModal(failedTargets); }}>
                <RotateCw size={14} />실패 {failedTargets.length}개 다시 시도
              </button>
            )}
            <button type="button" className="button primary" autoFocus onClick={handleClose}>
              닫기
            </button>
          </>
        ) : (
          <>
            <button type="button" className="button secondary" onClick={handleClose}>
              취소
            </button>
            <button
              type="button"
              className="button primary"
              disabled={!canStart}
              onClick={() => { void openModeModal(targets); }}
            >
              <Sparkles size={14} />자동 대표 설정 시작{targets.length > 0 ? ` (${targets.length}개)` : ""}
            </button>
          </>
        )}
      </div>
      {pendingTargets && plan && (
        <AutoRepresentativeModeModal
          title="자동 대표 설정 방식 선택"
          description={`선택한 ${pendingTargets.length}개 폴더의 대표 이미지를 어떤 모델로 선정할지 선택하세요.`}
          needsModel={pendingTargets.some(folder => folder.image_count > 1)}
          decisionConfigured={plan.decision_configured}
          decisionModel={plan.decision_model}
          decisionReason={plan.decision_reason}
          legacyConfigured={plan.llm_configured}
          legacySettingsPath="LLM API 관리 → 외부 LLM 분기 → 에셋 관리 → 에셋·배경 자동 대표 설정"
          onCancel={() => setPendingTargets(null)}
          onConfirm={mode => {
            const nextTargets = pendingTargets;
            setPendingTargets(null);
            void executeBatch(nextTargets, mode);
          }}
        />
      )}
    </Modal>
  );
}
