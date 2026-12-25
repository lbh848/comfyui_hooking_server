import { useId, useState } from "react";
import { Badge, Modal } from "./components";
import "./auto-representative-mode-modal.css";

export type AutoRepresentativeSelectionMode = "decision" | "legacy";

export function AutoRepresentativeModeModal({
  title,
  description,
  needsModel,
  decisionConfigured,
  decisionModel,
  decisionReason,
  legacyConfigured,
  legacySettingsPath,
  onCancel,
  onConfirm,
}: {
  title: string;
  description: string;
  needsModel: boolean;
  decisionConfigured: boolean;
  decisionModel?: string;
  decisionReason?: string;
  legacyConfigured: boolean;
  legacySettingsPath: string;
  onCancel: () => void;
  onConfirm: (mode: AutoRepresentativeSelectionMode) => void;
}) {
  const groupId = useId();
  const decisionDisabled = !decisionConfigured;
  const legacyDisabled = needsModel && !legacyConfigured;
  const [selectedMode, setSelectedMode] = useState<AutoRepresentativeSelectionMode>(() => (
    decisionConfigured ? "decision" : "legacy"
  ));
  const confirmDisabled = (
    (selectedMode === "decision" && decisionDisabled)
    || (selectedMode === "legacy" && legacyDisabled)
  );

  return (
    <Modal title={title} onClose={onCancel} backgroundable={false} className="auto-rep-mode-modal">
      <div className="auto-rep-mode-body">
        <p className="auto-rep-mode-description">{description}</p>
        {!needsModel && (
          <p className="field-help">후보가 2장 이상인 대상이 없어 모델 호출 없이 바로 적용됩니다.</p>
        )}

        <div className="auto-rep-mode-choices" role="radiogroup" aria-label="자동 대표 설정 방식 선택">
          <label
            className={`auto-rep-mode-card${selectedMode === "decision" ? " selected" : ""}${decisionDisabled ? " disabled" : ""}`}
          >
            <input
              type="radio"
              name={groupId}
              value="decision"
              checked={selectedMode === "decision"}
              disabled={decisionDisabled}
              onChange={() => setSelectedMode("decision")}
            />
            <span className="auto-rep-mode-card-content">
              <span className="auto-rep-mode-card-head">
                <strong>Decision 모델 (판단 모델)</strong>
                <Badge tone={decisionConfigured ? "green" : "neutral"}>
                  {decisionConfigured ? "설정됨" : "미설정"}
                </Badge>
                {decisionConfigured && decisionModel && (
                  <Badge tone="lavender">{decisionModel}</Badge>
                )}
              </span>
              <span className="auto-rep-mode-card-desc">
                비교 시트를 판단 모델(System One)로 평가해 대표 이미지를 선택합니다.
              </span>
              {!decisionConfigured && (
                <span className="auto-rep-mode-card-help">
                  {decisionReason || "판단 모델이 설정되지 않았습니다."} 설정: LLM API 관리 → LLM 설정 → 판단 모델 (API 키: 프로바이더 공통 설정)
                </span>
              )}
            </span>
          </label>

          <label
            className={`auto-rep-mode-card${selectedMode === "legacy" ? " selected" : ""}${legacyDisabled ? " disabled" : ""}`}
          >
            <input
              type="radio"
              name={groupId}
              value="legacy"
              checked={selectedMode === "legacy"}
              disabled={legacyDisabled}
              onChange={() => setSelectedMode("legacy")}
            />
            <span className="auto-rep-mode-card-content">
              <span className="auto-rep-mode-card-head">
                <strong>Legacy (기존 비전 LLM)</strong>
                <Badge tone={legacyConfigured ? "neutral" : "rose"}>
                  {legacyConfigured ? "사용 가능" : "미설정"}
                </Badge>
              </span>
              <span className="auto-rep-mode-card-desc">
                외부 LLM 분기에 지정된 기존 비전 LLM으로 대표 이미지를 선택합니다.
              </span>
              {legacyDisabled && (
                <span className="auto-rep-mode-card-help">
                  설정: {legacySettingsPath}
                </span>
              )}
            </span>
          </label>
        </div>

        {decisionDisabled && legacyDisabled && (
          <p className="settings-feedback error" role="alert">
            Decision 모델과 Legacy 비전 LLM이 모두 설정되지 않았습니다. 둘 중 하나를 먼저 설정하세요.
          </p>
        )}
      </div>

      <div className="modal-actions auto-rep-mode-actions">
        <button type="button" className="button secondary" onClick={onCancel}>
          취소
        </button>
        <button
          type="button"
          className="button primary"
          disabled={confirmDisabled}
          onClick={() => onConfirm(selectedMode)}
        >
          {selectedMode === "decision" ? "Decision 모델로 실행" : "Legacy로 실행"}
        </button>
      </div>
    </Modal>
  );
}
