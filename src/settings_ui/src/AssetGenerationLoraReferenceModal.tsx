import { useId, useState } from "react";
import { UserRound } from "lucide-react";
import { Badge, Modal, SettingsTabs, Toggle } from "./components";
import { AssetForm } from "./AssetForm";
import { ASSET_FOLDER_NAME_HELP, ASSET_FOLDER_NAME_MAX_LENGTH, validateAssetCharacterName } from "./assetFolderName";
import { AssetBuiltinStatusBanner, suggestCopyName, type AssetScope, type AssetScopeAction } from "./AssetScopeControls";
import { AssetReferences } from "./AssetReferences";
import { IllustLoras } from "./IllustLoras";
import { assetCapabilities, assetModelPreset, type AssetRecord } from "./asset";
import type { IllustrationData } from "./illustration";
import { useIllustrationModelSelection } from "./IllustrationModelSelection";
import { assetMossReferenceDelivery, assetReferenceSettings } from "./referenceSettings";
import type { Resources } from "./useResources";

function normalizeCharacterLoras(list: IllustrationData[]) {
  return list.map(item => (item.source === "library" ? { ...item, source: "external" } : item));
}

export function isAssetReferenceActive(slot: AssetRecord, capabilities: ReturnType<typeof assetCapabilities>): boolean {
  if (!(capabilities.anima || capabilities.mossReference) || !slot.snapref_enabled) return false;
  const settings = assetReferenceSettings(slot);
  if (settings.snapref_strength <= 0) return false;
  const delivery = capabilities.mossReference
    ? assetMossReferenceDelivery(settings)
    : settings.snapref_secondary_reference;
  const hasRepresentative = Array.isArray(slot.snapref_images) && slot.snapref_images.length > 0;
  const hasFace = Array.isArray(slot.snapref_face_images) && slot.snapref_face_images.length > 0;
  return hasRepresentative || (delivery === "face_only" && hasFace);
}

export function AssetGenerationLoraReferenceModal({
  slot,
  tags,
  reloadTags,
  inventory,
  onChange,
  disabled,
  characterDisabled,
  characterLocked,
  characterScope,
  characterUnlocked,
  characterStatus,
  characterError,
  onCharacterScopeAction,
  onDuplicateCharacter,
  onNavigate,
  onClose,
}: {
  slot: AssetRecord;
  tags: AssetRecord;
  reloadTags: () => void;
  inventory: Resources;
  onChange: (patch: AssetRecord) => void;
  disabled: boolean;
  characterDisabled: boolean;
  characterLocked: boolean;
  characterScope?: AssetScope;
  characterUnlocked: boolean;
  characterStatus: string;
  characterError: string;
  onCharacterScopeAction: (action: AssetScopeAction) => Promise<boolean>;
  onDuplicateCharacter: (name: string, source: string) => Promise<boolean>;
  onNavigate: (page: "character") => void;
  onClose: () => void;
}) {
  const tabsId = useId();
  const [tab, setTab] = useState<"lora" | "reference">("lora");
  const modelSelection = useIllustrationModelSelection();
  const activePreset = assetModelPreset(slot, modelSelection.data);
  const capabilities = assetCapabilities(activePreset?.config.asset_workflow_type || slot.asset_workflow_type);
  const referenceSupported = capabilities.anima || capabilities.mossReference;
  const loraProfile = capabilities.type === "moss" ? "moss" : capabilities.type === "anima_only" ? "v3_anima" : capabilities.type === "ilxl" ? "ilxl" : "v3";
  const activeTab = referenceSupported ? tab : "lora";

  const characterSelected = !!slot.character?.trim();
  const characterLoraList: IllustrationData[] = Array.isArray(slot.lora_list) ? slot.lora_list : [];
  const characterLoraEnabled = !!slot.lora_enabled;
  const faceLoraList: IllustrationData[] = Array.isArray(slot.face_lora_list) ? slot.face_lora_list : [];
  const faceLoraEnabled = capabilities.faceLora && !!slot.face_lora_enabled;
  const characterLoraActiveCount = (characterLoraEnabled ? characterLoraList.length : 0)
    + (faceLoraEnabled ? faceLoraList.length : 0);
  const characterLoraSavedCount = characterLoraList.length + (capabilities.faceLora ? faceLoraList.length : 0);

  const representativeImages: AssetRecord[] = Array.isArray(slot.snapref_images) ? slot.snapref_images : [];
  const faceImages: AssetRecord[] = Array.isArray(slot.snapref_face_images) ? slot.snapref_face_images : [];
  const referenceSavedCount = representativeImages.length + faceImages.length;
  const referenceEnabled = !!slot.snapref_enabled;
  const referenceActive = isAssetReferenceActive(slot, capabilities);

  const characterEditDisabled = disabled || characterDisabled || characterLocked || !characterSelected;

  const loraBadgeText = characterLoraActiveCount > 0
    ? `LoRA ${characterLoraActiveCount}개`
    : characterLoraSavedCount > 0
      ? `LoRA 꺼짐 (${characterLoraSavedCount})`
      : "LoRA 미적용";

  const referenceBadgeText = referenceActive
    ? "레퍼런스 적용"
    : referenceEnabled
      ? "레퍼런스 켜짐"
      : referenceSavedCount > 0
        ? `레퍼런스 꺼짐 (${referenceSavedCount})`
        : "레퍼런스 미적용";

  const tabLabels: Record<string, string> = {
    lora: characterLoraActiveCount > 0
      ? `캐릭터 LoRA (${characterLoraActiveCount})`
      : characterLoraSavedCount > 0
        ? `캐릭터 LoRA (꺼짐 · ${characterLoraSavedCount})`
        : "캐릭터 LoRA",
    ...(referenceSupported ? {
      reference: referenceActive
        ? "레퍼런스 (적용)"
        : referenceEnabled
          ? "레퍼런스 (켜짐)"
          : referenceSavedCount > 0
            ? `레퍼런스 (꺼짐 · ${referenceSavedCount})`
            : "레퍼런스",
    } : {}),
  };

  const formProps = { tags, reloadTags, inventory, slot, onChange };

  return (
    <Modal
      title="LoRA · 레퍼런스"
      className="asset-modal asset-lora-ref-modal"
      backgroundable={false}
      onClose={onClose}
    >
      <div className="asset-lora-ref-modal-body">
        <div className="asset-lora-ref-header">
          <div className="asset-lora-ref-section-head">
            <div className="asset-lora-ref-section-title">
              <UserRound size={15} aria-hidden="true" />
              <div>
                <h3>캐릭터 · {characterSelected ? slot.character : "선택 필요"}</h3>
                <p className="field-help">
                  {!characterSelected
                    ? "캐릭터를 먼저 선택하면 LoRA와 레퍼런스를 설정할 수 있습니다."
                    : characterLocked
                      ? "배포 캐릭터는 읽기 전용입니다. 사용자로 복제하거나 배포 풀기 후 편집할 수 있습니다."
                      : `변경 사항은 선택한 캐릭터 설정에 자동 저장됩니다.${characterStatus ? ` · ${characterStatus}` : ""}`}
                </p>
              </div>
            </div>
            <div className="asset-lora-ref-section-meta">
              <Badge tone={characterLoraActiveCount > 0 ? "rose" : "neutral"}>{loraBadgeText}</Badge>
              {referenceSupported && (
                <Badge tone={referenceActive ? "rose" : "neutral"}>{referenceBadgeText}</Badge>
              )}
              <button
                type="button"
                className="button secondary small"
                onClick={() => onNavigate("character")}
              >
                캐릭터 설정
              </button>
            </div>
          </div>
          {characterSelected && characterScope === "builtin" && (
            <AssetBuiltinStatusBanner
              kindLabel="캐릭터"
              targetName={slot.character}
              scope={characterScope}
              unlocked={characterUnlocked}
              showUnlockedNotice
              disabled={disabled || characterDisabled}
              error={characterError}
              onScopeAction={onCharacterScopeAction}
              duplicate={{
                title: "캐릭터 복제",
                fieldLabel: "새 캐릭터 이름",
                initialName: suggestCopyName(slot.character, Object.keys(tags.characters || {}), "_copy"),
                helpText: ASSET_FOLDER_NAME_HELP,
                maxLength: ASSET_FOLDER_NAME_MAX_LENGTH,
                validate: name => validateAssetCharacterName(name, "캐릭터 이름"),
                onSubmit: name => onDuplicateCharacter(name, slot.character),
              }}
            />
          )}
          {characterError && !(characterSelected && characterScope === "builtin") && <p className="settings-feedback error" role="alert">{characterError}</p>}
        </div>

        {referenceSupported && (
          <SettingsTabs
            id={tabsId}
            label="캐릭터 LoRA · 레퍼런스 탭"
            values={tabLabels}
            value={activeTab}
            onChange={next => setTab(next === "reference" ? "reference" : "lora")}
          />
        )}

        {activeTab === "lora" && (
          <section
            id={`${tabsId}-panel-lora`}
            role={referenceSupported ? "tabpanel" : undefined}
            aria-labelledby={referenceSupported ? `${tabsId}-tab-lora` : undefined}
            aria-label={!referenceSupported ? "캐릭터 LoRA 설정" : undefined}
            className="asset-lora-ref-section"
          >
            <div className="asset-lora-ref-forms">
              <fieldset className="asset-form" disabled={characterEditDisabled}>
                <div className="asset-lora-ref-toggle-bar">
                  <div className="asset-lora-ref-toggle-label">
                    <strong>캐릭터 LoRA 사용</strong>
                    <span className="field-help">
                      {characterLoraEnabled
                        ? "생성 시 아래 캐릭터 LoRA를 적용합니다."
                        : characterLoraList.length > 0
                          ? "꺼짐 상태입니다. 아래 등록된 LoRA를 적용하려면 스위치를 켜세요."
                          : "LoRA를 추가하면 자동으로 켜집니다."}
                    </span>
                  </div>
                  <Toggle
                    label="캐릭터 LoRA 사용"
                    checked={characterLoraEnabled}
                    disabled={characterEditDisabled}
                    onChange={checked => onChange({ lora_enabled: checked })}
                  />
                </div>
                <div className={`asset-lora-ref-content-wrap${!characterLoraEnabled && characterLoraList.length > 0 ? " is-inactive" : ""}`}>
                  <IllustLoras
                    context="asset"
                    profile={loraProfile}
                    character
                    name="캐릭터"
                    inventory={inventory}
                    value={characterLoraList}
                    onChange={nextList => {
                      const normalized = normalizeCharacterLoras(nextList);
                      const patch: AssetRecord = { lora_list: normalized };
                      if (!characterLoraEnabled && normalized.length > characterLoraList.length) {
                        patch.lora_enabled = true;
                      }
                      onChange(patch);
                    }}
                  />
                </div>
              </fieldset>
              {capabilities.faceLora && (
                <AssetForm {...formProps} section="character" field="face_lora" mode="values" disabled={characterEditDisabled} />
              )}
            </div>
          </section>
        )}

        {referenceSupported && activeTab === "reference" && (
          <section
            id={`${tabsId}-panel-reference`}
            role="tabpanel"
            aria-labelledby={`${tabsId}-tab-reference`}
            className="asset-lora-ref-section"
          >
            <div className="asset-lora-ref-forms">
              <fieldset className="asset-form" disabled={characterEditDisabled}>
                <div className="asset-lora-ref-toggle-bar">
                  <div className="asset-lora-ref-toggle-label">
                    <strong>레퍼런스 사용</strong>
                    <span className="field-help">
                      {referenceEnabled
                        ? "생성 시 아래 참조 이미지와 레퍼런스 옵션을 적용합니다."
                        : referenceSavedCount > 0
                          ? "꺼짐 상태입니다. 아래 등록된 참조 이미지를 적용하려면 스위치를 켜세요."
                          : "대표 이미지를 선택하면 자동으로 켜집니다."}
                    </span>
                  </div>
                  <Toggle
                    label="레퍼런스 사용"
                    checked={referenceEnabled}
                    disabled={characterEditDisabled}
                    onChange={checked => onChange({ ...assetReferenceSettings(slot), snapref_enabled: checked })}
                  />
                </div>
                <div className={`asset-lora-ref-content-wrap${!referenceEnabled && referenceSavedCount > 0 ? " is-inactive" : ""}`}>
                  <AssetReferences
                    slot={slot}
                    moss={capabilities.mossReference}
                    showToggle={false}
                    alwaysShow
                    onChange={patch => {
                      const nextPatch: AssetRecord = { ...patch };
                      if (
                        !referenceEnabled
                        && Array.isArray(patch.snapref_images)
                        && patch.snapref_images.length > representativeImages.length
                      ) {
                        nextPatch.snapref_enabled = true;
                      }
                      onChange(nextPatch);
                    }}
                  />
                </div>
              </fieldset>
            </div>
          </section>
        )}
      </div>

      <div className="modal-actions asset-lora-ref-modal-footer">
        <button type="button" className="button primary" onClick={onClose}>
          닫기
        </button>
      </div>
    </Modal>
  );
}
