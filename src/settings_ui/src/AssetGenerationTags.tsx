import { useId, useState, type ComponentProps, type ReactNode } from "react";
import { LockKeyhole } from "lucide-react";
import { AssetForm } from "./AssetForm";
import { ASSET_FOLDER_NAME_HELP, ASSET_FOLDER_NAME_MAX_LENGTH, validateAssetCharacterName } from "./assetFolderName";
import { AssetBuiltinStatusBanner, suggestCopyName, type AssetScope, type AssetScopeAction } from "./AssetScopeControls";
import { assetCapabilities, assetModelPreset, assetPresetFieldLabel, assetPresetFieldVisible, assetPresetFields, type AssetSettingsSection } from "./asset";
import { useIllustrationModelSelection } from "./IllustrationModelSelection";
import { AssetGalleryKeyboardTools } from "./AssetGalleryKeyboardTools";

type Props = Pick<ComponentProps<typeof AssetForm>, "slot" | "defaults" | "tags" | "reloadTags" | "inventory" | "onChange"> & {
  disabled: boolean; styleDisabled: boolean; characterDisabled: boolean;
  styleLocked: boolean; characterLocked: boolean;
  styleName: string; styleScope?: AssetScope; styleUnlocked: boolean; styleError?: string;
  existingStyleNames: string[];
  onStyleScopeAction: (action: AssetScopeAction) => Promise<boolean>;
  onDuplicateStyle: (name: string) => Promise<boolean>;
  characterScope?: AssetScope; characterUnlocked: boolean; characterError?: string;
  onCharacterScopeAction: (action: AssetScopeAction) => Promise<boolean>;
  onDuplicateCharacter: (name: string, source: string) => Promise<boolean>;
  onNavigate: (page: "style" | "character") => void;
  keyboardEnabled: boolean; onKeyboardChange: (enabled: boolean) => void;
  extraTools?: ReactNode;
};

export function AssetGenerationTags({
  disabled, styleDisabled, characterDisabled, styleLocked, characterLocked,
  styleName, styleScope, styleUnlocked, styleError = "", existingStyleNames, onStyleScopeAction, onDuplicateStyle,
  characterScope, characterUnlocked, characterError = "", onCharacterScopeAction, onDuplicateCharacter,
  onNavigate, keyboardEnabled, onKeyboardChange, extraTools, ...formProps
}: Props) {
  const editorId = useId();
  const selection = useIllustrationModelSelection();
  const capabilities = assetCapabilities(assetModelPreset(formProps.slot, selection.data)?.config.asset_workflow_type || formProps.slot.asset_workflow_type);
  const [selected, setSelected] = useState("anima_artist_preset");
  const fields: { key: string; label: string; section: AssetSettingsSection }[] = assetPresetFields
    .filter(([, , , , model]) => assetPresetFieldVisible(model, capabilities))
    .map(([key, label, , , , section]) => ({ key, label: assetPresetFieldLabel(key, label, capabilities), section }));
  fields.push({ key: "natural_language", label: "자연어", section: "character" });
  const field = fields.find(field => field.key === selected) || fields[0];
  const isStyle = field.section === "style";
  const characterName = formProps.slot.character || "";
  const locked = isStyle ? styleLocked : characterLocked;
  const sectionDisabled = disabled || (isStyle ? styleDisabled : characterDisabled);
  const editorDisabled = sectionDisabled || locked;

  return <div className="asset-generation-tag-groups">
    <AssetGalleryKeyboardTools enabled={keyboardEnabled} onChange={onKeyboardChange} extraTools={extraTools} />
    {(["style", "character"] as const).map(section => {
      const label = section === "style" ? "그림체" : "캐릭터";
      const rowLocked = section === "style" ? styleLocked : characterLocked;
      const targetName = section === "style" ? styleName : characterName;
      return <div className="asset-generation-tag-row" role="group" aria-label={`${label} 태그`} key={section}>
        <span className="asset-generation-tag-label" title={rowLocked ? `배포 ${label}${targetName ? ` ‘${targetName}’` : ""} · 읽기 전용` : undefined}>
          {label}
          {rowLocked && <LockKeyhole size={11} className="asset-generation-row-lock" aria-hidden="true" />}
        </span>
        <div className="asset-generation-tag-buttons">{fields.filter(item => item.section === section).map(item =>
          <button type="button" className="button" key={item.key} aria-pressed={field.key === item.key} aria-controls={editorId}
            onClick={() => setSelected(item.key)}>{item.label}</button>)}
        </div>
      </div>;
    })}
    <div id={editorId} className="asset-generation-tag-editor" role="region" aria-label={`${field.label} 태그 편집`}>
      {!isStyle && !characterName && <div className="asset-builtin-banner is-empty" role="status">
        <div className="asset-builtin-banner-copy">
          <p>선택된 캐릭터가 없습니다. 아래 생성된 에셋에서 캐릭터를 선택하거나 캐릭터 설정에서 추가하세요.</p>
        </div>
        <div className="asset-builtin-banner-actions">
          <button type="button" className="button secondary small" onClick={() => onNavigate("character")}>캐릭터 설정</button>
        </div>
      </div>}
      {isStyle && !styleName && <div className="asset-builtin-banner is-empty" role="status">
        <div className="asset-builtin-banner-copy">
          <p>선택된 그림체가 없습니다. 그림체 설정에서 그림체 프리셋을 선택하거나 추가하세요.</p>
        </div>
        <div className="asset-builtin-banner-actions">
          <button type="button" className="button secondary small" onClick={() => onNavigate("style")}>그림체 설정</button>
        </div>
      </div>}
      <AssetBuiltinStatusBanner
        kindLabel={isStyle ? "그림체" : "캐릭터"}
        targetName={isStyle ? styleName : characterName}
        fieldLabel={field.label}
        scope={isStyle ? styleScope : characterScope}
        unlocked={isStyle ? styleUnlocked : characterUnlocked}
        showUnlockedNotice
        disabled={sectionDisabled}
        error={isStyle ? styleError : characterError}
        onScopeAction={isStyle ? onStyleScopeAction : onCharacterScopeAction}
        duplicate={isStyle ? {
          title: "그림체 프리셋 복제",
          fieldLabel: "새 그림체 이름",
          initialName: suggestCopyName(styleName, existingStyleNames, " 복사"),
          maxLength: 80,
          onSubmit: onDuplicateStyle,
          error: styleError,
        } : {
          title: "캐릭터 복제",
          fieldLabel: "새 캐릭터 이름",
          initialName: suggestCopyName(characterName, Object.keys(formProps.tags.characters || {}), "_copy"),
          helpText: ASSET_FOLDER_NAME_HELP,
          maxLength: ASSET_FOLDER_NAME_MAX_LENGTH,
          validate: name => validateAssetCharacterName(name, "캐릭터 이름"),
          onSubmit: name => onDuplicateCharacter(name, characterName),
        }}
        settingsAction={{
          label: isStyle ? "그림체 설정" : "캐릭터 설정",
          onClick: () => onNavigate(isStyle ? "style" : "character"),
        }}
      />
      <AssetForm {...formProps} key={field.key} section={field.section} field={field.key} mode="inline" disabled={editorDisabled} />
    </div>
  </div>;
}
