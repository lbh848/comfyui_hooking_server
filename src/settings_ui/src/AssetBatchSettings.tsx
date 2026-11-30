import type { ComponentProps } from "react";
import { ChevronDown, Palette, UserRound } from "lucide-react";
import { Note } from "./components";
import { AssetForm } from "./AssetForm";
import { assetBatchSlot } from "./assetBatch";
import { useIllustrationModelSelection } from "./IllustrationModelSelection";

type SequentialCharacterMode = {
  character: string;
  total: number;
  keepOutfit: boolean;
  keepExpression: boolean;
};

type Props = Pick<ComponentProps<typeof AssetForm>, "slot" | "tags" | "onChange" | "reloadTags" | "inventory" | "disabled" | "batchPatch"> & {
  sections?: readonly ("style" | "character")[];
  sequentialCharacterMode?: SequentialCharacterMode | null;
};

export function AssetBatchSettings({ sections = ["style", "character"], sequentialCharacterMode = null, ...props }: Props) {
  const selection = useIllustrationModelSelection();
  const slot = assetBatchSlot(props.slot, selection.data);
  const groups = ([
    { section: "style" as const, label: "그림체 설정", Icon: Palette },
    { section: "character" as const, label: sequentialCharacterMode ? "슬롯 표정 · 캐릭터 설정" : "캐릭터 설정", Icon: UserRound },
  ]).filter(item => sections.includes(item.section));
  const sequentialFields = sequentialCharacterMode
    ? [
      ...(sequentialCharacterMode.keepOutfit ? ["outfit"] : []),
      ...(sequentialCharacterMode.keepExpression ? ["expression"] : []),
    ]
    : undefined;
  const sharedLabels = sequentialCharacterMode
    ? [
      ...(sequentialCharacterMode.keepOutfit ? ["복장"] : []),
      ...(sequentialCharacterMode.keepExpression ? ["표정·구도"] : []),
    ]
    : [];
  const characterOwnedLabels = sequentialCharacterMode
    ? [
      "외모",
      ...(!sequentialCharacterMode.keepOutfit ? ["복장"] : []),
      ...(!sequentialCharacterMode.keepExpression ? ["표정·구도"] : []),
      "자연어",
      "LoRA",
      "참조 이미지",
    ]
    : [];
  const loraCount = (slot.lora_enabled ? (slot.lora_list || []).length : 0) + (slot.face_lora_enabled ? (slot.face_lora_list || []).length : 0);
  const refCount = slot.snapref_enabled
    ? ((slot.snapref_images || []).length + (slot.snapref_face_images || []).length + (slot.snapref_secondary_images || []).length)
    : 0;
  const hasNaturalLanguage = Boolean(
    (typeof slot.natural_language === "string" && slot.natural_language.trim())
    || (typeof slot.natural_language_preset === "string" && slot.natural_language_preset.trim()),
  );
  return <div className="asset-batch-settings" role="group" aria-label="슬롯 상세 설정">
    {groups.map(({ section, label, Icon }) => <details className="asset-batch-settings-group" key={section}>
      <summary><span><Icon size={15} aria-hidden="true" />{label}</span><ChevronDown size={15} aria-hidden="true" /></summary>
      <div className="asset-panel-body">
        {section === "character" && sequentialCharacterMode && <>
          <Note>
            {sharedLabels.length > 0
              ? `캐릭터 ${sequentialCharacterMode.total}명 순차 실행 중입니다. 아래 ${sharedLabels.join("·")} 변경은 모든 캐릭터에 공통 적용되며, ${characterOwnedLabels.join("·")}는 각 캐릭터의 저장 설정을 사용합니다.`
              : `캐릭터 ${sequentialCharacterMode.total}명 순차 실행 중입니다. ${characterOwnedLabels.join("·")} 모두 각 캐릭터의 저장 설정을 사용합니다.`}
          </Note>
          <p className="field-help asset-batch-sequential-summary">
            미리보기 ({sequentialCharacterMode.character}): 외모 {slot.appearance || "직접/없음"}
            {!sequentialCharacterMode.keepOutfit && ` · 복장 ${slot.outfit || "기본"}`}
            {!sequentialCharacterMode.keepExpression && ` · 표정 ${slot.expression || "기본"}`}
            {hasNaturalLanguage ? " · 자연어 포함" : ""}
            {` · LoRA ${loraCount}개 · 참조 ${refCount}장`}
          </p>
        </>}
        {(section !== "character" || !sequentialFields || sequentialFields.length > 0) && <AssetForm
          {...props}
          slot={slot}
          disabled={props.disabled || selection.disabled}
          section={section}
          fields={section === "character" ? sequentialFields : undefined}
          showPresetSelectors={false}
          showTagEditors={false}
        />}
      </div>
    </details>)}
  </div>;
}
