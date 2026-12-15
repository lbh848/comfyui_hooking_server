import { Download } from "lucide-react";
import { useOptionalWorkshopNavigation, useOptionalWorkshopScreen, type Workshop } from "./WorkshopNavigation";

export const workflowTabs = ["삽화", "에셋", "배경", "편집", "학습", "유틸리티", "실험적", "미분류"] as const;
export type WorkflowTab = typeof workflowTabs[number];

export function workflowTab(category: string): WorkflowTab {
  if (category === "삽화") return "삽화";
  if (["에셋", "에셋 및 수정"].includes(category)) return "에셋";
  if (["배경", "배경 에셋"].includes(category)) return "배경";
  if (["이미지 편집", "편집"].includes(category)) return "편집";
  if (["LoRA 학습", "학습"].includes(category)) return "학습";
  if (category === "실험적") return "실험적";
  if (category === "미분류") return "미분류";
  return "유틸리티";
}

export function workflowTabFromSearch(search: string): WorkflowTab | null {
  const requested = new URLSearchParams(search).get("tab");
  return requested && (workflowTabs as readonly string[]).includes(requested)
    ? (requested as WorkflowTab)
    : null;
}

export function workflowManagementSearch(tab: WorkflowTab): string {
  return `tab=${encodeURIComponent(tab)}`;
}

export function isMissingWorkflowFileError(error?: string | null): boolean {
  return Boolean(error && error.includes("워크플로우 파일을 찾을 수 없습니다"));
}

export function workflowTabForWorkshop(workshop?: Workshop | null, error?: string | null): WorkflowTab {
  if (error?.includes("학습 워크플로우 파일을 찾을 수 없습니다")) return "학습";
  if (error?.includes("삽화 워크플로우 파일을 찾을 수 없습니다")) return "삽화";
  if (workshop === "asset") return "에셋";
  if (workshop === "bg-asset") return "배경";
  if (workshop === "lora") return "학습";
  if (workshop === "lab") return "실험적";
  return "삽화";
}

export function WorkflowInstallShortcut({
  tab,
  error,
  className = "button primary",
  onNavigate,
}: {
  tab?: WorkflowTab;
  error?: string | null;
  className?: string;
  onNavigate?: () => void;
}) {
  const navigation = useOptionalWorkshopNavigation();
  const screen = useOptionalWorkshopScreen();
  if (!navigation) return null;
  const targetTab = tab ?? workflowTabForWorkshop(screen?.workshop, error);
  return (
    <button
      type="button"
      className={className}
      title={`설정 → 워크플로우 관리 → ${targetTab} 탭으로 이동`}
      onClick={() => {
        onNavigate?.();
        navigation.navigate("setting", "workflows", workflowManagementSearch(targetTab));
        window.scrollTo(0, 0);
      }}
    >
      <Download size={14} aria-hidden="true" />
      설치 바로 가기
    </button>
  );
}
