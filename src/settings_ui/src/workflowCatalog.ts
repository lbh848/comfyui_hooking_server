import { workflowTab, type WorkflowTab } from "./WorkflowInstallShortcut";

export type WorkflowItem = {
  id: string; name: string; filename: string; bindings: string[];
  modelCount: number | null; modelBytes: number | null; e2eProfiles: string[]; e2eBlockedReason: string;
  source: "pack" | "local"; localPaths: string[]; fileBytes?: number; fileRevision?: string; integrityBlockedReason: string;
  modelsInstalled: boolean; workflowInstalled: boolean; missingModelCount: number | null; missingModelBytes: number | null; installBlockedReason: string;
  cleanupFileCount: number; cleanupBytes: number; cleanupBlockedReason: string;
  cloudInstallBlockedReason?: string;
};
export type WorkflowGroup = { id: string; category: string; name: string; itemIds: string[] };
export type WorkflowCatalog = { releaseVersion: string; items: WorkflowItem[]; defaultGroups: WorkflowGroup[]; e2eError: string; workflowFolder: string; folderError: string };
export type WorkflowGroupsResponse = { groups: WorkflowGroup[]; useDefaults: boolean };

export function usesModelGroups(tab: string) { return ["삽화", "에셋", "배경", "학습"].includes(tab); }

export function workflowGroupLabel(tab: string) { return usesModelGroups(tab) ? "모델 그룹" : "하위 그룹"; }

export function workflowGroupsInTab(groups: WorkflowGroup[], tab: string) {
  return groups.filter(group => workflowTab(group.category) === tab);
}

// The groups API reports useDefaults until the user saves a group move; null means "use the catalog defaults".
export function savedWorkflowGroups(response: WorkflowGroupsResponse): WorkflowGroup[] | null {
  return response.useDefaults ? null : response.groups;
}

export function resolveWorkflowGroups(saved: WorkflowGroup[] | null, defaults: WorkflowGroup[]): WorkflowGroup[] {
  return saved ?? defaults;
}

export function workflowGroupsForItem(item: WorkflowItem, groups: WorkflowGroup[], defaults: WorkflowGroup[]) {
  const memberships = (item.source === "pack" ? defaults : groups).filter(group => group.itemIds.includes(item.id));
  return memberships.length ? memberships : defaults.filter(group => group.itemIds.includes(item.id));
}

export function workflowTabsForItem(item: WorkflowItem, groups: WorkflowGroup[], defaults: WorkflowGroup[]): Set<WorkflowTab> {
  const tabs = workflowGroupsForItem(item, groups, defaults).map(group => workflowTab(group.category));
  return new Set<WorkflowTab>(tabs.length ? tabs : [item.source === "local" ? "미분류" : "유틸리티"]);
}

const headers = { "X-Comfy-Settings": "1", "X-Comfy-Settings-Schema": "2" };

export async function workflowRequest<T>(path = "", body?: unknown, method = "POST", revision?: string): Promise<{ value: T; revision: string }> {
  const response = await fetch(`/api/setting/workflows${path}`, {
    method: body === undefined ? "GET" : method,
    headers: { ...headers, ...(body === undefined ? {} : { "Content-Type": "application/json" }), ...(revision ? { "If-Match": revision } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store", signal: AbortSignal.timeout(120000),
  });
  const value = await response.json().catch(() => null);
  if (response.status === 404) throw new Error("실행 중인 설정 서버에 워크플로우 API가 없습니다. 설정 서버를 재시작한 뒤 화면을 새로고침하세요.");
  if (!response.ok || !value) throw new Error(value?.error || `워크플로우 요청에 올바른 응답을 받지 못했습니다. (HTTP ${response.status}) 설정 서버 로그를 확인하세요.`);
  return { value, revision: response.headers.get("ETag") || "" };
}
