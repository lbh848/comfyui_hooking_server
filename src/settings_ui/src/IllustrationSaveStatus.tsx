import { createContext, useCallback, useContext, useEffect, useId, useRef, useState, type ReactNode } from "react";
import { AlertCircle } from "lucide-react";
import { Badge, Modal } from "./components";
import { useModalPage, useOptionalModalWorkspace } from "./ModalWorkspace";
import { useOptionalWorkshopScreen } from "./WorkshopNavigation";

export type SaveIssueKind = "save" | "load" | "invalid";

type SaveState = {
  label?: string;
  kind?: "save" | "load";
  busy?: boolean;
  dirty?: boolean;
  error?: string;
  invalid?: string;
  savedAt?: string | null;
  page?: string;
  pageTitle?: string;
  pageActive?: boolean;
  modalTitle?: string;
  hasCustomReview?: boolean;
  review?: () => void;
};

type SaveReportInput = {
  label?: string;
  kind?: "save" | "load";
  busy?: boolean;
  dirty?: boolean;
  error?: string;
  invalid?: string;
  savedAt?: string | null;
  page?: string;
  pageTitle?: string;
  modalTitle?: string;
  onReview?: () => void;
};

type SaveIssue = {
  id: string;
  kind: SaveIssueKind;
  label: string;
  pageTitle: string;
  message: string;
  canJump: boolean;
  review?: () => void;
};

const issueKindLabels: Record<SaveIssueKind, string> = {
  save: "저장 실패",
  load: "불러오기 실패",
  invalid: "입력 확인 필요",
};

function singleLine(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

function sameSaveState(left: SaveState | undefined, right: SaveState): boolean {
  return !!left
    && left.label === right.label
    && left.kind === right.kind
    && left.busy === right.busy
    && left.dirty === right.dirty
    && left.error === right.error
    && left.invalid === right.invalid
    && left.savedAt === right.savedAt
    && left.page === right.page
    && left.pageTitle === right.pageTitle
    && left.pageActive === right.pageActive
    && left.modalTitle === right.modalTitle
    && left.hasCustomReview === right.hasCustomReview
    && left.review === right.review;
}

const SaveContext = createContext<{
  entries: Record<string, SaveState>;
  report: (id: string, state: SaveState | null) => void;
}>({ entries: {}, report: () => {} });

export function IllustrationSaveProvider({ children }: { children: ReactNode }) {
  const [entries, setEntries] = useState<Record<string, SaveState>>({});
  const report = useCallback((id: string, state: SaveState | null) => {
    setEntries(current => {
      if (state) {
        if (sameSaveState(current[id], state)) return current;
        return { ...current, [id]: state };
      }
      if (!(id in current)) return current;
      const next = { ...current };
      delete next[id];
      return next;
    });
  }, []);
  return <SaveContext.Provider value={{ entries, report }}>{children}</SaveContext.Provider>;
}

export function useIllustrationSaveReport({
  label, kind, busy, dirty, error, invalid, savedAt, page, pageTitle, modalTitle, onReview,
}: SaveReportInput) {
  const id = useId();
  const { report } = useContext(SaveContext);
  const modalPage = useModalPage();
  const screen = useOptionalWorkshopScreen();
  const modalWorkspace = useOptionalModalWorkspace();
  const reviewRef = useRef({ page, modalPage, screen, modalTitle, modalWorkspace, onReview });
  reviewRef.current = { page, modalPage, screen, modalTitle, modalWorkspace, onReview };
  const review = useCallback(() => {
    const current = reviewRef.current;
    if (current.page !== undefined) {
      current.screen?.navigate(current.page);
    } else {
      current.modalPage?.onRestore();
    }
    if (current.modalTitle && current.screen && current.modalWorkspace) {
      current.modalWorkspace.entries.find(
        entry => entry.workshop === current.screen?.workshop && entry.title === current.modalTitle,
      )?.restore();
    }
    current.onReview?.();
  }, []);
  const resolvedPage = page ?? modalPage?.page ?? "";
  const resolvedPageTitle = pageTitle ?? modalPage?.pageTitle ?? "";
  const pageActive = modalPage ? modalPage.active : true;
  const hasCustomReview = Boolean(onReview);
  const canReview = Boolean(onReview || modalTitle || page !== undefined || modalPage);
  useEffect(() => {
    report(id, {
      label, kind, busy, dirty, error, invalid, savedAt,
      page: resolvedPage,
      pageTitle: resolvedPageTitle,
      pageActive,
      modalTitle,
      hasCustomReview,
      review: canReview ? review : undefined,
    });
  }, [
    report, id, label, kind, busy, dirty, error, invalid, savedAt,
    resolvedPage, resolvedPageTitle, pageActive, modalTitle, hasCustomReview, canReview, review,
  ]);
  useEffect(() => () => report(id, null), [report, id]);
}

function collectSaveIssues(
  entries: Record<string, SaveState>,
  workshop: string | undefined,
  modals: { workshop: string; title: string; backgrounded: boolean }[],
): SaveIssue[] {
  const errors: SaveIssue[] = [];
  const invalids: SaveIssue[] = [];
  for (const [id, state] of Object.entries(entries)) {
    const hasBackgroundModal = Boolean(
      state.modalTitle && workshop && modals.some(
        entry => entry.workshop === workshop && entry.title === state.modalTitle && entry.backgrounded,
      ),
    );
    const canJump = Boolean(state.review && (state.hasCustomReview || state.pageActive === false || hasBackgroundModal));
    const errorMessage = state.error?.trim();
    if (errorMessage) {
      errors.push({
        id,
        kind: state.kind === "load" ? "load" : "save",
        label: state.label?.trim() || "",
        pageTitle: state.pageTitle?.trim() || "",
        message: errorMessage,
        canJump,
        review: state.review,
      });
      continue;
    }
    const invalidMessage = state.dirty ? state.invalid?.trim() : "";
    if (invalidMessage) {
      invalids.push({
        id,
        kind: "invalid",
        label: state.label?.trim() || "",
        pageTitle: state.pageTitle?.trim() || "",
        message: invalidMessage,
        canJump,
        review: state.review,
      });
    }
  }
  return [...errors, ...invalids];
}

function formatInlineIssue(issues: SaveIssue[]): string {
  const primary = issues[0];
  const prefix = issueKindLabels[primary.kind];
  const reason = singleLine(primary.message);
  if (issues.length > 1) {
    return `${prefix} · ${reason} (외 ${issues.length - 1}건)`;
  }
  const source = primary.label && !reason.includes(primary.label) ? ` (${primary.label})` : "";
  return `${prefix} · ${reason}${source}`;
}

export function IllustrationSaveStatus({ announce = true }: { announce?: boolean }) {
  const { entries } = useContext(SaveContext);
  const screen = useOptionalWorkshopScreen();
  const modalWorkspace = useOptionalModalWorkspace();
  const [detailsOpen, setDetailsOpen] = useState(false);

  const states = Object.values(entries);
  const issues = collectSaveIssues(entries, screen?.workshop, modalWorkspace?.entries || []);
  const busy = states.some(state => state.busy);
  const dirty = states.some(state => state.dirty);
  const timestamp = Math.max(0, ...states.map(state => Date.parse(state.savedAt || "") || 0));
  const date = timestamp ? new Date(timestamp) : null;
  const time = date ? `${date.getHours().toString().padStart(2, "0")}시 ${date.getMinutes().toString().padStart(2, "0")}분에 저장됨` : "저장 시각 확인 중…";

  useEffect(() => {
    if (!issues.length) setDetailsOpen(false);
  }, [issues.length]);

  if (issues.length > 0) {
    const status = formatInlineIssue(issues);
    const detail = issues
      .map(item => `${issueKindLabels[item.kind]}${item.label ? ` (${item.label})` : ""}: ${item.message}`)
      .join("\n");
    return <>
      <span className="illust-save-status-slot" role={announce ? "status" : undefined} aria-live={announce ? "polite" : undefined}>
        <button
          type="button"
          className="illust-save-status illust-save-status-button"
          data-state="error"
          aria-haspopup="dialog"
          aria-expanded={detailsOpen}
          title={`${detail}\n클릭하여 자세히 보기`}
          onClick={() => setDetailsOpen(true)}
        >
          <AlertCircle size={12} aria-hidden="true" />
          <span className="illust-save-status-text">{status}</span>
        </button>
      </span>
      {detailsOpen && <Modal title="저장 상태 확인" backgroundable={false} onClose={() => setDetailsOpen(false)}>
        <div className="illust-save-status-modal">
          <p className="field-help">저장 또는 불러오기에 실패했거나 입력 확인이 필요한 항목입니다.</p>
          <ul className="illust-save-status-list">
            {issues.map(item => <li key={item.id}>
              <div>
                {item.pageTitle && item.pageTitle !== item.label && <small>{item.pageTitle}</small>}
                <div className="illust-save-status-item-heading">
                  <strong>{item.label || item.pageTitle || "현재 설정"}</strong>
                  <Badge tone="rose">{issueKindLabels[item.kind]}</Badge>
                </div>
                <p>{item.message}</p>
              </div>
              {item.canJump && item.review && <button type="button" className="button secondary" onClick={() => {
                setDetailsOpen(false);
                item.review?.();
              }}>확인하러 가기</button>}
            </li>)}
          </ul>
          <div className="modal-actions">
            <button type="button" className="button primary" onClick={() => setDetailsOpen(false)}>닫기</button>
          </div>
        </div>
      </Modal>}
    </>;
  }

  const status = busy ? "저장 중…" : dirty ? "저장 대기 중…" : time;
  const detail = date ? `그림 모델 프리셋 파일 · ${date.toLocaleString("ko-KR")} 저장` : "그림 모델 프리셋의 저장 시각을 확인하고 있습니다.";
  return <span className="illust-save-status" data-state={busy || dirty ? "pending" : date ? "saved" : "loading"}
    role={announce ? "status" : undefined} aria-live={announce ? "polite" : undefined} title={detail}>{status}</span>;
}
