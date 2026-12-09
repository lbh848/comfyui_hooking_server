import { useCallback, useEffect, useState } from "react";
import { ChevronRight, Menu, Sparkles, X } from "lucide-react";
import { BackgroundModals, ModalPage, useModalWorkspace } from "./ModalWorkspace";
import { ProgramShutdown, WorkshopAccessPill, WorkshopSwitcher } from "./WorkshopControls";
import { useWorkshopScreen } from "./WorkshopNavigation";
import { WorkQueuePage } from "./WorkQueuePage";
import { LlmLogsPage } from "./LlmLogsPage";
import { ProgramLogsPage } from "./ProgramLogsPage";
import { MemoPage } from "./MemoPage";
import { WorkActivityCount } from "./WorkActivityCount";
import { workNavigation } from "./workNavigation";
import { pageInfo } from "./data";
import { Live2dLabPage } from "./Live2dLabPage";

const labPages = [
  {
    id: "live2d",
    label: "LiVE 2D 화",
    title: "LiVE 2D 화",
    icon: Sparkles,
    description: "단일 캐릭터 이미지를 See-through로 파츠 분해하고 2.5D 자동 리깅·애니메이션 내보내기까지 시험해 보세요.",
  },
] as const;

const workPages = workNavigation.items.map(page => ({ ...page, ...pageInfo[page.id] }));
const pages = [...labPages, ...workPages];
const navigationGroups = [
  { label: "실험실", pages: labPages },
  { label: workNavigation.group, pages: workPages },
];

export default function LabApp() {
  const { active, hash, navigate } = useWorkshopScreen();
  const info = pages.find(page => page.id === hash) || pages[0];
  const section = navigationGroups.find(group => group.pages.some(page => page.id === info.id))!.label;
  const { entries: modals } = useModalWorkspace();
  const [visited, setVisited] = useState<string[]>([info.id]);
  const [mobile, setMobile] = useState(() => matchMedia("(max-width: 760px)").matches);
  const [menu, setMenu] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [toast, setToast] = useState("");
  const visible = mobile ? menu : !collapsed;
  const changePage = useCallback((page: string) => { navigate(page); setMenu(false); }, [navigate]);

  useEffect(() => {
    setVisited(previous => previous.includes(info.id) ? previous : [...previous, info.id]);
  }, [info.id]);
  useEffect(() => {
    const media = matchMedia("(max-width: 760px)");
    const sync = () => { setMobile(media.matches); setMenu(false); };
    media.addEventListener("change", sync);
    return () => media.removeEventListener("change", sync);
  }, []);
  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(""), 6000);
    return () => clearTimeout(timer);
  }, [toast]);
  useEffect(() => {
    if (!active || !mobile || !menu) return;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    document.querySelector<HTMLElement>('#lab-sidebar a[aria-current="page"]')?.focus();
    return () => { document.body.style.overflow = overflow; };
  }, [active, mobile, menu]);
  useEffect(() => {
    if (!active) return;
    const escape = (event: KeyboardEvent) => { if (event.key === "Escape") setMenu(false); };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [active]);

  return <div className={`app-shell lab-shell ${visible ? "sidebar-expanded" : "sidebar-collapsed"}${modals.some(item => item.backgrounded) ? " has-background-modals" : ""}`}>
    <a className="skip-link" href="#lab-main" onClick={event => { event.preventDefault(); document.getElementById("lab-main")?.focus(); }}>본문으로 이동</a>
    <header className="topbar">
      <div className="app-heading">
        <button className="icon-button sidebar-toggle" aria-label={visible ? "사이드바 접기" : "사이드바 펼치기"} aria-controls="lab-sidebar" aria-expanded={visible}
          onClick={() => mobile ? setMenu(value => !value) : setCollapsed(value => !value)}><Menu size={20} /></button>
        <WorkshopSwitcher current="lab" onOpen={() => setMenu(false)} />
        <div className="breadcrumb"><span>실험실</span><ChevronRight size={13} /><strong>{info.title}</strong></div>
      </div>
      <div className="topbar-actions"><WorkshopAccessPill /><ProgramShutdown onOpen={() => setMenu(false)} /></div>
    </header>
    {mobile && menu && <div className="sidebar-backdrop" aria-hidden="true" />}
    <aside id="lab-sidebar" className="sidebar" inert={!visible}>
      <nav aria-label="실험실 메뉴">
        {navigationGroups.map(group => <details key={group.label} className="nav-group" open>
          <summary>{group.label}<ChevronRight size={13} /></summary>
          <div className="nav-group-items">{group.pages.map(({ id, label, icon: Icon }) => <a key={id} href={`#${id}`} className={`nav-item ${info.id === id ? "active" : ""}`}
            aria-current={info.id === id ? "page" : undefined} onClick={event => {
              if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
              event.preventDefault(); changePage(id);
            }}><Icon size={18} /><span>{label}</span>{(id === "work-queue" || id === "llm-logs") && <WorkActivityCount page={id} />}</a>)}</div>
        </details>)}
      </nav>
      <div className="sidebar-bottom"><div className="sidebar-version">Comfy공방 V6</div></div>
    </aside>
    <div className="workspace" inert={mobile && menu}>
      <main id="lab-main" tabIndex={-1}>
        <div className="page-heading"><div><p className="eyebrow">{section} <span>✧</span></p><h1>{info.title}</h1><p>{info.description}</p></div></div>
        <ModalPage page="live2d" pageTitle="LiVE 2D 화" active={info.id === "live2d"} onNavigate={changePage} keepMounted={visited.includes("live2d")}>
          <Live2dLabPage active={active && info.id === "live2d"} notify={setToast} />
        </ModalPage>
        {workPages.map(({ id, title }) => <ModalPage key={id} page={id} pageTitle={title} active={info.id === id} onNavigate={changePage}>
          {id === "work-queue" ? <WorkQueuePage notify={setToast} />
            : id === "llm-logs" ? <LlmLogsPage notify={setToast} />
            : id === "program-logs" ? <ProgramLogsPage notify={setToast} />
            : <MemoPage />}
        </ModalPage>)}
        <footer className="page-footer"><span>실험적 기능 · LiVE 2D 화</span><span>Comfy공방 · 실험실</span></footer>
      </main>
      <BackgroundModals />
      <div className="statusbar"><span>Comfy공방 · 실험실</span><span>{info.title}</span></div>
    </div>
    {toast && <div className="toast" role="status"><span>{toast}</span><button className="icon-button" aria-label="알림 닫기" onClick={() => setToast("")}><X size={14} /></button></div>}
  </div>;
}
