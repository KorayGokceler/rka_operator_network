import { createContext, useContext, useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { useT } from '../i18n';
import { useUi } from '../store/ui';

/**
 * The frame every page shares, so that each kind of control has one fixed place:
 *   left drawer   settings, as sections that show their value while closed (one open at a time)
 *   stage         the body or the table: nothing else is permanently visible
 *   dock          the chart, a drawer at the bottom
 *   menu          view options, one button at the top right of the stage
 */

const PATHS = {
  chevron: 'M4 6l4 4 4-4',
  close: 'M4 4l8 8M12 4l-8 8',
  drawer: 'M2.5 3h11v10h-11zM6.5 3v10',
  view: 'M2 4.5h7M13 4.5h1M2 11.5h1M7 11.5h7M11 2.7v3.6M5 9.7v3.6',
  more: 'M3.2 8h.01M8 8h.01M12.8 8h.01',
  plus: 'M8 3v10M3 8h10',
} as const;

export function Icon({ name, size = 16 }: { name: keyof typeof PATHS; size?: number }) {
  return (
    <svg className={`icon icon-${name}`} width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={name === 'more' ? 2.4 : 1.5} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d={PATHS[name]} />
    </svg>
  );
}

/** One button that opens a small panel; closes on Escape, on a click outside and (with `closeOnClick`) after a choice. */
export function Menu(props: {
  label: string;
  /** visible text of the button; without it the button is an icon and `label` its name */
  text?: ReactNode;
  icon?: keyof typeof PATHS;
  align?: 'left' | 'right';
  side?: 'down' | 'up';
  closeOnClick?: boolean;
  className?: string;
  children: ReactNode;
  testId?: string;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const btn = useRef<HTMLButtonElement>(null);
  const id = useId();
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      setOpen(false);
      btn.current?.focus();
    };
    document.addEventListener('pointerdown', away);
    document.addEventListener('keydown', esc);
    return () => {
      document.removeEventListener('pointerdown', away);
      document.removeEventListener('keydown', esc);
    };
  }, [open]);
  return (
    <div className={`menu ${props.className ?? ''}`} ref={root}>
      <button
        ref={btn}
        type="button"
        className={props.text ? 'menu-btn' : 'icon-btn'}
        aria-label={props.text ? undefined : props.label}
        title={props.text ? undefined : props.label}
        aria-expanded={open}
        aria-controls={id}
        data-testid={props.testId}
        onClick={() => setOpen((o) => !o)}
      >
        {props.text ?? <Icon name={props.icon ?? 'more'} />}
        {props.text && <Icon name="chevron" size={12} />}
      </button>
      <div
        id={id}
        className={`menu-panel ${props.align ?? 'right'} ${props.side ?? 'down'}`}
        hidden={!open}
        // not a control of its own: it only closes the panel after a button inside it was used (keyboard: Escape)
        onClick={props.closeOnClick ? () => setOpen(false) : undefined}
      >
        {props.children}
      </div>
    </div>
  );
}

const DrawerCtx = createContext<{ open: string | null; toggle: (id: string) => void }>({ open: null, toggle: () => {} });

/** A section of the left drawer: title and current value on one line, the controls behind it. */
export function Section(props: { id: string; title: ReactNode; value?: ReactNode; warn?: boolean; children: ReactNode; testId?: string }) {
  const { open, toggle } = useContext(DrawerCtx);
  const on = open === props.id;
  const uid = useId();
  return (
    <section className={`sec ${on ? 'on' : ''}`} data-testid={props.testId}>
      <button type="button" className="sec-head" aria-expanded={on} aria-controls={uid} onClick={() => toggle(props.id)}>
        <span className="sec-title">{props.title}</span>
        <span className={`sec-value ${props.warn ? 'warn' : ''}`}>{props.value}</span>
        <Icon name="chevron" size={14} />
      </button>
      <div id={uid} className="sec-body" hidden={!on}>
        {props.children}
      </div>
    </section>
  );
}

export function Workspace(props: {
  title: ReactNode;
  /** <Section>s of the left drawer */
  drawer?: ReactNode;
  /** always visible at the foot of the drawer: the one main action of the page */
  footer?: ReactNode;
  /** section that is open at first; controlled when `onSection` is given */
  section?: string | null;
  onSection?: (id: string | null) => void;
  dock?: ReactNode;
  /** bar above the stage (tabs) */
  top?: ReactNode;
  /** lines between the bar and the stage that must be seen */
  notice?: ReactNode;
  /** the stage scrolls (tables, forms) instead of being filled by a scene */
  scroll?: boolean;
  children: ReactNode;
}) {
  const T = useT().shell;
  const shown = useUi((s) => s.drawer);
  const setShown = useUi((s) => s.setDrawer);
  const [own, setOwn] = useState<string | null>(props.section ?? null);
  const open = props.onSection ? (props.section ?? null) : own;
  const setOpen = props.onSection ?? setOwn;
  const toggle = (id: string) => setOpen(open === id ? null : id);
  const has = !!props.drawer;
  return (
    <div className={`work ${has && shown ? '' : 'no-drawer'}`}>
      {has && (
        <aside className="drawer" hidden={!shown} aria-label={T.settings}>
          <div className="drawer-head">
            <h1>{props.title}</h1>
            <button type="button" className="icon-btn" aria-label={T.closeDrawer} title={T.closeDrawer} onClick={() => setShown(false)} data-testid="drawer-close">
              <Icon name="drawer" />
            </button>
          </div>
          <div className="drawer-body">
            <DrawerCtx.Provider value={{ open, toggle }}>{props.drawer}</DrawerCtx.Provider>
          </div>
          {props.footer && <div className="drawer-foot">{props.footer}</div>}
        </aside>
      )}
      <div className="stage">
        {has && !shown && (
          <button type="button" className="drawer-open" aria-label={T.openDrawer} title={T.openDrawer} onClick={() => setShown(true)} data-testid="drawer-open">
            <Icon name="drawer" />
            <span>{props.title}</span>
          </button>
        )}
        {props.top && <div className="stage-tabs">{props.top}</div>}
        {props.notice}
        <div className={`stage-body ${props.scroll ? 'scroll' : ''}`}>{props.children}</div>
        {props.dock}
      </div>
    </div>
  );
}

/** The bottom drawer (charts). Closed, it is one line that still shows `value`. */
export function Dock(props: { title: ReactNode; value?: ReactNode; actions?: ReactNode; children: ReactNode; testId?: string }) {
  const T = useT().shell;
  const open = useUi((s) => s.dock);
  const setOpen = useUi((s) => s.setDock);
  return (
    <section className={`dock ${open ? 'on' : ''}`} data-testid={props.testId}>
      <div className="dock-head">
        <button type="button" className="dock-toggle" aria-expanded={open} title={open ? T.closeDock : T.openDock} onClick={() => setOpen(!open)}>
          <Icon name="chevron" size={14} />
          <span className="dock-title">{props.title}</span>
        </button>
        {props.value && <span className="dock-value">{props.value}</span>}
        <span className="spacer" />
        {open && props.actions}
      </div>
      {open && <div className="dock-body">{props.children}</div>}
    </section>
  );
}

/** Title block in the top left corner of a stage. */
export function StageTitle({ title, children }: { title: ReactNode; children?: ReactNode }) {
  return (
    <div className="stage-title">
      <div className="t">{title}</div>
      {children && <div className="s">{children}</div>}
    </div>
  );
}
