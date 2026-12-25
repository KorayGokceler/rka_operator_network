import { NavLink, Outlet } from 'react-router-dom';
import { useEffect } from 'react';
import { bt, LANG_NAMES, LANGS, useLang, useT } from '../i18n';
import { BRAND_TITLE } from '../lib/brand';
import { BrandLogo } from './Brand';
import { useUi } from '../store/ui';
import { useHealth, useSystem } from '../api/hooks';
import { formatBytes } from '../lib/format';

/** TR | EN switch; the whole interface follows at once. */
export function LangSwitch() {
  const i18n = useT();
  const lang = useLang((s) => s.lang);
  const setLang = useLang((s) => s.setLang);
  return (
    <div className="toggle lang-switch" role="group" aria-label={i18n.common.language}>
      {LANGS.map((l) => (
        <button key={l} type="button" lang={l} className={l === lang ? 'on' : ''} aria-pressed={l === lang} title={LANG_NAMES[l]} onClick={() => setLang(l)}>
          {l.toUpperCase()}
        </button>
      ))}
    </div>
  );
}

function Header() {
  const i18n = useT();
  const theme = useUi((s) => s.theme);
  const toggle = useUi((s) => s.toggleTheme);
  const health = useHealth();
  const system = useSystem();
  const ok = health.data?.status === 'ok';
  const mock = health.data?.solver === 'mock';
  return (
    <header className="header">
      <NavLink to="/geometri" className="brand" aria-label={BRAND_TITLE}>
        <BrandLogo product />
      </NavLink>
      <nav className="nav" aria-label={i18n.nav.aria}>
        <NavLink to="/geometri">{i18n.nav.geometry}</NavLink>
        <NavLink to="/analiz">{i18n.nav.setup}</NavLink>
        <NavLink to="/isler">{i18n.nav.jobs}</NavLink>
        <NavLink to="/sonuclar">{i18n.nav.results}</NavLink>
        <NavLink to="/veri">{i18n.nav.dataset}</NavLink>
        <NavLink to="/egitim">{i18n.training.nav}</NavLink>
        <NavLink to="/demo">{i18n.demo.nav}</NavLink>
      </nav>
      <div className="header-right">
        {system.data && (
          <span
            className="pill system-pill"
            title={`${i18n.header.memory}: ${formatBytes(system.data.memory_available_bytes)} ${i18n.header.free}`}
          >
            <span className="mono">
              {i18n.header.cpu} {system.data.cpu_count}
            </span>
            <span className="faint">·</span>
            <span className="mono">
              {formatBytes(system.data.memory_total_bytes)} {i18n.header.memory.toLowerCase()}
            </span>
          </span>
        )}
        <span className="pill" data-testid="health-pill" title={health.data ? `v${health.data.version}` : undefined}>
          <span className={`dot ${health.isError ? 'err' : ok ? 'ok' : 'warn'}`} />
          <span className="pill-label">
            {health.isError ? i18n.header.offline : health.data ? (mock ? i18n.header.solverMock : i18n.header.solverReal) : '…'}
          </span>
        </span>
        <LangSwitch />
        <button
          className="btn sm ghost"
          onClick={toggle}
          aria-label={i18n.common.theme}
          title={theme === 'dark' ? i18n.common.light : i18n.common.dark}
        >
          {theme === 'dark' ? '☀' : '☾'}
        </button>
      </div>
    </header>
  );
}

function Toasts() {
  const i18n = useT();
  const toasts = useUi((s) => s.toasts);
  const dismiss = useUi((s) => s.dismissToast);
  return (
    <div className="toasts" role="region" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`} role={t.kind === 'error' ? 'alert' : 'status'}>
          <span>{bt(t.message)}</span>
          <button onClick={() => dismiss(t.id)} aria-label={i18n.common.close}>
            ×
          </button>
        </div>
      ))}
    </div>
  );
}

export function Layout() {
  const theme = useUi((s) => s.theme);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  return (
    <div className="app">
      <Header />
      <main className="main">
        <Outlet />
      </main>
      <Toasts />
    </div>
  );
}
