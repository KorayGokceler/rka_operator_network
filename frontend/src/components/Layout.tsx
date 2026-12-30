import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { useEffect } from 'react';
import { bt, LANG_NAMES, LANGS, useLang, useT } from '../i18n';
import { BRAND, BRAND_TITLE } from '../lib/brand';
import { BrandLogo } from './Brand';
import { Menu } from './Shell';
import { useUi } from '../store/ui';
import { useHealth, useSystem } from '../api/hooks';
import { desktop } from '../lib/desktop';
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
  const setTheme = useUi((s) => s.setTheme);
  const health = useHealth();
  const system = useSystem();
  const { pathname } = useLocation();
  const solver = health.data?.solver;
  const at = (...paths: string[]) => paths.some((p) => pathname.startsWith(p));
  const server = health.isError ? i18n.header.offline : health.data ? (solver === 'mock' ? i18n.header.solverMock : solver === 'none' ? i18n.header.solverNone : i18n.header.solverReal) : '…';
  const tone = health.isError ? 'err' : health.data?.status === 'ok' && solver === 'real' ? 'ok' : 'warn';
  return (
    <header className="header">
      <NavLink to="/geometri" className="brand" aria-label={BRAND_TITLE}>
        <BrandLogo />
      </NavLink>
      <nav className="nav" aria-label={i18n.nav.aria}>
        <NavLink to="/geometri">{i18n.nav.geometry}</NavLink>
        <NavLink to="/analiz">{i18n.nav.setup}</NavLink>
        <Link to="/isler" className={at('/isler', '/sonuclar') ? 'active' : ''} aria-current={at('/isler', '/sonuclar') ? 'page' : undefined}>
          {i18n.nav.jobs}
        </Link>
        <NavLink to="/tasarim">{i18n.demo.nav}</NavLink>
        <NavLink to="/optimizasyon">{i18n.optimize.nav}</NavLink>
        <Menu label={i18n.nav.data} text={i18n.nav.data} align="right" closeOnClick className={at('/veri', '/egitim') ? 'active' : ''}>
          <NavLink className="menu-item" to="/veri">
            {i18n.nav.dataset}
          </NavLink>
          <NavLink className="menu-item" to="/egitim">
            {i18n.training.nav}
          </NavLink>
        </Menu>
      </nav>
      <div className="header-right">
        {/* the server is mentioned only when something is unusual; the menu always tells */}
        {health.data || health.isError ? (
          tone !== 'ok' && (
            <span className="pill" data-testid="health-pill">
              <span className={`dot ${tone}`} />
              {server}
            </span>
          )
        ) : null}
        <Menu label={i18n.shell.preferences} icon="more" testId="prefs">
          <div className="menu-row">
            <span>{i18n.common.language}</span>
            <LangSwitch />
          </div>
          <div className="menu-row">
            <span>{i18n.common.theme}</span>
            <div className="toggle" role="group" aria-label={i18n.common.theme}>
              {(['light', 'dark'] as const).map((t) => (
                <button key={t} type="button" className={theme === t ? 'on' : ''} aria-pressed={theme === t} onClick={() => setTheme(t)}>
                  {i18n.shell[t]}
                </button>
              ))}
            </div>
          </div>
          {desktop() && (
            <button type="button" className="menu-item" onClick={() => void desktop()?.show_connection()}>
              {i18n.shell.connection}
            </button>
          )}
          <hr />
          <div className="menu-note">
            <div data-testid="prefs-version">
              {BRAND.product}
              {health.data ? ` v${health.data.version}` : ''}
            </div>
            {tone !== 'ok' && (health.data || health.isError) && (
              <span className="pill">
                <span className={`dot ${tone}`} />
                {server}
              </span>
            )}
            {system.data && (
              <div>
                {i18n.header.cpu} {system.data.cpu_count} · {formatBytes(system.data.memory_total_bytes)} {i18n.header.memory.toLowerCase()} (
                {formatBytes(system.data.memory_available_bytes)} {i18n.header.free})
              </div>
            )}
          </div>
        </Menu>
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
