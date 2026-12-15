import { NavLink, Outlet } from 'react-router-dom';
import { useEffect } from 'react';
import { tr } from '../i18n/tr';
import { useUi } from '../store/ui';
import { useHealth, useSystem } from '../api/hooks';
import { formatBytes } from '../lib/format';

function Logo() {
  return (
    <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="16" cy="16" r="12" fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx="16" cy="16" r="6.5" fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx="16" cy="16" r="2" fill="currentColor" />
      <path d="M16 2v5M16 25v5M2 16h5M25 16h5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

function Header() {
  const theme = useUi((s) => s.theme);
  const toggle = useUi((s) => s.toggleTheme);
  const health = useHealth();
  const system = useSystem();
  const ok = health.data?.status === 'ok';
  const mock = health.data?.solver === 'mock';
  return (
    <header className="header">
      <NavLink to="/geometri" className="brand">
        <Logo />
        <span>{tr.app.name}</span>
      </NavLink>
      <nav className="nav" aria-label="Ana gezinme">
        <NavLink to="/geometri">{tr.nav.geometry}</NavLink>
        <NavLink to="/analiz">{tr.nav.setup}</NavLink>
        <NavLink to="/isler">{tr.nav.jobs}</NavLink>
        <NavLink to="/sonuclar">{tr.nav.results}</NavLink>
        <NavLink to="/veri">{tr.nav.dataset}</NavLink>
        <NavLink to="/egitim">{tr.training.nav}</NavLink>
        <NavLink to="/demo">{tr.demo.nav}</NavLink>
      </nav>
      <div className="header-right">
        {system.data && (
          <span className="pill hide-narrow" title={tr.header.memory}>
            <span className="mono">
              {tr.header.cpu} {system.data.cpu_count}
            </span>
            <span className="faint">·</span>
            <span className="mono">
              {formatBytes(system.data.memory_total_bytes)} {tr.header.memory.toLowerCase()} (
              {formatBytes(system.data.memory_available_bytes)} {tr.header.free})
            </span>
          </span>
        )}
        <span className="pill" data-testid="health-pill" title={health.data ? `v${health.data.version}` : undefined}>
          <span className={`dot ${health.isError ? 'err' : ok ? 'ok' : 'warn'}`} />
          {health.isError ? tr.header.offline : health.data ? (mock ? tr.header.solverMock : tr.header.solverReal) : '…'}
        </span>
        <button
          className="btn sm ghost"
          onClick={toggle}
          aria-label={tr.common.theme}
          title={theme === 'dark' ? tr.common.light : tr.common.dark}
        >
          {theme === 'dark' ? '☀' : '☾'}
        </button>
      </div>
    </header>
  );
}

function Toasts() {
  const toasts = useUi((s) => s.toasts);
  const dismiss = useUi((s) => s.dismissToast);
  return (
    <div className="toasts" role="region" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`} role={t.kind === 'error' ? 'alert' : 'status'}>
          <span>{t.message}</span>
          <button onClick={() => dismiss(t.id)} aria-label={tr.common.close}>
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
