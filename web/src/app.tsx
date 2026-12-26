import { Activity, BarChart3, Boxes, Compass, GraduationCap, Menu, Moon, PlaySquare, Scale, Sun, X } from 'lucide-react';
import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router';
import { Logo } from './components/Logo';
import { Boundary, Loading } from './components/ui';
import { useTheme } from './components/useTheme';

const NAV = [
  ['/', 'Overview', Compass], ['/replay', 'Replay', PlaySquare], ['/analytics', 'Training', Activity], ['/evaluation', 'Evaluation', BarChart3],
  ['/models', 'Models', Boxes], ['/lab', 'Learning lab', GraduationCap], ['/methodology', 'Methodology', Scale],
] as const;

export function Shell() {
  const { pathname, hash } = useLocation(), [open, setOpen] = useState(false), main = useRef<HTMLElement>(null), first = useRef(true);
  useEffect(() => {
    setOpen(false);
    const page = NAV.find(([to]) => to === pathname)?.[1];
    document.title = `${page && page !== 'Overview' ? `${page} · ` : ''}GuardianSwarm${pathname === '/' ? ' · Multi-Agent Reinforcement Learning Research Studio' : ''}`;
    if (first.current) { first.current = false; return; }
    if (!hash) scrollTo(0, 0);
    main.current?.focus({ preventScroll: true });
  }, [pathname, hash]);
  return (
    <div className="lg:grid lg:grid-cols-[13.5rem_minmax(0,1fr)]">
      <a href="#main" className="btn btn-primary absolute top-2 left-2 z-50 -translate-y-20 focus:translate-y-0">Skip to content</a>
      <header className="sticky top-0 z-30 border-b border-line bg-bg lg:h-dvh lg:border-r lg:border-b-0">
        <div className="flex items-center justify-between px-4 py-3 lg:px-5 lg:py-6">
          <Link to="/" className="flex items-center gap-2.5 text-[1.05rem] font-semibold tracking-tight"><Logo /> GuardianSwarm</Link>
          <button className="btn px-2.5 lg:hidden" aria-expanded={open} aria-controls="nav" aria-label={open ? 'Close menu' : 'Open menu'} onClick={() => setOpen(!open)}>{open ? <X size={18} aria-hidden /> : <Menu size={18} aria-hidden />}</button>
        </div>
        <nav id="nav" aria-label="Main" className={`${open ? 'block' : 'hidden'} px-3 pb-4 lg:flex lg:h-[calc(100dvh-5.5rem)] lg:flex-col`}>
          {NAV.map(([to, name, Icon]) => (
            <NavLink key={to} to={to} end className={({ isActive }) => `flex min-h-10 items-center gap-3 rounded-md px-2.5 text-sm font-medium ${isActive ? 'bg-raised text-ink' : 'text-muted hover:text-ink'}`}><Icon size={17} aria-hidden /> {name}</NavLink>))}
          <div className="mt-3 lg:mt-auto"><ThemeButton /></div>
        </nav>
      </header>
      <main id="main" ref={main} tabIndex={-1} className="mx-auto w-full max-w-[86rem] min-w-0 px-4 py-7 outline-none sm:px-8 lg:py-10">
        <Boundary key={pathname}><Suspense fallback={<Loading height={480} label="Opening" />}><Outlet /></Suspense></Boundary>
        <footer className="mt-16 border-t border-line pt-5 text-sm text-muted">GuardianSwarm. A simulation-only research project: it has no connection to physical aircraft.</footer>
      </main>
    </div>
  );
}
function ThemeButton() {
  const dark = useTheme() === 'dark';
  return <button className="flex min-h-10 w-full items-center gap-3 rounded-md px-2.5 text-sm font-medium text-muted hover:text-ink" onClick={() => { const next = dark ? 'light' : 'dark'; document.documentElement.dataset.theme = next; try { localStorage.setItem('gs-theme', next); } catch { /* private mode */ } }}>{dark ? <Sun size={17} aria-hidden /> : <Moon size={17} aria-hidden />} {dark ? 'Light' : 'Dark'} theme</button>;
}
export const pages = {
  Overview: lazy(() => import('./pages/Overview')), Replay: lazy(() => import('./pages/Replay')), Analytics: lazy(() => import('./pages/Analytics')),
  Evaluation: lazy(() => import('./pages/Evaluation')), Models: lazy(() => import('./pages/Models')), Lab: lazy(() => import('./pages/Lab')), Methodology: lazy(() => import('./pages/Methodology')),
};
export const NotFound = () => <div className="py-20"><h1>Page not found</h1><p className="prose-body mt-3">The address may be mistyped, or the page may have moved.</p><Link className="btn btn-primary mt-6" to="/">Go to the overview</Link></div>;
