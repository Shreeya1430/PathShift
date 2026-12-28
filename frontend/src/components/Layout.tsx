import { ReactNode, useEffect, useRef, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { X } from 'lucide-react';
import { Specimen } from './Specimen';
import { AtlasDirectory, JourneyDock, PersistentHeader } from './Navigation';
import { BrandMark } from './BrandMark';
import { OpticalProgressBeam, OpticalShutter } from './OpticalShutter';
import { AmbientField } from './AmbientField';
import {
  CHAPTERS,
  getChapterByPath,
  getChapterIndex,
  preloadRoute,
  resolveTransition,
} from '../lib/navigation';

export { AtlasDirectory as Directory } from './Navigation';

export function Layout({ children }: { children: ReactNode }) {
  const end = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const { pathname } = useLocation();
  const prevPath = useRef(pathname);
  const [tx, setTx] = useState<{ family: string; dir: string }>({ family: 'focus', dir: 'forward' });
  const [live, setLive] = useState(false);

  useEffect(() => {
    const ch = getChapterByPath(pathname);
    document.title = ch
      ? `PathShift — ${ch.title}`
      : 'PathShift — Computational Pathology Under Domain Shift';
    if (prevPath.current !== pathname) {
      setTx(resolveTransition(prevPath.current, pathname));
      prevPath.current = pathname;
    }
  }, [pathname]);

  useEffect(() => {
    const el = end.current!;
    let off: (() => void) | undefined,
      done = false;
    const io = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting) return;
        io.disconnect();
        import('./Stage').then(({ slide, stage }) => {
          if (done) return;
          off = stage(el, (scene, cam, canvas) => {
            const specimen = slide(47644, 2);
            scene.add(specimen);
            let x = 0,
              y = 0;
            canvas.onpointermove = (ev) => {
              x = ev.offsetX / canvas.clientWidth - 0.5;
              y = ev.offsetY / canvas.clientHeight - 0.5;
            };
            canvas.onpointerleave = () => (x = y = 0);
            return {
              draw: (t) => {
                cam.position.z = Math.max(9, 11 / cam.aspect);
                specimen.rotation.set(-0.44 + y * 0.38, -0.25 + x * 0.35, 0.49 + 0.045 * Math.sin(t * 0.65));
                specimen.position.y = 0.13 * Math.cos(t * 0.7);
              },
            };
          });
        });
      },
      { rootMargin: '350px' }
    );
    io.observe(el);
    return () => {
      done = true;
      io.disconnect();
      off?.();
    };
  }, []);

  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((x) => setLive(x.status === 'ok'))
      .catch(() => setLive(false));
  }, [pathname]);

  const openAtlas = () => {
    if (!dialog.current?.open) dialog.current?.showModal();
  };
  const closeAtlas = () => dialog.current?.close();

  const routeIdx = getChapterIndex(pathname);
  const progressPct = routeIdx >= 0 ? Math.round(((routeIdx + 1) / CHAPTERS.length) * 100) : 0;
  const prevChapter = routeIdx >= 0 ? CHAPTERS[(routeIdx - 1 + CHAPTERS.length) % CHAPTERS.length] : null;
  const nextChapter = routeIdx >= 0 ? CHAPTERS[(routeIdx + 1) % CHAPTERS.length] : null;

  return (
    <>
      <PersistentHeader openAtlas={openAtlas} />
      <OpticalProgressBeam />
      <OpticalShutter />

      <dialog
        className="index"
        ref={dialog}
        aria-label="PathShift interactive chapter atlas"
        onClick={(e) => {
          if (e.target === dialog.current) closeAtlas();
        }}
      >
        <button type="button" className="atlas-close-btn" onClick={closeAtlas}>
          Close <X size={15} />
        </button>
        <AtlasDirectory close={closeAtlas} />
      </dialog>

      <Specimen />

      <main
        key={pathname}
        className={'route route-' + pathname.slice(1)}
        data-transition={pathname === '/' ? undefined : tx.family}
        data-dir={tx.dir}
      >
        {pathname !== '/' && (
          <div className="mode" role="status">
            {live ? 'Local API connected' : 'Offline mode · Live inference unavailable'} · Saved pilot results · Research use only
          </div>
        )}
        {children}
        {pathname !== '/' && prevChapter && nextChapter && (
          <div className="chapter-progress-wrap">
            <div className="chapter-progress-bar">
              <i style={{ width: progressPct + '%' }} />
            </div>
            <div className="chapter-progress-meta">
              <span>
                Journey step {String(routeIdx + 1).padStart(2, '0')} / {CHAPTERS.length}
              </span>
              <span>{progressPct}% complete</span>
            </div>
            <nav className="neighbor" aria-label="Chapter progression">
              <Link
                viewTransition
                to={prevChapter.path}
                onMouseEnter={() => preloadRoute(prevChapter.path)}
                onFocus={() => preloadRoute(prevChapter.path)}
              >
                <small>← Previous chapter</small>
                <br />
                {prevChapter.title}
              </Link>
              <Link
                viewTransition
                to={nextChapter.path}
                onMouseEnter={() => preloadRoute(nextChapter.path)}
                onFocus={() => preloadRoute(nextChapter.path)}
              >
                <small>Continue journey →</small>
                <br />
                {nextChapter.title}
              </Link>
            </nav>
          </div>
        )}
      </main>

      <JourneyDock openAtlas={openAtlas} />

      <footer className="closing closing-minimal ps-shader-section">
        <AmbientField intensity={0.62} />
        <section className="echo" aria-hidden ref={end} />
        <div className="ps-shader-content">
        <div className="lastQuestion">
          <span>
            What changes.
            <br />
            <em>What remains.</em>
          </span>
          <button
            type="button"
            onClick={() =>
              window.scrollTo({
                top: 0,
                behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
              })
            }
          >
            Return to top ↑
          </button>
        </div>
        <Link viewTransition className="mark" to="/" onMouseEnter={() => preloadRoute('/')}>
          Path<em>Shift</em>
        </Link>
        <nav className="closing-links" aria-label="Footer navigation">
          {[
            ['/dataset', 'Dataset'],
            ['/lab', 'Laboratory'],
            ['/experiments', 'Experiments'],
            ['/results', 'Results'],
            ['/research', 'Research'],
            ['/methodology', 'Methodology'],
            ['/docs', 'Reproducibility'],
          ].map(([to, label]) => (
            <Link key={to} viewTransition to={to} onMouseEnter={() => preloadRoute(to)}>
              {label}
            </Link>
          ))}
          <a href="https://github.com/Shreeya1430/PathShift" target="_blank" rel="noreferrer">
            GitHub ↗
          </a>
        </nav>
        <div className="closing-row">
          <small style={{ display: 'inline-flex', alignItems: 'center', gap: '0.55rem' }}>
            <BrandMark size={18} /> For research use only · Not for clinical diagnosis.
          </small>
          <div style={{ display: 'flex', gap: '1.25rem', alignItems: 'center', flexWrap: 'wrap' }}>
            <button type="button" onClick={openAtlas}>
              All 13 chapters
            </button>
            <a href="https://registry.opendata.aws/camelyon/" target="_blank" rel="noreferrer">
              CAMELYON17 ↗
            </a>
            <a href="https://wilds.stanford.edu/" target="_blank" rel="noreferrer">
              WILDS ↗
            </a>
          </div>
        </div>
        </div>
      </footer>
    </>
  );
}
