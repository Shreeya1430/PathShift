import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { ArrowLeft, ArrowRight, ArrowUpRight, ChevronDown, Compass, Layers, Menu, X } from 'lucide-react';
import {
  CHAPTERS,
  HEADER_GROUPS,
  ChapterDef,
  getChapterByPath,
  getChapterIndex,
  getChapterSampleId,
  preloadRoute,
  readExploreState,
} from '../lib/navigation';
import { avg, models, photo, samples, useStudy } from '../lib/study';
import { BrandMark } from './BrandMark';

function MiniChartPreview({ chapterId }: { chapterId: string }) {
  const { study } = useStudy();

  if (chapterId === 'few-shot' && study) {
    const ks = [1, 2, 4, 8, 16, 32];
    const pts = ks
      .map((k, i) => {
        const vals = study.few.filter((r) => r.k === k && r.model === 'phikon').map((r) => r.accuracy);
        const y = vals.length ? 90 - avg(vals) * 74 : 50;
        return `${10 + i * 16},${y}`;
      })
      .join(' ');
    return (
      <svg className="atlas-mini-chart" viewBox="0 0 100 100" aria-hidden>
        <path d="M10 14V90H90" stroke="rgba(255,244,227,0.3)" fill="none" strokeWidth="1" />
        <polyline points={pts} fill="none" stroke="#f0ab96" strokeWidth="2.4" />
        {ks.map((k, i) => {
          const vals = study.few.filter((r) => r.k === k && r.model === 'phikon').map((r) => r.accuracy);
          const y = vals.length ? 90 - avg(vals) * 74 : 50;
          return <circle key={k} cx={10 + i * 16} cy={y} r="2.4" fill="#fff4e3" />;
        })}
      </svg>
    );
  }

  if (chapterId === 'cross-centre' && study) {
    return (
      <svg className="atlas-mini-chart" viewBox="0 0 100 100" aria-hidden>
        {[0, 1, 2, 3, 4].map((c) => {
          const vals = study.runs
            .filter((r) => r.protocol === 'LOCO' && r.center === c && r.strategy === 'raw_linear' && r.model === 'phikon')
            .map((r) => r.accuracy);
          const h = vals.length ? avg(vals) * 68 : 20;
          return (
            <g key={c}>
              <rect x={12 + c * 16} y={84 - h} width="10" height={h} fill={c === 4 ? '#f0ab96' : 'rgba(255,244,227,0.68)'} />
              <text x={17 + c * 16} y="95" textAnchor="middle" fill="#e8d8ca" fontSize="7" fontFamily="Aptos, Arial">
                C{c}
              </text>
            </g>
          );
        })}
      </svg>
    );
  }

  if (chapterId === 'results' && study) {
    const run = study.runs.find((r) => r.model === models[0] && r.protocol === 'LOCO' && r.center === 2 && r.strategy === 'raw_linear' && r.seed === 42);
    const pts = run ? run.roc.map(([x, y]) => `${10 + x * 80},${88 - y * 76}`).join(' ') : '10,88 90,12';
    return (
      <svg className="atlas-mini-chart" viewBox="0 0 100 100" aria-hidden>
        <path d="M10 88L90 12" stroke="rgba(255,244,227,0.28)" strokeDasharray="3 3" fill="none" />
        <polyline points={pts} fill="none" stroke="#f0ab96" strokeWidth="2.4" />
      </svg>
    );
  }

  if (chapterId === 'methodology' || chapterId === 'lab') {
    return (
      <svg className="atlas-mini-chart" viewBox="0 0 100 100" aria-hidden>
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i} transform={`translate(${10 + i * 17}, ${30 + (i % 2) * 6})`}>
            <rect width="10" height={34 - (i % 2) * 8} fill="#7e2842" stroke="#f3cdac" strokeWidth="1" />
            {i < 4 && <line x1="10" y1="16" x2="17" y2="16" stroke="rgba(255,244,227,0.5)" />}
          </g>
        ))}
      </svg>
    );
  }

  return null;
}

export function AtlasDirectory({ close }: { close: () => void }) {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const currentIdx = getChapterIndex(pathname);
  const [activeIdx, setActiveIdx] = useState(currentIdx >= 0 ? currentIdx : 0);
  const listRef = useRef<HTMLDivElement>(null);
  const savedScroll = useMemo(() => readExploreState().homeScrollY, []);

  useEffect(() => {
    setActiveIdx(currentIdx >= 0 ? currentIdx : 0);
  }, [currentIdx]);

  useEffect(() => {
    samples.forEach((id) => {
      const i = new Image();
      i.src = photo(id);
    });
  }, []);

  const active = CHAPTERS[activeIdx] || CHAPTERS[0];
  const sampleId = getChapterSampleId(active);

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIdx((i) => (i + 1) % CHAPTERS.length);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIdx((i) => (i - 1 + CHAPTERS.length) % CHAPTERS.length);
    } else if (e.key === 'Home') {
      e.preventDefault();
      setActiveIdx(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setActiveIdx(CHAPTERS.length - 1);
    }
  };

  const handleResumeHome = () => {
    close();
    navigate('/', { state: { restoreScroll: true } });
  };

  return (
    <div className="atlas-shell" onKeyDown={onKeyDown}>
      <div className="atlas-head">
        <div>
          <span className="atlas-eyebrow">Interactive scientific atlas · 13 chapters</span>
          <h2 className="atlas-title">
            Navigate <em>PathShift</em>
          </h2>
        </div>
        <div className="atlas-head-actions">
          {savedScroll > 180 && pathname !== '/' && (
            <button
              type="button"
              className="atlas-resume-btn"
              onClick={handleResumeHome}
              onMouseEnter={() => preloadRoute('/')}
            >
              <Compass size={15} />
              <span>Resume homepage dive</span>
            </button>
          )}
          <Link
            viewTransition
            to="/"
            className="atlas-home-link"
            onClick={close}
            onMouseEnter={() => preloadRoute('/')}
          >
            Opening slide
            <ArrowUpRight size={15} />
          </Link>
        </div>
      </div>

      <div className="atlas-grid">
        <div className="atlas-list" ref={listRef} role="navigation" aria-label="Chapter directory">
          {HEADER_GROUPS.map((grp) => {
            const items = CHAPTERS.filter((c) => c.group === grp.key);
            return (
              <div key={grp.key} className="atlas-group">
                <div className="atlas-group-label">{grp.label}</div>
                {items.map((ch) => {
                  const idx = CHAPTERS.indexOf(ch);
                  const isCurrent = ch.path === pathname;
                  const isActive = idx === activeIdx;
                  return (
                    <Link
                      key={ch.id}
                      viewTransition
                      to={ch.path}
                      onClick={close}
                      onMouseEnter={() => {
                        setActiveIdx(idx);
                        preloadRoute(ch.path);
                      }}
                      onFocus={() => {
                        setActiveIdx(idx);
                        preloadRoute(ch.path);
                      }}
                      className={`atlas-item ${isActive ? 'is-active' : ''} ${isCurrent ? 'is-current' : ''}`}
                      aria-current={isCurrent ? 'page' : undefined}
                    >
                      <span className="atlas-num">{String(idx + 1).padStart(2, '0')}</span>
                      <span className="atlas-name">{ch.title}</span>
                      {isCurrent && <span className="atlas-here">Here</span>}
                      <ArrowUpRight className="atlas-arrow" size={18} />
                    </Link>
                  );
                })}
              </div>
            );
          })}
        </div>

        <aside className="atlas-preview" aria-live="polite">
          <div className="atlas-preview-media" data-family={active.family}>
            <img
              key={active.id}
              src={photo(sampleId)}
              alt={`${active.title} tissue preview`}
              className="atlas-preview-img"
            />
            <div className="atlas-preview-scrim" />
            <MiniChartPreview chapterId={active.id} />
            <span className="atlas-preview-num">{String(activeIdx + 1).padStart(2, '0')} / 13</span>
            <span className="atlas-preview-family">
              {active.family === 'magnify' ? 'Magnification' : active.family === 'lateral' ? 'Analysis' : 'Publication'}
            </span>
          </div>
          <div className="atlas-preview-meta" key={active.id}>
            <small>{HEADER_GROUPS.find((g) => g.key === active.group)?.label}</small>
            <h3>{active.title}</h3>
            <p>{active.summary}</p>
            <Link
              viewTransition
              to={active.path}
              onClick={close}
              className="atlas-preview-cta"
            >
              <span>Enter {active.title}</span>
              <ArrowRight size={15} />
            </Link>
          </div>
        </aside>
      </div>

      <div className="atlas-foot">
        <span>Use ↑ ↓ keys to preview chapters · Enter to open · Esc to close</span>
        <span>For research use only</span>
      </div>
    </div>
  );
}

export function PersistentHeader({
  openAtlas,
}: {
  openAtlas: () => void;
}) {
  const { pathname } = useLocation();
  const currentChapter = getChapterByPath(pathname);
  const activeGroup = currentChapter?.group ?? null;
  const isHome = pathname === '/';
  const [openGroup, setOpenGroup] = useState<string | null>(null);
  const [scrolled, setScrolled] = useState(false);
  const [hidden, setHidden] = useState(false);
  const lastY = useRef(0);
  const closeTimer = useRef<number>();
  const headerRef = useRef<HTMLElement>(null);

  useEffect(() => {
    setOpenGroup(null);
  }, [pathname]);

  useEffect(() => {
    let ticking = false;
    const onScroll = () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(() => {
        const y = window.scrollY;
        setScrolled(y > 32);
        if (isHome) {
          // On the cinematic 3D dive, stay accessible and compact; only hide lightly on fast downward dives past hero
          setHidden(false);
        } else {
          if (y > 140 && y > lastY.current + 10 && !openGroup) {
            setHidden(true);
          } else if (y < lastY.current - 6 || y < 110) {
            setHidden(false);
          }
        }
        lastY.current = y;
        ticking = false;
      });
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, [isHome, openGroup]);

  useEffect(() => {
    const onClickOutside = (e: MouseEvent) => {
      if (headerRef.current && !headerRef.current.contains(e.target as Node)) {
        setOpenGroup(null);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenGroup(null);
    };
    document.addEventListener('mousedown', onClickOutside);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onClickOutside);
      document.removeEventListener('keydown', onKey);
    };
  }, []);

  const enterGroup = (key: string) => {
    window.clearTimeout(closeTimer.current);
    setOpenGroup(key);
    CHAPTERS.filter((c) => c.group === key).forEach((c) => preloadRoute(c.path));
  };

  const leaveGroup = () => {
    closeTimer.current = window.setTimeout(() => setOpenGroup(null), 160);
  };

  const tone: 'dark' | 'light' = isHome || (currentChapter?.isDarkHeader && !scrolled) ? 'dark' : 'light';
  const dropdownGroup = HEADER_GROUPS.find((g) => g.key === openGroup);
  const dropdownItems = openGroup ? CHAPTERS.filter((c) => c.group === openGroup) : [];

  return (
    <header
      ref={headerRef}
      className={`ps-header ps-header--${tone} ${scrolled ? 'is-compact' : ''} ${hidden ? 'is-hidden' : ''} ${isHome ? 'is-home' : ''}`}
      onMouseLeave={leaveGroup}
    >
      <div className="ps-header-inner">
        <Link
          viewTransition
          className="ps-brand"
          to="/"
          onMouseEnter={() => preloadRoute('/')}
          onClick={() => setOpenGroup(null)}
        >
          <BrandMark size={28} />
          <span>
            Path<em>Shift</em>
          </span>
        </Link>

        <nav className="ps-nav" aria-label="Primary navigation">
          {HEADER_GROUPS.map((grp) => {
            const isOpen = openGroup === grp.key;
            const isActive = activeGroup === grp.key;
            return (
              <div
                key={grp.key}
                className="ps-nav-item"
                onMouseEnter={() => enterGroup(grp.key)}
              >
                <button
                  type="button"
                  className={`ps-nav-trigger ${isActive ? 'is-active' : ''} ${isOpen ? 'is-open' : ''}`}
                  aria-expanded={isOpen}
                  aria-haspopup="menu"
                  onClick={() => setOpenGroup(isOpen ? null : grp.key)}
                  onFocus={() => CHAPTERS.filter((c) => c.group === grp.key).forEach((c) => preloadRoute(c.path))}
                >
                  <span>{grp.label}</span>
                  <ChevronDown size={13} className="ps-chevron" aria-hidden />
                  <i className="ps-underline" aria-hidden />
                </button>
              </div>
            );
          })}
        </nav>

        <div className="ps-header-end">
          <button
            type="button"
            className="ps-atlas-btn"
            onClick={() => {
              setOpenGroup(null);
              openAtlas();
            }}
            aria-label="Open full-screen chapter atlas"
          >
            <Layers size={15} aria-hidden />
            <span className="ps-atlas-label">Atlas</span>
            <Menu size={16} className="ps-atlas-menu" aria-hidden />
          </button>
        </div>
      </div>

      {/* Grouped Dropdown Panel */}
      {dropdownGroup && (
        <div
          className="ps-dropdown"
          role="menu"
          onMouseEnter={() => window.clearTimeout(closeTimer.current)}
          onMouseLeave={leaveGroup}
        >
          <div className="ps-dropdown-inner">
            <div className="ps-dropdown-lead">
              <small>{dropdownGroup.label}</small>
              <p>{dropdownGroup.tagline}</p>
            </div>
            <div className="ps-dropdown-links">
              {dropdownItems.map((ch: ChapterDef) => {
                const idx = CHAPTERS.indexOf(ch);
                const isHere = ch.path === pathname;
                return (
                  <Link
                    key={ch.id}
                    viewTransition
                    role="menuitem"
                    to={ch.path}
                    className={`ps-drop-card ${isHere ? 'is-here' : ''}`}
                    onClick={() => setOpenGroup(null)}
                    onMouseEnter={() => preloadRoute(ch.path)}
                    onFocus={() => preloadRoute(ch.path)}
                  >
                    <img src={photo(getChapterSampleId(ch))} alt="" aria-hidden />
                    <div>
                      <span className="ps-drop-meta">
                        <span>{String(idx + 1).padStart(2, '0')}</span>
                        {isHere && <em>Current</em>}
                      </span>
                      <strong>
                        {ch.title}
                        <ArrowUpRight size={14} aria-hidden />
                      </strong>
                      <p>{ch.summary}</p>
                    </div>
                  </Link>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </header>
  );
}

export function JourneyDock({
  openAtlas,
}: {
  openAtlas: () => void;
}) {
  const { pathname } = useLocation();
  const idx = getChapterIndex(pathname);
  const [nearFooter, setNearFooter] = useState(false);
  const [hoverNext, setHoverNext] = useState(false);
  const [collapsed, setCollapsed] = useState(false);

  const checkFooter = useCallback(() => {
    const footer = document.querySelector('footer.closing');
    if (!footer) {
      setNearFooter(false);
      return;
    }
    const rect = footer.getBoundingClientRect();
    setNearFooter(rect.top < window.innerHeight + 24);
  }, []);

  useEffect(() => {
    setHoverNext(false);
    checkFooter();
    window.addEventListener('scroll', checkFooter, { passive: true });
    window.addEventListener('resize', checkFooter, { passive: true });
    return () => {
      window.removeEventListener('scroll', checkFooter);
      window.removeEventListener('resize', checkFooter);
    };
  }, [pathname, checkFooter]);

  if (idx < 0 || pathname === '/') return null;

  const prev = CHAPTERS[(idx - 1 + CHAPTERS.length) % CHAPTERS.length];
  const current = CHAPTERS[idx];
  const next = CHAPTERS[(idx + 1) % CHAPTERS.length];
  const progress = Math.round(((idx + 1) / CHAPTERS.length) * 100);

  if (collapsed) {
    return (
      <button
        type="button"
        className="journey-dock-restore"
        onClick={() => setCollapsed(false)}
        aria-label="Show journey navigator"
      >
        <span>{String(idx + 1).padStart(2, '0')} / {CHAPTERS.length}</span>
        <Layers size={14} aria-hidden />
      </button>
    );
  }

  return (
    <aside
      className={`journey-dock ${nearFooter ? 'is-hidden' : ''}`}
      aria-label="Chapter journey navigator"
    >
      {hoverNext && (
        <div className="journey-dock-preview" aria-hidden>
          <img src={photo(getChapterSampleId(next))} alt="" />
          <div>
            <small>Next chapter · {String(((idx + 1) % CHAPTERS.length) + 1).padStart(2, '0')}</small>
            <strong>{next.title}</strong>
            <span>{next.summary}</span>
          </div>
        </div>
      )}

      <div className="journey-dock-bar">
        <Link
          viewTransition
          to={prev.path}
          className="jd-step jd-prev"
          onMouseEnter={() => preloadRoute(prev.path)}
          onFocus={() => preloadRoute(prev.path)}
          title={`Previous: ${prev.title}`}
        >
          <ArrowLeft size={14} aria-hidden />
          <span className="jd-label">{prev.shortTitle}</span>
        </Link>

        <button
          type="button"
          className="jd-center"
          onClick={openAtlas}
          aria-label={`Chapter ${idx + 1} of ${CHAPTERS.length}: ${current.title}. Open atlas directory`}
        >
          <span className="jd-counter">
            {String(idx + 1).padStart(2, '0')} / {CHAPTERS.length}
          </span>
          <span className="jd-current">{current.title}</span>
          <span className="jd-progress" aria-hidden>
            <i style={{ width: `${progress}%` }} />
          </span>
        </button>

        <Link
          viewTransition
          to={next.path}
          className="jd-step jd-next"
          onMouseEnter={() => {
            setHoverNext(true);
            preloadRoute(next.path);
          }}
          onMouseLeave={() => setHoverNext(false)}
          onFocus={() => {
            setHoverNext(true);
            preloadRoute(next.path);
          }}
          onBlur={() => setHoverNext(false)}
          title={`Next: ${next.title}`}
        >
          <span className="jd-label">{next.shortTitle}</span>
          <ArrowRight size={14} aria-hidden />
        </Link>

        <button
          type="button"
          className="jd-collapse"
          onClick={() => setCollapsed(true)}
          aria-label="Collapse journey navigator"
          title="Hide navigator"
        >
          <X size={13} />
        </button>
      </div>
    </aside>
  );
}
