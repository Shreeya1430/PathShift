import { lazy, Suspense, useEffect, useRef } from 'react';
import { createBrowserRouter, RouterProvider, Route, Routes, useLocation, useNavigationType } from 'react-router-dom';
import { Layout } from './components/Layout';
import { readExploreState, saveExploreState } from './lib/navigation';
import './styles/dive.css';
import './styles/follow.css';
import './styles/edition.css';
import './styles/instruments.css';
import './styles/journey.css';
import './styles/experience.css';

const HomePage = lazy(() => import('./pages/HomePage').then((m) => ({ default: m.HomePage })));
const ResearchPage = lazy(() => import('./pages/ResearchPage').then((m) => ({ default: m.ResearchPage })));
const MethodologyPage = lazy(() => import('./pages/MethodologyPage').then((m) => ({ default: m.MethodologyPage })));
const DatasetPage = lazy(() => import('./pages/DatasetPage').then((m) => ({ default: m.DatasetPage })));
const PreprocessingPage = lazy(() => import('./pages/PreprocessingPage').then((m) => ({ default: m.PreprocessingPage })));
const LabPage = lazy(() => import('./pages/LabPage').then((m) => ({ default: m.LabPage })));
const StudioPage = lazy(() => import('./pages/StudioPage').then((m) => ({ default: m.StudioPage })));
const ViewerPage = lazy(() => import('./pages/ViewerPage').then((m) => ({ default: m.ViewerPage })));
const CrossCentrePage = lazy(() => import('./pages/CrossCentrePage').then((m) => ({ default: m.CrossCentrePage })));
const FewShotPage = lazy(() => import('./pages/FewShotPage').then((m) => ({ default: m.FewShotPage })));
const ExperimentsPage = lazy(() => import('./pages/ExperimentsPage').then((m) => ({ default: m.ExperimentsPage })));
const ResultsPage = lazy(() => import('./pages/ResultsPage').then((m) => ({ default: m.ResultsPage })));
const InsightsPage = lazy(() => import('./pages/InsightsPage').then((m) => ({ default: m.InsightsPage })));
const DocsPage = lazy(() => import('./pages/DocsPage').then((m) => ({ default: m.DocsPage })));

function ScrollManager() {
  const { pathname, hash, state } = useLocation();
  const navType = useNavigationType();
  const lastPath = useRef(pathname);

  // Continuously save homepage scroll position so Back or "Resume homepage dive" restores exactly
  useEffect(() => {
    if (pathname !== '/') return;
    let raf = 0;
    const onScroll = () => {
      if (raf) return;
      raf = requestAnimationFrame(() => {
        saveExploreState({ homeScrollY: window.scrollY });
        raf = 0;
      });
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, [pathname]);

  useEffect(() => {
    const shouldRestoreHome =
      pathname === '/' &&
      !hash &&
      (navType === 'POP' || Boolean((state as { restoreScroll?: boolean } | null)?.restoreScroll));

    if (hash && /^#(part[0-9]+|mistakes|Question|Design|Limits|References|next-chapter)$/.test(hash)) {
      const reveal = () => {
        const node = document.getElementById(hash.slice(1));
        if (node) {
          node.scrollIntoView({ behavior: 'instant' });
          return true;
        }
        return false;
      };
      if (reveal()) {
        lastPath.current = pathname;
        return;
      }
      const observer = new MutationObserver(() => {
        if (reveal()) observer.disconnect();
      });
      observer.observe(document.body, { childList: true, subtree: true });
      const timer = window.setTimeout(() => observer.disconnect(), 2500);
      lastPath.current = pathname;
      return () => {
        observer.disconnect();
        window.clearTimeout(timer);
      };
    }

    if (shouldRestoreHome) {
      const targetY = readExploreState().homeScrollY;
      if (targetY > 80) {
        const apply = () => {
          if (document.documentElement.scrollHeight >= targetY + window.innerHeight * 0.5) {
            window.scrollTo({ top: targetY, behavior: 'instant' });
            return true;
          }
          return false;
        };
        if (!apply()) {
          const observer = new MutationObserver(() => {
            if (apply()) observer.disconnect();
          });
          observer.observe(document.body, { childList: true, subtree: true });
          const timer = window.setTimeout(() => {
            window.scrollTo({ top: targetY, behavior: 'instant' });
            observer.disconnect();
          }, 1200);
          lastPath.current = pathname;
          return () => {
            observer.disconnect();
            window.clearTimeout(timer);
          };
        }
        lastPath.current = pathname;
        return;
      }
    }

    if (lastPath.current !== pathname) {
      window.scrollTo({ top: 0, behavior: 'instant' });
      lastPath.current = pathname;
    }
  }, [pathname, hash, navType, state]);

  return null;
}

function RouteFallback() {
  return (
    <div className="page-shell">
      <div className="loading-bar" />
    </div>
  );
}

function Shell() {
  return (
    <>
      <ScrollManager />
      <Layout>
        <Suspense fallback={<RouteFallback />}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/research" element={<ResearchPage />} />
            <Route path="/methodology" element={<MethodologyPage />} />
            <Route path="/dataset" element={<DatasetPage />} />
            <Route path="/preprocessing" element={<PreprocessingPage />} />
            <Route path="/lab" element={<LabPage />} />
            <Route path="/studio" element={<StudioPage />} />
            <Route path="/viewer" element={<ViewerPage />} />
            <Route path="/cross-centre" element={<CrossCentrePage />} />
            <Route path="/few-shot" element={<FewShotPage />} />
            <Route path="/experiments" element={<ExperimentsPage />} />
            <Route path="/results" element={<ResultsPage />} />
            <Route path="/insights" element={<InsightsPage />} />
            <Route path="/docs" element={<DocsPage />} />
            <Route path="*" element={<HomePage />} />
          </Routes>
        </Suspense>
      </Layout>
    </>
  );
}

const router = createBrowserRouter([{ path: '*', element: <Shell /> }]);
export default function App() {
  return <RouterProvider router={router} />;
}
