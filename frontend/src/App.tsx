import { lazy, Suspense, useEffect } from 'react';
import { createBrowserRouter, RouterProvider, Route, Routes, useLocation } from 'react-router-dom';
import { Layout } from './components/Layout';
import './styles/dive.css'
import './styles/follow.css'
import './styles/edition.css'
import './styles/instruments.css'
import './styles/journey.css'
const HomePage=lazy(()=>import('./pages/HomePage').then(m=>({default:m.HomePage})))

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

function ScrollToTop() {
  const { pathname,hash } = useLocation();
  useEffect(() => {
    if(hash&&/^#(part[0-9]+|mistakes)$/.test(hash)){
      const reveal=()=>{const node=document.getElementById(hash.slice(1));if(node){node.scrollIntoView({behavior:'instant'});return true}return false}
      if(reveal())return
      const observer=new MutationObserver(()=>{if(reveal())observer.disconnect()})
      observer.observe(document.body,{childList:true,subtree:true})
      return ()=>observer.disconnect()
    }
    window.scrollTo(0, 0);
  }, [pathname,hash]);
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
      <ScrollToTop />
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
const router=createBrowserRouter([{path:'*',element:<Shell/>}])
export default function App(){return <RouterProvider router={router}/>}
