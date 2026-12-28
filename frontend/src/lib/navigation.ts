import { useEffect, useState } from 'react';
import { samples } from './study';

export type TransitionFamily = 'magnify' | 'lateral' | 'focus';

export interface ChapterDef {
  id: string;
  path: string;
  title: string;
  shortTitle: string;
  group: 'explore' | 'models' | 'experiments' | 'results' | 'research';
  summary: string;
  family: TransitionFamily;
  sampleIdx: number;
  isDarkHeader?: boolean;
  preload: () => Promise<unknown>;
}

export const CHAPTERS: ChapterDef[] = [
  {
    id: 'dataset',
    path: '/dataset',
    title: 'Dataset explorer',
    shortTitle: 'Dataset',
    group: 'explore',
    summary: 'Browse real tissue patches across five hospital centres as contact sheet, spatial gallery, or comparison.',
    family: 'magnify',
    sampleIdx: 0,
    preload: () => import('../pages/DatasetPage'),
  },
  {
    id: 'preprocessing',
    path: '/preprocessing',
    title: 'Stain laboratory',
    shortTitle: 'Stains',
    group: 'explore',
    summary: 'Compare Macenko, Reinhard, and H&E stain augmentation with linked loupes and RGB histograms.',
    family: 'magnify',
    sampleIdx: 1,
    preload: () => import('../pages/PreprocessingPage'),
  },
  {
    id: 'viewer',
    path: '/viewer',
    title: 'Slide viewer',
    shortTitle: 'Viewer',
    group: 'explore',
    summary: 'Locate sampled patches at their recorded whole-slide coordinates with overlays and magnification.',
    family: 'magnify',
    sampleIdx: 2,
    isDarkHeader: true,
    preload: () => import('../pages/ViewerPage'),
  },
  {
    id: 'lab',
    path: '/lab',
    title: 'Model laboratory',
    shortTitle: 'Models',
    group: 'models',
    summary: 'Inspect frozen encoders and run live PyTorch tumour inference on held-out or uploaded patches.',
    family: 'magnify',
    sampleIdx: 3,
    isDarkHeader: true,
    preload: () => import('../pages/LabPage'),
  },
  {
    id: 'studio',
    path: '/studio',
    title: 'Experiment studio',
    shortTitle: 'Studio',
    group: 'models',
    summary: 'Configure reproducible training runs, inspect validation gates, and review saved execution logs.',
    family: 'lateral',
    sampleIdx: 4,
    isDarkHeader: true,
    preload: () => import('../pages/StudioPage'),
  },
  {
    id: 'cross-centre',
    path: '/cross-centre',
    title: 'Cross-centre analysis',
    shortTitle: 'Cross-centre',
    group: 'experiments',
    summary: 'Hold each of the five hospitals out in turn to measure domain shift and worst-centre accuracy.',
    family: 'lateral',
    sampleIdx: 2,
    preload: () => import('../pages/CrossCentrePage'),
  },
  {
    id: 'few-shot',
    path: '/few-shot',
    title: 'Few-shot learning',
    shortTitle: 'Few-shot',
    group: 'experiments',
    summary: 'Vary labelled patch budgets from 1 to 32 per class and inspect slide-level availability.',
    family: 'lateral',
    sampleIdx: 1,
    preload: () => import('../pages/FewShotPage'),
  },
  {
    id: 'experiments',
    path: '/experiments',
    title: 'Experiment comparisons',
    shortTitle: 'Comparisons',
    group: 'experiments',
    summary: 'Match protocol, hospital fold, seed, and budget to compare backbones and stain strategies.',
    family: 'lateral',
    sampleIdx: 0,
    preload: () => import('../pages/ExperimentsPage'),
  },
  {
    id: 'results',
    path: '/results',
    title: 'Results observatory',
    shortTitle: 'Results',
    group: 'results',
    summary: 'Explore ROC curves, interactive confusion matrices, decision thresholds, and error cases.',
    family: 'lateral',
    sampleIdx: 4,
    preload: () => import('../pages/ResultsPage'),
  },
  {
    id: 'insights',
    path: '/insights',
    title: 'Findings',
    shortTitle: 'Findings',
    group: 'results',
    summary: 'Step through question-led discoveries grounded directly in saved pilot experiment records.',
    family: 'focus',
    sampleIdx: 3,
    preload: () => import('../pages/InsightsPage'),
  },
  {
    id: 'research',
    path: '/research',
    title: 'Research brief',
    shortTitle: 'Brief',
    group: 'research',
    summary: 'Read the central question, experimental design, limitations, and primary literature.',
    family: 'focus',
    sampleIdx: 0,
    preload: () => import('../pages/ResearchPage'),
  },
  {
    id: 'methodology',
    path: '/methodology',
    title: 'Methodology',
    shortTitle: 'Methodology',
    group: 'research',
    summary: 'Trace a single tissue patch step by step from raw pixels through frozen encoding and evaluation.',
    family: 'focus',
    sampleIdx: 2,
    isDarkHeader: true,
    preload: () => import('../pages/MethodologyPage'),
  },
  {
    id: 'docs',
    path: '/docs',
    title: 'Reproducibility',
    shortTitle: 'Reproducibility',
    group: 'research',
    summary: 'Switch operating system and device targets for copyable commands, runtime details, and provenance.',
    family: 'focus',
    sampleIdx: 4,
    preload: () => import('../pages/DocsPage'),
  },
];

export interface HeaderGroup {
  key: ChapterDef['group'];
  label: string;
  defaultPath: string;
  tagline: string;
}

export const HEADER_GROUPS: HeaderGroup[] = [
  {
    key: 'explore',
    label: 'Explore',
    defaultPath: '/dataset',
    tagline: 'Inspect real specimens, staining shifts, and slide coordinates.',
  },
  {
    key: 'models',
    label: 'Models',
    defaultPath: '/lab',
    tagline: 'Run frozen encoders and configure reproducible experiments.',
  },
  {
    key: 'experiments',
    label: 'Experiments',
    defaultPath: '/cross-centre',
    tagline: 'Test hospital transfer, label budgets, and matched strategies.',
  },
  {
    key: 'results',
    label: 'Results',
    defaultPath: '/results',
    tagline: 'Examine ROC curves, failure modes, and verified discoveries.',
  },
  {
    key: 'research',
    label: 'Research',
    defaultPath: '/research',
    tagline: 'Follow the research brief, interactive pipeline, and replication guide.',
  },
];

export function getChapterByPath(pathname: string): ChapterDef | undefined {
  return CHAPTERS.find((c) => c.path === pathname);
}

export function getChapterIndex(pathname: string): number {
  return CHAPTERS.findIndex((c) => c.path === pathname);
}

export function getChapterSampleId(chapter: ChapterDef): number {
  return samples[chapter.sampleIdx % samples.length];
}

const preloaded = new Set<string>();
export function preloadRoute(path: string) {
  const clean = path.split(/[?#]/)[0];
  if (preloaded.has(clean)) return;
  const chapter = getChapterByPath(clean);
  if (chapter) {
    preloaded.add(clean);
    chapter.preload().catch(() => preloaded.delete(clean));
  } else if (clean === '/') {
    preloaded.add('/');
    import('../pages/HomePage').catch(() => preloaded.delete('/'));
  }
}

export function resolveTransition(fromPath: string, toPath: string): {
  family: TransitionFamily;
  dir: 'forward' | 'backward';
} {
  const fromIdx = getChapterIndex(fromPath);
  const toIdx = getChapterIndex(toPath);
  const target = getChapterByPath(toPath);
  const dir: 'forward' | 'backward' =
    fromIdx >= 0 && toIdx >= 0 ? (toIdx >= fromIdx ? 'forward' : 'backward') : toPath === '/' ? 'backward' : 'forward';
  if (toPath === '/') return { family: 'focus', dir: 'backward' };
  return { family: target?.family ?? 'focus', dir };
}

// Persistent exploration state across route changes & Back/Forward
const STORAGE_KEY = 'ps-explore-state-v1';

export interface ExploreState {
  homeScrollY: number;
  homeChapter: number;
  center: number;
  modelIdx: number;
  budget: number;
  stain: string;
}

const DEFAULT_STATE: ExploreState = {
  homeScrollY: 0,
  homeChapter: 0,
  center: 2,
  modelIdx: 0,
  budget: 4,
  stain: 'raw',
};

export function readExploreState(): ExploreState {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_STATE };
    const parsed = JSON.parse(raw) as Partial<ExploreState>;
    return {
      homeScrollY: typeof parsed.homeScrollY === 'number' ? Math.max(0, parsed.homeScrollY) : 0,
      homeChapter: typeof parsed.homeChapter === 'number' ? parsed.homeChapter : 0,
      center: typeof parsed.center === 'number' && parsed.center >= 0 && parsed.center <= 4 ? parsed.center : 2,
      modelIdx: typeof parsed.modelIdx === 'number' && parsed.modelIdx >= 0 && parsed.modelIdx <= 2 ? parsed.modelIdx : 0,
      budget: typeof parsed.budget === 'number' && [1, 2, 4, 8, 16, 32].includes(parsed.budget) ? parsed.budget : 4,
      stain: typeof parsed.stain === 'string' ? parsed.stain : 'raw',
    };
  } catch {
    return { ...DEFAULT_STATE };
  }
}

export function saveExploreState(patch: Partial<ExploreState>) {
  try {
    const next = { ...readExploreState(), ...patch };
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    if (patch.modelIdx !== undefined) {
      sessionStorage.setItem('ps-model', String(patch.modelIdx));
    }
    window.dispatchEvent(new Event('ps-explore-state'));
  } catch {
    // Ignore storage quota issues
  }
}

export function useExploreState() {
  const [state, setState] = useState<ExploreState>(() => readExploreState());
  useEffect(() => {
    const sync = () => setState(readExploreState());
    window.addEventListener('ps-explore-state', sync);
    return () => window.removeEventListener('ps-explore-state', sync);
  }, []);
  return [state, saveExploreState] as const;
}

export function hasSavedHomePosition(): boolean {
  return readExploreState().homeScrollY > 180;
}
