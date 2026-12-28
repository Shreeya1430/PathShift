export interface ModelInfo {
  id: string;
  name: string;
  full_name: string;
  category: string;
  architecture: string;
  hf_repo: string;
  embedding_dim: number;
  input_size: number;
  license: string;
  gated: boolean;
  role: string;
  setup_command: string;
  token_present: boolean;
  status: string;
  status_detail: string;
  extracted_stain_modes: string[];
  trained_strategies: string[];
  is_trained: boolean;
}

export interface HealthResponse {
  status: string;
  platform: string;
  python: string;
  torch: string;
  cuda_available: boolean;
  openslide_available: boolean;
  openslide_note: string;
  dataset_ready: boolean;
  experiments_ready: boolean;
  trained_checkpoints: number;
}

export interface CentreStat {
  center: number;
  name: string;
  institution: string;
  scanner: string;
  wilds_split: string;
  n_patches: number;
  n_tumor: number;
  n_normal: number;
  tumor_ratio: number;
  n_slides: number;
  n_patients: number;
  n_positive_slides: number;
  n_negative_slides: number;
}

export interface DatasetSummaryResponse {
  cohort: {
    cohort_name: string;
    is_full_corpus: boolean;
    total_patches: number;
    verified_on_disk: number;
    total_tumor_patches: number;
    total_normal_patches: number;
    overall_tumor_ratio: number;
    total_slides: number;
    total_positive_slides: number;
    total_negative_slides: number;
    total_patients: number;
    total_centres: number;
    per_centre: CentreStat[];
    max_few_shot_k_available: number;
    official_stages_metadata: {
      total_patients: number;
      total_slides: number;
      patient_stages: Record<string, number>;
      slide_labels: Record<string, number>;
      slides_per_centre: Record<string, number>;
    } | null;
  };
  full_wilds_corpus: {
    dataset_name: string;
    source_url: string;
    hf_mirror: string;
    license: string;
    patch_size: number;
    label_region_size: number;
    total_patches: number;
    total_labeled_slides: number;
    total_centres: number;
    splits: Record<string, { centers: number[]; num_patches: number }>;
    published_baselines: Array<{
      source: string;
      model: string;
      method: string;
      id_train_acc: number | null;
      id_train_std: number | null;
      ood_val_acc: number | null;
      ood_val_std: number | null;
      ood_test_acc: number | null;
      ood_test_std: number | null;
      note: string;
    }>;
  };
  centers_metadata: Record<string, { name: string; institution: string; scanner: string; wilds_split: string; short_label: string }>;
}

export interface StainStatsResponse {
  method: string;
  reference_centers: number[];
  max_per_centre: number;
  centres: Array<{
    center: number;
    name: string;
    scanner: string;
    wilds_split: string;
    n_sampled: number;
    rgb_mean: number[];
    rgb_std: number[];
    lab_mean: number[];
    lab_std: number[];
    od_mean: number[];
    hex_swatch: string;
    delta_e_from_c0: number;
    histograms: { r: number[]; g: number[]; b: number[] };
  }>;
  delta_e_matrix: Record<string, Record<string, number>>;
}

export interface PatchItem {
  image_id: number;
  filename: string;
  center: number;
  center_name: string;
  wilds_split: string;
  patient: number;
  node: number;
  slide: number;
  label: number;
  label_name: string;
  x_coord: number;
  y_coord: number;
}

export interface MetricAgg {
  mean: number | null;
  std: number | null;
  values: number[];
}

export interface AblationRow {
  backbone: string;
  backbone_name: string;
  strategy_id: string;
  strategy_label: string;
  head: string;
  train_mode: string;
  eval_mode: string;
  use_stain_aug: boolean;
  trainable_params: number;
  val_accuracy: MetricAgg;
  val_auroc: MetricAgg;
  test_accuracy: MetricAgg;
  test_auroc: MetricAgg;
  test_f1: MetricAgg;
  test_ece: MetricAgg;
  seeds: Array<{ seed: number; val: Record<string, number | null>; test: Record<string, number | null> }>;
}

export interface LocoRow {
  backbone: string;
  backbone_name: string;
  strategy_id: string;
  strategy_label: string;
  head: string;
  mean_accuracy: number;
  mean_auroc: number | null;
  worst_centre_id: number;
  worst_centre_accuracy: MetricAgg;
  centre_gap: number;
  per_centre: Record<
    string,
    {
      center: number;
      name: string;
      scanner: string;
      wilds_split: string;
      n_eval_patches: number;
      accuracy: MetricAgg;
      auroc: MetricAgg;
      f1: MetricAgg;
    }
  >;
}

export interface FewShotCurve {
  backbone: string;
  backbone_name: string;
  strategy_id: string;
  head: string;
  eval_center: number;
  train_centers: number[];
  max_feasible_k: number;
  points: Array<{
    k_slides_per_class: number;
    status: string;
    note?: string;
    avg_train_patches?: number;
    accuracy: MetricAgg | null;
    auroc: MetricAgg | null;
  }>;
}

export interface SlideSummary {
  slide_id: string;
  center: number;
  center_name: string;
  scanner: string;
  wilds_split: string;
  slide: number;
  patient: number;
  node: number;
  n_patches: number;
  n_tumor_patches: number;
  tumor_fraction: number;
  slide_label: number;
  mil_tumor_prob: number | null;
}

export interface SlideViewerData {
  slide_id: string;
  center: number;
  center_name: string;
  institution: string;
  scanner: string;
  wilds_split: string;
  patient: number;
  node: number;
  slide: number;
  slide_label: number;
  n_patches: number;
  n_tumor_patches: number;
  tumor_fraction: number;
  backbone: string;
  available_backbones: string[];
  mil_slide_tumor_prob: number | null;
  mil_slide_pred: number | null;
  bounds: { min_x: number; max_x: number; min_y: number; max_y: number };
  patches: Array<{
    image_id: number;
    filename: string;
    x_coord: number;
    y_coord: number;
    ground_truth: number;
    pred_prob: number | null;
    attention_weight: number | null;
    attention_norm: number;
  }>;
}

const API_BASE = '/api';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetchJson<HealthResponse>('/health'),
  models: () => fetchJson<{ models: ModelInfo[] }>('/models'),
  datasetSummary: () => fetchJson<DatasetSummaryResponse>('/dataset/summary'),
  stainStats: () => fetchJson<StainStatsResponse>('/dataset/stain-stats'),
  patches: (params: { center?: number; label?: number; slide?: number; offset?: number; limit?: number } = {}) => {
    const q = new URLSearchParams();
    if (params.center !== undefined) q.set('center', String(params.center));
    if (params.label !== undefined) q.set('label', String(params.label));
    if (params.slide !== undefined) q.set('slide', String(params.slide));
    if (params.offset !== undefined) q.set('offset', String(params.offset));
    if (params.limit !== undefined) q.set('limit', String(params.limit));
    return fetchJson<{ total: number; offset: number; limit: number; items: PatchItem[] }>(`/dataset/patches?${q.toString()}`);
  },
  patchImageUrl: (imageId: number, stain = 'raw') => `${API_BASE}/patches/${imageId}/image?stain=${encodeURIComponent(stain)}`,
  slides: (center?: number) => fetchJson<{ slides: SlideSummary[] }>(center !== undefined ? `/slides?center=${center}` : '/slides'),
  slideViewer: (slideId: string, backbone = 'phikon') =>
    fetchJson<SlideViewerData>(`/slides/${encodeURIComponent(slideId)}/viewer?backbone=${encodeURIComponent(backbone)}`),
  experimentsSummary: () => fetchJson<any>('/experiments/summary'),
  ablations: () => fetchJson<{ metadata: any; results: AblationRow[]; significance: any[] }>('/experiments/ablations'),
  loco: () => fetchJson<{ metadata: any; results: LocoRow[] }>('/experiments/loco'),
  fewShot: () => fetchJson<{ metadata: any; curves: FewShotCurve[]; patch_level_curves?: any[] }>('/experiments/few-shot'),
  mil: () => fetchJson<{ metadata: any; summary: any[] }>('/experiments/mil'),
  errors: () => fetchJson<{ metadata: any; diagnostics: Record<string, any> }>('/experiments/errors'),
  reproducibility: () => fetchJson<any>('/docs/reproducibility'),
  inferPatch: (body: { image_id: number; backbone: string; strategy_id: string; stain_mode: string }) =>
    fetchJson<any>('/inference/patch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  comparePatch: (body: { image_id: number; stain_mode: string }) =>
    fetchJson<any>('/inference/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  inferUpload: (file: File, backbone: string, strategy_id: string, stain_mode: string) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('backbone', backbone);
    fd.append('strategy_id', strategy_id);
    fd.append('stain_mode', stain_mode);
    return fetchJson<any>('/inference/upload', { method: 'POST', body: fd });
  },
  preprocessingCompare: (imageId: number, augSeed = 42) =>
    fetchJson<any>(`/preprocessing/compare/${imageId}?aug_seed=${augSeed}`),
  experimentConfigs: () => fetchJson<{ configs: any[] }>('/experiments/configs'),
  runExperiment: (body: {
    name?: string;
    backbone: string;
    head: string;
    stain_strategy: string;
    use_stain_aug: boolean;
    split_mode: string;
    target_center: number;
    few_shot_k: number | null;
    seed: number;
    C?: number;
    bottleneck_dim?: number;
    epochs?: number;
  }) =>
    fetchJson<{ exp_id: string; status: string; message: string }>('/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  experimentJobs: () => fetchJson<{ jobs: any[] }>('/experiments/jobs'),
  experimentJob: (expId: string) => fetchJson<any>(`/experiments/jobs/${encodeURIComponent(expId)}`),
  predictionHistory: () => fetchJson<{ history: any[] }>('/predictions/history'),
  insightsSummary: () => fetchJson<any>('/insights/summary'),
};

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtNum(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return v.toFixed(digits);
}

export const STRATEGY_LABELS: Record<string, string> = {
  raw_linear: 'Raw + Linear Probe',
  macenko_linear: 'Macenko + Linear',
  reinhard_linear: 'Reinhard + Linear',
  stain_aug_linear: 'Stain Aug + Linear',
  raw_adapter: 'Raw + Adapter',
  stain_aug_adapter: 'Stain Aug + Adapter',
};

export const BACKBONE_COLORS: Record<string, string> = {
  phikon: '#e4794f',
  densenet121_imagenet: '#dfbe78',
  resnet50_imagenet: '#a4b876',
  uni: '#d14964',
  conch: '#e39676',
};
