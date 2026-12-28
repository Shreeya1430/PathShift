import {Trace} from '../components/Atlas'
import { useState } from 'react';

const STAGES = [
  {
    id: 'dataset',
    step: '01',
    title: 'Patch data',
    subtitle: '5 Centres · Patient-Grouped',
    color: '#9aa86b',
    summary:
      'Multi-centre sentinel lymph-node patches (96×96 px, centre 32×32 px binary tumour label) paired with exact WSI (x_coord, y_coord), slide, node, patient, and centre metadata. Mirror pilot assigns Centres 0, 3, 4 → Train and ID validation, Centre 1 → OOD Val, Centre 2 → OOD Test.',
    details: [
      'ID validation may share training slides. Held-out centres must be patient-disjoint.',
      'Full corpus contains 455,954 patches across 50 annotated WSIs (CC0 1.0 license).',
      'Local cohort downloads verified real patches across all 5 centres via HuggingFace datasets-server.',
    ],
    formula: 'G_train ∩ G_eval = ∅   where G = {(center, patient, slide)}',
  },
  {
    id: 'stain',
    step: '02',
    title: 'Stain Strategy',
    subtitle: 'Norm vs. Augmentation',
    color: '#c83e58',
    summary:
      'Every raw patch branches into four controlled chromatic pipelines: unadapted raw RGB, Macenko SVD optical-density normalisation, Reinhard CIE L*a*b* statistical transfer, and stochastic H&E stain-concentration + matrix augmentation.',
    details: [
      'Target stain vectors for Macenko & Reinhard are fitted on training patches separately for each fold.',
      'Macenko decomposes OD = −log(I / I₀) via top-2 covariance eigenvectors to separate Hematoxylin and Eosin.',
      'Stain augmentation perturbs H/E concentrations independently (σ_scale=0.28) plus slight matrix & gamma jitter.',
    ],
    formula: 'OD = -log(I / 240) ≈ H·c_H + E·c_E',
  },
  {
    id: 'backbone',
    step: '03',
    title: 'Foundation Encoder',
    subtitle: 'Frozen Feature Extraction',
    color: '#8c6a2c',
    summary:
      'Images pass through frozen pretrained backbones and embeddings are cached to compressed `.npz` archives so every downstream ablation and seed shares identical feature representations.',
    details: [
      'UNI (MahmoodLab, ViT-L/16, 1024-d) & CONCH (ViT-B/16, 512-d) implemented via official loaders (gated HF_TOKEN required).',
      'Phikon (Owkin, ViT-B/16 iBOT, 768-d CLS token) runs openly as a supplementary pathology foundation model.',
      'ResNet-50 (2048-d) & DenseNet-121 (1024-d) serve as ImageNet-1K comparison baselines.',
    ],
    formula: 'h_i = f_θ(T(x_i)) ∈ ℝ^D   (θ frozen)',
  },
  {
    id: 'head',
    step: '04',
    title: 'Linear Probe / Adapter',
    subtitle: 'Patch-Level Adaptation',
    color: '#9e4b36',
    summary:
      'Three lightweight classification architectures operate on standardised frozen features: L2-regularised Linear Probe, Residual Bottleneck Adapter (LN → down → GELU → up + residual scale), and stain-augmented variants of both.',
    details: [
      'Feature mean/std standardisation is always fitted on training split indices only.',
      'Residual adapter up-projection is zero-initialised so adaptation starts cleanly from the identity embedding.',
      'Positive class weighting handles any mild class imbalance inside few-shot subsets.',
    ],
    formula: "h' = LN(h + α · W_up(GELU(W_down(LN(h)))))",
  },
  {
    id: 'mil',
    step: '05',
    title: 'Gated Attention-MIL',
    subtitle: 'Slide-Level Pooling',
    color: '#3c5a3e',
    summary:
      'To bridge patch embeddings to slide-level tumour detection without leaking patch boundaries across splits, we train Gated Attention-MIL (Ilse et al., ICML 2018) over per-slide patch bags.',
    details: [
      'Produces both a slide-level metastasis probability AND normalised per-patch attention weights a_k summing to 1.',
      'Slide labels come from stages.csv. ITC counts as positive. Patch loss is disabled.',
      'Binary slide evaluation requires both training classes. The pilot lacks negative slides.',
    ],
    formula: 'a_k = softmax_k(wᵀ (tanh(V h_k) ⊙ σ(U h_k)))   z = Σ a_k h_k',
  },
  {
    id: 'eval',
    step: '06',
    title: 'Evaluation & Stats',
    subtitle: 'LOCO · Few-Shot · 3 Seeds',
    color: '#2d2724',
    summary:
      'The saved patch comparisons use seeds 42, 123 and 2024. Results include accuracy, AUROC, F1 and worst-centre accuracy.',
    details: [
      'Patch budgets use 1, 2, 4, 8, 16 or 32 patches per class. Slide budgets are blocked because there are no negative slides in the pilot.',
      'Paired t-tests compare each stain/adapter intervention against Raw + Linear across the 5 held-out centres.',
      'Every JSON/CSV result artifact logs the exact CLI command, seed list, timestamp, and skipped gated models.',
    ],
    formula: 'Worst-Centre Acc = min_{c ∈ {0..4}} Acc(M_¬c → c)',
  },
];

export function MethodologyPage() {
  const [active, setActive] = useState(STAGES[0].id);
  const stage = STAGES.find((s) => s.id === active) || STAGES[0];

  return (
    <div className="page-shell">
      <div className="page-header">
        <div className="container">
          <div className="eyebrow">System &amp; Experimental Architecture</div>
          <h1 className="page-title">From patch to prediction</h1>
          <p className="page-lead">
            Select any stage below to inspect the exact mathematical formulation, leakage barrier, and implementation
            details behind the computational pathology workflow.
          </p>
        </div>
      </div>

      <div className="container"><Trace/></div><section className="section-block">
        <div className="container">
          {/* Interactive horizontal pipeline selector */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
              gap: '0.6rem',
              marginBottom: '2.5rem',
            }}
          >
            {STAGES.map((s) => {
              const selected = s.id === active;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => setActive(s.id)}
                  style={{
                    textAlign: 'left',
                    padding: '1.1rem 1rem',
                    background: selected ? 'var(--bg-elevated)' : 'var(--bg-graphite)',
                    border: `1px solid ${selected ? s.color : 'var(--line-hairline)'}`,
                    borderRadius: 'var(--radius-xs)',
                    cursor: 'pointer',
                    transition: 'border-color 0.2s ease, background 0.2s ease',
                  }}
                >
                  <div className="mono" style={{ fontSize: '0.78rem', color: s.color, letterSpacing: '0.14em' }}>
                    {s.step}
                  </div>
                  <div className="serif" style={{ fontSize: '1.28rem', color: 'var(--ink-primary)', margin: '0.35rem 0 0.2rem' }}>
                    {s.title}
                  </div>
                  <div className="mono" style={{ fontSize: '0.61rem', color: 'var(--ink-muted)' }}>
                    {s.subtitle}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Selected stage deep dive */}
          <div className="panel" style={{ borderColor: stage.color }}>
            <div className="grid-2" style={{ gap: '2rem', alignItems: 'start' }}>
              <div>
                <div className="mono" style={{ fontSize: '0.68rem', color: stage.color, letterSpacing: '0.16em' }}>
                  STAGE {stage.step} — {stage.subtitle.toUpperCase()}
                </div>
                <h2 className="serif" style={{ fontSize: '2.5rem', lineHeight: 1.06, margin: '0.5rem 0 1rem' }}>
                  {stage.title}
                </h2>
                <p style={{ color: 'var(--ink-bone)', fontSize: '0.96rem', lineHeight: 1.72, margin: '0 0 1.4rem' }}>
                  {stage.summary}
                </p>
                <div
                  className="mono"
                  style={{
                    padding: '0.95rem 1.1rem',
                    background: 'var(--bg-obsidian)',
                    border: '1px solid var(--line-hairline)',
                    borderRadius: 'var(--radius-xs)',
                    fontSize: '0.8rem',
                    color: stage.color,
                    overflowX: 'auto',
                  }}
                >
                  {stage.formula}
                </div>
              </div>

              <div>
                <div className="mono" style={{ fontSize: '0.65rem', letterSpacing: '0.14em', color: 'var(--ink-muted)', marginBottom: '0.9rem' }}>
                  IMPLEMENTATION NOTES
                </div>
                <ul style={{ margin: 0, paddingLeft: '1.15rem', color: 'var(--ink-muted)', lineHeight: 1.85, fontSize: '0.9rem' }}>
                  {stage.details.map((d) => (
                    <li key={d}>{d}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
