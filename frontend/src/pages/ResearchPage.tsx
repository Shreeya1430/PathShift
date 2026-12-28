import { useEffect, useState } from 'react';
import { Pipeline } from '../components/StudyFigures';
import { ContextBridge } from '../components/ContextBridge';
import { useStudy } from '../lib/study';

const SECTIONS = ['Question', 'Design', 'Limits', 'References'] as const;

const ANCHOR_PAPERS = [
  {
    name: 'UNI (Chen et al., Nature Medicine 2024)',
    url: 'https://www.nature.com/articles/s41591-024-02857-3',
    method: 'Self-supervised ViT-L/16 trained on 100M+ pathology patches.',
    limitation: 'Site shift with few labels is not the focus.',
  },
  {
    name: 'CONCH (Lu et al., Nature Medicine 2024)',
    url: 'https://www.nature.com/articles/s41591-024-02856-4',
    method: 'Image–text pretraining enabling zero-shot computational pathology tasks.',
    limitation: 'Stain robustness is not systematically analysed.',
  },
  {
    name: 'CAMELYON17 (Bandi et al., IEEE TMI 2019)',
    url: 'https://camelyon17.grand-challenge.org/',
    method: 'Lymph-node metastasis whole-slide benchmark from five medical centres.',
    limitation: 'Original challenge methods predate pathology foundation models.',
  },
  {
    name: 'WILDS (Koh et al., ICML 2021)',
    url: 'https://wilds.stanford.edu/',
    method: 'Official OOD patch-level split (455,954 patches) & DenseNet-121 ERM baseline.',
    limitation: 'Focuses on training CNNs from scratch with 302k labels, not few-shot FM adaptation.',
  },
  {
    name: 'Phikon (Filiot et al., Owkin 2023)',
    url: 'https://huggingface.co/owkin/phikon',
    method: 'Open-access ViT-B/16 iBOT SSL pathology foundation model (40M+ patches).',
    limitation: 'Few-shot cross-centre stain strategy comparisons remain uncharacterised.',
  },
  {
    name: 'ABMIL (Ilse et al., ICML 2018)',
    url: '',
    method: 'Gated Attention-based Multiple Instance Learning over patch bags.',
    limitation: 'Originally evaluated on raw CNN features rather than domain-adapted foundation models.',
  },
  {
    name: 'Macenko Stain Norm (Macenko et al., ISBI 2009)',
    url: '',
    method: 'SVD optical-density decomposition of H&E stain vectors.',
    limitation: 'Rigid target matching can degrade strong pretrained ViT representations under heavy shift.',
  },
  {
    name: 'H&E Stain Augmentation (Tellez et al., TMI 2019)',
    url: '',
    method: 'Optical-density concentration & chromatic matrix augmentation.',
    limitation: 'Studied mainly on supervised CNNs rather than frozen foundation-model features.',
  },
];

export function ResearchPage() {
  const { study: d } = useStudy();
  const [activeSection, setActiveSection] = useState<string>('Question');

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.find((e) => e.isIntersecting);
        if (visible?.target.id) setActiveSection(visible.target.id);
      },
      { rootMargin: '-28% 0px -55% 0px' }
    );
    SECTIONS.forEach((id) => {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, []);

  return (
    <article className="container sheet brief">
      <span className="kicker">Research brief</span>
      <h1 className="page-title">
        What travels between <em>hospitals?</em>
      </h1>
      <div className="reading" />

      <nav className="actions" aria-label="Research brief sections">
        {SECTIONS.map((h) => (
          <a key={h} href={`#${h}`} className={activeSection === h ? 'is-active' : ''}>
            {h}
          </a>
        ))}
      </nav>

      <blockquote className="pull-quote">
        When the tissue stays the same and the laboratory changes, which parts of a foundation model remain trustworthy?
      </blockquote>

      <h3 id="Question">A shift in appearance</h3>
      <p>
        Stain preparation and image acquisition alter the colours seen by a classifier. We ask whether a small
        trainable adapter lifts the weakest held-out hospital centre, and how quickly performance degrades when only a
        handful of labelled examples are available.
      </p>

      <ContextBridge
        variant="editorial"
        eyebrow="Visual companion"
        title="Compare Macenko, Reinhard, and stain augmentation interactively"
        actions={[
          { to: '/preprocessing', label: 'Open Stain Laboratory', primary: true },
          { to: '/methodology', label: 'Trace the Methodology' },
        ]}
      />

      <h3 id="Design">Study design</h3>
      <p>
        The local pilot uses 1,200 WILDS-Camelyon17 patches matched to official metadata. We separate two questions:
        first, transfer from 581 source patches to unseen Centre 2; second, leave-one-centre-out evaluation across all
        five hospitals with fold-specific stain references.
      </p>
      <p>
        We compare linear probes and zero-initialised residual adapters with and without stain augmentation across
        seeds 42, 123, and 2024. Small-budget curves are reported separately under <strong>Protocol A</strong> (fixed
        split, 581 source patches → Centre 2, 54 runs) and <strong>Protocol B</strong> (five-centre LOCO, 960
        candidate patches per fold across C0–C4, 270 runs / 64,800 predictions).
      </p>

      {d && <Pipeline d={d} />}

      <h3 id="Limits">What remains uncertain</h3>
      <p>
        All 50 sampled pilot slides carry annotated tumour cells (0 negative slides), so binary whole-slide evaluation
        awaits balanced positive and negative whole slides. Hospital centre conflates staining, scanner optics, and
        case mix. Local CONCH pilot metrics are verified; full 455,954-patch evaluation and UNI extraction remain open.
      </p>

      <ContextBridge
        eyebrow="From hypothesis to evidence"
        title="Explore verified cross-centre findings or dive into raw specimens"
        actions={[
          { to: '/insights', label: 'Open Findings', primary: true },
          { to: '/dataset', label: 'Dataset Explorer' },
          { to: '/viewer', label: 'Slide Viewer' },
        ]}
      />

      <h3 id="References">Selected references</h3>
      {ANCHOR_PAPERS.map((r) => (
        <details key={r.name}>
          <summary>{r.name}</summary>
          <p>{r.method} {r.limitation}</p>
          {r.url && <a href={r.url} target="_blank" rel="noreferrer">Read source ↗</a>}
        </details>
      ))}
    </article>
  );
}
