import {Optics} from '../components/Optics'
import {useSpecimen} from '../components/Specimen'
import {Pipeline} from '../components/StudyFigures'
import {Findings} from '../components/StudyFigures'
import {useStudy} from '../lib/study'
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

export function ResearchPage(){
 const {study:d}=useStudy(),pin=useSpecimen()
 return <article className="container sheet brief"><span className="kicker">Research brief</span><h1 className="page-title">What travels between hospitals?</h1>
 <div className="reading"/><nav className="actions">{['Question','Design','Findings','Limits','References'].map(h=><a key={h} href={'#'+h}>{h}</a>)}</nav>
 <h3 id="Question">A shift in appearance</h3><p>Stain preparation and image acquisition can alter the colours seen by a classifier. Does a small trainable adapter improve the weakest centre? How much does that answer depend on the number of labelled examples?</p>
 <Optics selected={pin??47644}/><h3 id="Design">Study design</h3><p>The pilot uses 1,200 WILDS patches. We separate two questions. First, how well do frozen features transfer to centre 2 after training on 581 source patches? Second, what happens when each of the five centres takes its turn as the test centre?</p><p>We compare linear and residual heads with and without training augmentation across seeds 42, 123 and 2024. The small-budget study fits fresh linear probes on nested patch sets. The final study requires 1–32 labelled slides of each class and independent bags of tissue.</p>
 {d&&<Pipeline d={d}/>}<section id="Findings">{d&&<Findings d={d}/>}</section>
 <h3 id="Limits">What remains uncertain</h3><p>All sampled slides have annotated tumour cells. Patch results cannot establish whole-slide detection accuracy. Centre conflates staining, scanner and case mix. Pilot splits match official metadata. Full evaluation, independent baseline reproductions, UNI and CONCH are pending.</p>
 <h3 id="References">Selected references</h3>{ANCHOR_PAPERS.slice(0,5).map(r=><details key={r.name}><summary>{r.name}</summary><p>{r.method} {r.limitation}</p><a href={r.url}>Read source ↗</a></details>)}</article>
}
