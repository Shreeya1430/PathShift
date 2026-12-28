import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

interface Layer {
  id: string;
  index: string;
  title: string;
  spec: string;
  desc: string;
  color: string;
  yOffset: number;
}

const LAYERS: Layer[] = [
  {
    id: 'input',
    index: '01',
    title: 'WILDS Patch Stack',
    spec: '96 × 96 × 3 px · 5 Centres',
    desc: 'Sentinel lymph-node PNG tiles grouped strictly by patient and slide so zero tissue leaks across train/test splits.',
    color: '#a4b876',
    yOffset: 0,
  },
  {
    id: 'stain',
    index: '02',
    title: 'Stain Transform Layer',
    spec: 'Raw · Macenko · Reinhard · Aug',
    desc: 'Each fold uses training patches to fit stain normalizers. H&E augmentation varies stain concentration during training.',
    color: '#dfbe78',
    yOffset: 1,
  },
  {
    id: 'encoder',
    index: '03',
    title: 'Frozen Foundation Encoder',
    spec: 'Phikon 768-D · ResNet 2048-D',
    desc: 'Pretrained ViT-B/16 iBOT and ImageNet CNNs extract cached .npz embeddings reused identically across all seeds and ablations.',
    color: '#e4794f',
    yOffset: 2,
  },
  {
    id: 'head',
    index: '04',
    title: 'Adapter / Attention-MIL',
    spec: 'Zero-Init Residual · Gated Bag',
    desc: 'Lightweight bottleneck adapters tune patch representations; gated Attention-MIL aggregates patch bags when both slide classes are available.',
    color: '#d14964',
    yOffset: 3,
  },
  {
    id: 'eval',
    index: '05',
    title: 'OOD & LOCO Verdict',
    spec: '3 Seeds · Acc · AUROC · ECE',
    desc: 'Reports worst-centre accuracy, centre gap, paired significance tests, and calibrated tumour probabilities on unseen hospitals.',
    color: '#f7f1e8',
    yOffset: 4,
  },
];

/**
 * Waaark-inspired playful isometric vector pipeline stack.
 * Hover or click any floating slab to lift it with spring physics and inspect its exact ML role.
 */
export function WaaarkVectorStage() {
  const [active, setActive] = useState(2);
  const current = LAYERS[active];

  return (
    <div className="df-split" style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.05fr) minmax(0, 0.95fr)', gap: '2rem', alignItems: 'center' }}>
      {/* Isometric Floating SVG Stack */}
      <div style={{ minWidth: 0, display: 'flex', justifyContent: 'center' }}>
        <svg viewBox="0 0 420 340" style={{ width: '100%', maxWidth: '430px', height: 'auto', overflow: 'visible' }} role="img" aria-label="Interactive isometric pathology ML pipeline stack">
          {/* Animated vertical signal spine */}
          <motion.line
            x1="210"
            y1="38"
            x2="210"
            y2="308"
            stroke="rgba(247,241,232,0.22)"
            strokeWidth="1.5"
            strokeDasharray="5 5"
          />
          <motion.circle
            r="4.5"
            cx="210"
            fill="#e4794f"
            animate={{ cy: [45, 295, 45] }}
            transition={{ duration: 4.2, repeat: Infinity, ease: 'easeInOut' }}
          />

          {/* Draw bottom-to-top so upper slabs layer accurately */}
          {[...LAYERS].reverse().map((layer) => {
            const idx = layer.yOffset;
            const isAct = active === idx;
            const baseY = 266 - idx * 50;
            const lift = isAct ? -14 : 0;

            return (
              <motion.g
                key={layer.id}
                onMouseEnter={() => setActive(idx)}
                onClick={() => setActive(idx)}
                data-cursor="LAYER"
                animate={{ y: lift }}
                transition={{ type: 'spring', stiffness: 320, damping: 22 }}
                style={{ cursor: 'pointer' }}
              >
                {/* Soft contact shadow on slab below */}
                <polygon
                  points={`210,${baseY + 26} 336,${baseY + 56} 210,${baseY + 86} 84,${baseY + 56}`}
                  fill="rgba(0,0,0,0.24)"
                />
                {/* Isometric diamond slab */}
                <polygon
                  points={`210,${baseY} 332,${baseY + 30} 210,${baseY + 60} 88,${baseY + 30}`}
                  fill={isAct ? layer.color : '#2c2622'}
                  fillOpacity={isAct ? 0.92 : 0.88}
                  stroke={layer.color}
                  strokeWidth={isAct ? 2.2 : 1.25}
                />
                {/* Thickness bevel right */}
                <polygon
                  points={`332,${baseY + 30} 210,${baseY + 60} 210,${baseY + 70} 332,${baseY + 40}`}
                  fill={layer.color}
                  fillOpacity={isAct ? 0.52 : 0.25}
                />
                {/* Thickness bevel left */}
                <polygon
                  points={`88,${baseY + 30} 210,${baseY + 60} 210,${baseY + 70} 88,${baseY + 40}`}
                  fill={layer.color}
                  fillOpacity={isAct ? 0.36 : 0.16}
                />
                {/* Tiny vector node label */}
                <text
                  x="210"
                  y={baseY + 35}
                  textAnchor="middle"
                  fill={isAct ? '#1c1714' : '#f7f1e8'}
                  fontFamily="Consolas, monospace"
                  fontSize="10.5"
                  fontWeight="700"
                  letterSpacing="0.08em"
                >
                  {layer.index} · {layer.title.toUpperCase()}
                </text>
              </motion.g>
            );
          })}
        </svg>
      </div>

      {/* Editorial Layer Readout */}
      <div style={{ minWidth: 0 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '1.25rem' }}>
          {LAYERS.map((l, i) => {
            const act = active === i;
            return (
              <button
                key={l.id}
                type="button"
                onClick={() => setActive(i)}
                style={{
                  padding: '0.32rem 0.68rem',
                  borderRadius: '999px',
                  border: `1px solid ${act ? l.color : 'rgba(247,241,232,0.22)'}`,
                  background: act ? l.color : 'transparent',
                  color: act ? '#1c1714' : '#c9beb0',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.62rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                {l.index}
              </button>
            );
          })}
        </div>

        <AnimatePresence mode="wait">
          <motion.div
            key={current.id}
            initial={{ opacity: 0, x: 14 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: -14 }}
            transition={{ duration: 0.28 }}
            style={{
              padding: '1.55rem',
              background: 'rgba(22,18,16,0.68)',
              borderLeft: `3px solid ${current.color}`,
            }}
          >
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.66rem', letterSpacing: '0.14em', color: current.color, marginBottom: '0.4rem' }}>
              STAGE {current.index} // {current.spec}
            </div>
            <h3 style={{ fontFamily: 'var(--font-heading)', fontSize: '2rem', fontWeight: 400, color: '#f7f1e8', margin: '0 0 0.7rem', lineHeight: 1.05 }}>
              {current.title}
            </h3>
            <p style={{ fontSize: '0.92rem', lineHeight: 1.65, color: '#c9beb0', margin: 0 }}>
              {current.desc}
            </p>
          </motion.div>
        </AnimatePresence>
      </div>
    </div>
  );
}
