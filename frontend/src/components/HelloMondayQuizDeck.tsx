import { useEffect, useState } from 'react';
import { motion, useMotionValue, useTransform } from 'framer-motion';
import { Check, RotateCcw, X } from 'lucide-react';
import { api, fmtPct, PatchItem } from '../lib/api';

interface ScoreEntry {
  patch: PatchItem;
  userGuess: 0 | 1;
  phikonPred: 0 | 1 | null;
  phikonProb: number | null;
}

/**
 * Hello Monday-inspired playful, tactile draggable card deck:
 * "Can Your Eye Beat Phikon?"
 * Uses 6 REAL unseen Centre 2 WILDS patches and scores every flick live
 * against Phikon's genuine backend PyTorch prediction (POST /api/inference/patch).
 */
export function HelloMondayQuizDeck() {
  const [deck, setDeck] = useState<PatchItem[]>([]);
  const [index, setIndex] = useState(0);
  const [history, setHistory] = useState<ScoreEntry[]>([]);
  const [busy, setBusy] = useState(false);

  const loadDeck = () => {
    setIndex(0);
    setHistory([]);
    const offset = Math.floor(Math.random() * 10);
    Promise.all([
      api.patches({ center: 2, label: 1, limit: 3, offset }),
      api.patches({ center: 2, label: 0, limit: 3, offset }),
    ])
      .then(([pos, neg]) => {
        // Interleave tumour and normal patches cleanly
        const mixed: PatchItem[] = [];
        for (let i = 0; i < 3; i++) {
          if (pos.items[i]) mixed.push(pos.items[i]);
          if (neg.items[i]) mixed.push(neg.items[i]);
        }
        setDeck(mixed);
      })
      .catch(() => {});
  };

  useEffect(() => {
    loadDeck();
  }, []);

  const current = deck[index];
  const dragX = useMotionValue(0);
  const rotate = useTransform(dragX, [-180, 180], [-14, 14]);
  const rightGlow = useTransform(dragX, [20, 110], [0, 1]);
  const leftGlow = useTransform(dragX, [-110, -20], [1, 0]);

  const submitGuess = async (guess: 0 | 1) => {
    if (!current || busy) return;
    setBusy(true);
    let phikonProb: number | null = null;
    let phikonPred: 0 | 1 | null = null;
    try {
      const res = await api.inferPatch({
        image_id: current.image_id,
        backbone: 'phikon',
        strategy_id: 'raw_linear',
        stain_mode: 'raw',
      });
      phikonProb = res?.tumor_probability ?? null;
      phikonPred = res?.prediction === 'tumor' ? 1 : res?.prediction === 'non-tumor' ? 0 : null;
    } catch {
      /* leave null if backend momentarily busy */
    }
    setHistory((prev) => [...prev, { patch: current, userGuess: guess, phikonPred, phikonProb }]);
    setIndex((i) => i + 1);
    dragX.set(0);
    setBusy(false);
  };

  const userScore = history.filter((h) => h.userGuess === h.patch.label).length;
  const aiScore = history.filter((h) => h.phikonPred === h.patch.label).length;
  const done = deck.length > 0 && index >= deck.length;

  return (
    <div className="df-split" style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)', gap: '2rem', alignItems: 'center' }}>
      {/* Left: Draggable Specimen Card */}
      <div style={{ minWidth: 0, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1.1rem' }}>
        <div style={{ position: 'relative', width: '270px', height: '310px' }}>
          {deck.length === 0 && (
            <div style={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', border: '1px solid rgba(247,241,232,0.2)', color: '#c9beb0', fontSize: '0.84rem' }}>
              Dealing Centre 2 patches&hellip;
            </div>
          )}

          {!done && deck[index + 1] && (
            <div
              aria-hidden="true"
              style={{
                position: 'absolute',
                inset: '10px -8px -8px 8px',
                background: '#241f1c',
                border: '1px solid rgba(247,241,232,0.14)',
                transform: 'rotate(2.2deg)',
              }}
            />
          )}

          {!done && current && (
            <motion.div
              key={current.image_id}
              data-cursor="DRAG"
              drag="x"
              dragConstraints={{ left: 0, right: 0 }}
              dragElastic={0.85}
              onDragEnd={(_, info) => {
                if (info.offset.x > 85) void submitGuess(1);
                else if (info.offset.x < -85) void submitGuess(0);
              }}
              style={{
                position: 'relative',
                width: '100%',
                height: '100%',
                x: dragX,
                rotate,
                background: '#2a2420',
                border: '1px solid rgba(247,241,232,0.34)',
                padding: '10px',
                cursor: 'grab',
                boxShadow: '0 24px 54px rgba(0,0,0,0.38)',
                touchAction: 'none',
              }}
            >
              <img
                src={api.patchImageUrl(current.image_id, 'raw')}
                alt={`Unseen Centre 2 tissue patch #${current.image_id}`}
                draggable={false}
                style={{ width: '100%', height: '240px', objectFit: 'cover', display: 'block' }}
              />
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '10px', fontFamily: 'var(--font-mono)', fontSize: '0.62rem', color: '#c9beb0' }}>
                <span>CENTRE 2 &middot; #{current.image_id}</span>
                <span style={{ color: '#dfbe78' }}>CARD {index + 1} / {deck.length}</span>
              </div>

              {/* Playful swipe stamps */}
              <motion.span
                style={{
                  position: 'absolute',
                  top: '20px',
                  left: '18px',
                  opacity: rightGlow,
                  padding: '0.28rem 0.65rem',
                  border: '2px solid #e4794f',
                  background: 'rgba(28,23,20,0.85)',
                  color: '#e4794f',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.68rem',
                  fontWeight: 700,
                  transform: 'rotate(-8deg)',
                  pointerEvents: 'none',
                }}
              >
                TUMOUR &rarr;
              </motion.span>
              <motion.span
                style={{
                  position: 'absolute',
                  top: '20px',
                  right: '18px',
                  opacity: leftGlow,
                  padding: '0.28rem 0.65rem',
                  border: '2px solid #a4b876',
                  background: 'rgba(28,23,20,0.85)',
                  color: '#a4b876',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.68rem',
                  fontWeight: 700,
                  transform: 'rotate(8deg)',
                  pointerEvents: 'none',
                }}
              >
                &larr; NORMAL
              </motion.span>
            </motion.div>
          )}

          {done && (
            <motion.div
              initial={{ opacity: 0, scale: 0.92 }}
              animate={{ opacity: 1, scale: 1 }}
              style={{
                height: '100%',
                background: 'rgba(22,18,16,0.88)',
                border: '1px solid #dfbe78',
                padding: '1.6rem',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                textAlign: 'center',
                gap: '0.8rem',
              }}
            >
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.62rem', letterSpacing: '0.16em', color: '#dfbe78' }}>
                FINAL SCORE (OOD C2)
              </div>
              <div style={{ fontFamily: 'var(--font-heading)', fontSize: '2.8rem', color: '#f7f1e8', lineHeight: 1 }}>
                {userScore} <span style={{ color: '#9e9284', fontSize: '1.4rem' }}>vs</span> <span style={{ color: '#e4794f' }}>{aiScore}</span>
              </div>
              <div style={{ fontSize: '0.8rem', color: '#c9beb0' }}>
                You vs. Phikon (out of {deck.length} real unseen patches)
              </div>
              <button
                type="button"
                onClick={loadDeck}
                style={{
                  marginTop: '0.5rem',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '0.45rem',
                  padding: '0.52rem 1.15rem',
                  borderRadius: '999px',
                  border: '1px solid #e4794f',
                  background: '#e4794f',
                  color: '#1c1714',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                <RotateCcw size={13} /> Deal New Deck
              </button>
            </motion.div>
          )}
        </div>

        {/* Tactile Sort Buttons (accessible alongside drag/flick) */}
        {!done && current && (
          <div style={{ display: 'flex', gap: '0.8rem' }}>
            <button
              type="button"
              disabled={busy}
              onClick={() => void submitGuess(0)}
              style={{
                padding: '0.52rem 1.15rem',
                borderRadius: '999px',
                border: '1px solid #a4b876',
                background: 'rgba(164,184,118,0.14)',
                color: '#a4b876',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.68rem',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              &larr; NORMAL
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void submitGuess(1)}
              style={{
                padding: '0.52rem 1.15rem',
                borderRadius: '999px',
                border: '1px solid #e4794f',
                background: 'rgba(228,121,79,0.16)',
                color: '#e4794f',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.68rem',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              TUMOUR &rarr;
            </button>
          </div>
        )}
      </div>

      {/* Right: Live Scoreboard & Card-by-Card Reveal */}
      <div style={{ minWidth: 0, display: 'grid', gap: '1rem' }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.9rem' }}>
          <div style={{ padding: '1rem 1.15rem', background: 'rgba(22,18,16,0.68)', borderTop: '2px solid #dfbe78' }}>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.6rem', letterSpacing: '0.14em', color: '#c9beb0' }}>YOUR EYE</div>
            <div style={{ fontFamily: 'var(--font-heading)', fontSize: '2.5rem', color: '#dfbe78', lineHeight: 1.05 }}>
              {userScore} / {history.length}
            </div>
          </div>
          <div style={{ padding: '1rem 1.15rem', background: 'rgba(22,18,16,0.68)', borderTop: '2px solid #e4794f' }}>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.6rem', letterSpacing: '0.14em', color: '#c9beb0' }}>PHIKON (LIVE)</div>
            <div style={{ fontFamily: 'var(--font-heading)', fontSize: '2.5rem', color: '#e4794f', lineHeight: 1.05 }}>
              {aiScore} / {history.length}
            </div>
          </div>
        </div>

        <div style={{ display: 'grid', gap: '0.45rem', minHeight: '150px', alignContent: 'start' }}>
          {history.length === 0 ? (
            <div style={{ fontSize: '0.84rem', color: '#c9beb0', lineHeight: 1.6, paddingTop: '0.4rem' }}>
              Drag the card left (<strong style={{ color: '#a4b876' }}>Normal</strong>) or right (<strong style={{ color: '#e4794f' }}>Tumour</strong>). Each swipe executes live PyTorch inference on the unseen Centre 2 patch to compare your judgement against Phikon.
            </div>
          ) : (
            history.map((h) => {
              const youOk = h.userGuess === h.patch.label;
              const aiOk = h.phikonPred === h.patch.label;
              return (
                <div
                  key={h.patch.image_id}
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    padding: '0.48rem 0.72rem',
                    background: 'rgba(22,18,16,0.62)',
                    borderBottom: '1px solid rgba(247,241,232,0.12)',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.64rem',
                    color: '#e5dccf',
                  }}
                >
                  <span>#{h.patch.image_id} ({h.patch.label === 1 ? 'POS' : 'NEG'})</span>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.75rem' }}>
                    <span style={{ color: youOk ? '#a4b876' : '#d14964', display: 'inline-flex', alignItems: 'center', gap: '0.2rem' }}>
                      YOU {youOk ? <Check size={12} /> : <X size={12} />}
                    </span>
                    <span style={{ color: aiOk ? '#e4794f' : '#d14964' }}>
                      AI {fmtPct(h.phikonProb, 0)} {aiOk ? '✓' : '✗'}
                    </span>
                  </span>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
