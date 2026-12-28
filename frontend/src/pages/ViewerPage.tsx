import {useSpecimen,Follow} from '../components/Specimen'
import {ContextBridge} from '../components/ContextBridge'
import {AmbientField} from '../components/AmbientField'
import {useStudy,photo} from '../lib/study'
import {InspectLinks} from '../components/Workbench'
import { useEffect, useMemo, useState } from 'react';
import { ZoomIn, ZoomOut, RotateCcw } from 'lucide-react';
import { api, fmtPct, SlideSummary, SlideViewerData } from '../lib/api';

type OverlayMode = 'none' | 'attention' | 'pred_prob' | 'ground_truth';

export function ViewerPage() {
  const pin=useSpecimen(),{study}=useStudy(),[lens,magnify]=useState(2),[marks,mark]=useState<number[]>([])
  const [slides, setSlides] = useState<SlideSummary[]>([]);
  const [selectedSlideId, setSelectedSlideId] = useState<string>('');
  const [backbone, setBackbone] = useState<string>('phikon');
  const [viewer, setViewer] = useState<SlideViewerData | null>(null);
  const [stain, setStain] = useState<'raw' | 'macenko' | 'reinhard'>('raw');
  const [overlay, setOverlay] = useState<OverlayMode>('pred_prob');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [hoveredPatch, setHoveredPatch] = useState<SlideViewerData['patches'][0] | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .slides()
      .then((res) => {
        setSlides(res.slides);
        if (pin===null&&res.slides.length > 0) setSelectedSlideId(res.slides[0].slide_id);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!selectedSlideId) return;
    let current=true;
    setViewer(null);setError(null);setLoading(true);
    setHoveredPatch(null);
    api
      .slideViewer(selectedSlideId, backbone)
      .then((d) => {
        if(!current)return;setViewer(d);
        setZoom(1);
        setPan({ x: 0, y: 0 });
      })
      .catch((e) => setError(e.message))
      .finally(() => current&&setLoading(false));
    return ()=>{current=false};
  }, [selectedSlideId, backbone]);

  useEffect(()=>{if(pin===null||!study||!slides.length)return
   const p=study.patches.find(x=>x.image_id===pin),s=slides.find(x=>x.patient===p?.patient&&x.node===p.node)
   if(s)setSelectedSlideId(s.slide_id)
   else setError('The followed patch has no matching slide in this collection.')
  },[pin,study,slides])
  useEffect(()=>{if(viewer&&pin!==null)setHoveredPatch(viewer.patches.find(x=>x.image_id===pin)??null)},[pin,viewer])
  // Project genuine WSI (x_coord, y_coord) coordinates cleanly onto a 920×560 stage
  const stageW = 920;
  const stageH = 540;
  const placed = useMemo(() => {
    if (!viewer || viewer.patches.length === 0) return [];
    const { min_x, max_x, min_y, max_y } = viewer.bounds;
    const spanX = Math.max(max_x - min_x, 1);
    const spanY = Math.max(max_y - min_y, 1);
    const pad = 54;
    return viewer.patches.map((p) => {
      const nx = viewer.patches.length === 1 ? 0.5 : (p.x_coord - min_x) / spanX;
      const ny = viewer.patches.length === 1 ? 0.5 : (p.y_coord - min_y) / spanY;
      return {
        ...p,
        sx: pad + nx * (stageW - pad * 2),
        sy: pad + ny * (stageH - pad * 2),
      };
    });
  }, [viewer]);

  const tileSize = viewer ? Math.max(28, Math.min(68, 340 / Math.sqrt(Math.max(viewer.patches.length, 4)))) : 44;

  const overlayColor = (p: SlideViewerData['patches'][0]): string => {
    if (overlay === 'attention') {
      if (p.attention_weight == null) return 'transparent';
      const a = Math.min(1, Math.max(0, p.attention_norm));
      return `rgba(125, 29, 52, ${0.10 + a * 0.72})`;
    }
    if (overlay === 'pred_prob') {
      if (p.pred_prob == null) return 'transparent';
      const v = p.pred_prob;
      return v >= 0.5 ? `rgba(125, 29, 52, ${0.22 + v * 0.58})` : `rgba(90, 82, 76, ${0.15 + (1 - v) * 0.25})`;
    }
    if (overlay === 'ground_truth') {
      return p.ground_truth === 1 ? 'rgba(125, 29, 52, 0.58)' : 'rgba(60, 90, 62, 0.30)';
    }
    return 'transparent';
  };

  return (
    <div className="page-shell">
      <div className="page-header ps-shader-section">
        <AmbientField intensity={0.58} />
        <div className="container ps-shader-content">
          <div className="eyebrow">Authentic Slide-Coordinate Visualisation</div>
          <h1 className="page-title">Slide coordinates</h1>
          <p className="page-lead">
            Every tile below is a real WILDS-Camelyon17 patch placed at its recorded whole-slide coordinate
            <span className="mono"> (x_coord, y_coord)</span>. Patch probabilities are averaged over held-out-centre raw linear probes.
            Slide attention requires both positive and negative training slides. This is a sampled patch view.
          </p>
        </div>
      </div>

      <section className="section-block">
        <div className="container">
          {error && <div className="callout-gated" style={{ marginBottom: '1.25rem' }}>{error}</div>}

          {/* Controls */}
          <div className="panel" style={{ marginBottom: '1.25rem', display: 'flex', flexWrap: 'wrap', gap: '1rem', alignItems: 'flex-end', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.85rem', alignItems: 'flex-end' }}>
              <div>
                <label className="field-label" htmlFor="viewer-slide">Slide (Centre · Patient · Node)</label>
                <select
                  id="viewer-slide"
                  className="field-select"
                  style={{ minWidth: '240px' }}
                  value={selectedSlideId}
                  onChange={(e) => setSelectedSlideId(e.target.value)}
                >
                  {slides.map((s) => (
                    <option key={s.slide_id} value={s.slide_id}>
                      C{s.center} · S{s.slide} · P{s.patient} · {s.n_patches} patches ({s.slide_label === 1 ? 'TUMOUR' : 'NEG'})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="viewer-bb">Backbone</label>
                <select id="viewer-bb" className="field-select" value={backbone} onChange={(e) => setBackbone(e.target.value)}>
                  {(viewer?.available_backbones || ['phikon', 'densenet121_imagenet', 'resnet50_imagenet']).map((b) => (
                    <option key={b} value={b}>{b}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="field-label">Overlay Layer</label>
                <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                  {([
                    ['attention', 'Attention MIL'],
                    ['pred_prob', 'Pred P(T)'],
                    ['ground_truth', 'Ground Truth'],
                    ['none', 'Raw Only'],
                  ] as const).map(([m, lbl]) => (
                    <button
                      key={m}
                      disabled={m === 'attention' && viewer?.mil_slide_tumor_prob == null}
                      type="button"
                      className={`btn ${overlay === m ? 'btn-active' : ''}`}
                      style={{ padding: '0.52rem 0.72rem', fontSize: '0.62rem' }}
                      onClick={() => setOverlay(m)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label className="field-label">Stain View</label>
                <div style={{ display: 'flex', gap: '0.35rem' }}>
                  {(['raw', 'macenko', 'reinhard'] as const).map((st) => (
                    <button
                      key={st}
                      type="button"
                      className={`btn ${stain === st ? 'btn-active' : ''}`}
                      style={{ padding: '0.52rem 0.68rem', fontSize: '0.62rem' }}
                      onClick={() => setStain(st)}
                    >
                      {st}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '0.4rem' }}>
              <button type="button" className="btn" style={{ padding: '0.52rem' }} aria-label="Zoom in" onClick={() => setZoom((z) => Math.min(3.5, +(z + 0.35).toFixed(2)))}>
                <ZoomIn size={14} />
              </button>
              <button type="button" className="btn" style={{ padding: '0.52rem' }} aria-label="Zoom out" onClick={() => setZoom((z) => Math.max(0.7, +(z - 0.35).toFixed(2)))}>
                <ZoomOut size={14} />
              </button>
              <button type="button" className="btn" style={{ padding: '0.52rem' }} aria-label="Reset view" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}>
                <RotateCcw size={14} />
              </button>
            </div>
          </div>

          {loading && <div className="loading-bar" style={{ marginBottom: '1rem' }} />}

          <div className="actions"><button onClick={()=>document.fullscreenElement?document.exitFullscreen():document.querySelector('.viewer-grid')?.requestFullscreen()}>Full screen</button>
          <small>Patch map only · raw linear predictions · slide attention unavailable without both classes</small></div>
          <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 300px', gap: '1.25rem' }} className="viewer-grid">
            {/* Interactive Spatial Canvas */}
            <div
              className="panel scopeStage" tabIndex={0} aria-label="Coordinate viewer. Plus or minus zooms, arrows pan, zero resets." onKeyDown={e=>{
               if(e.key==='+'||e.key==='=')setZoom(v=>Math.min(5,v+.25))
               if(e.key==='-')setZoom(v=>Math.max(.5,v-.25))
               if(e.key==='0'){setZoom(1);setPan({x:0,y:0})}
               if(e.key.startsWith('Arrow')){e.preventDefault();setPan(({x,y})=>({x:x+(e.key==='ArrowLeft'?30:e.key==='ArrowRight'?-30:0),y:y+(e.key==='ArrowUp'?30:e.key==='ArrowDown'?-30:0)}))}
              }}
              style={{
                padding: 0,
                overflow: 'hidden',
                background: 'var(--bg-deep)',
                position: 'relative',
                minHeight: '540px',
                cursor: dragging ? 'grabbing' : 'grab',
                userSelect: 'none',
              }}
              onPointerDown={(e) => {e.currentTarget.setPointerCapture(e.pointerId);
                setDragging(true);
                setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
              }}
              onPointerMove={(e) => {
                if (!dragging) return;
                setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
              }}
              onPointerUp={() => setDragging(false)} onLostPointerCapture={()=>setDragging(false)}
              onMouseLeave={() => setDragging(false)}
            >
              <svg className="navigator" aria-label="Patch navigator" viewBox="0 0 920 540">{placed.map(p=><circle key={p.image_id} cx={p.sx} cy={p.sy} r="25" fill="#642538" onMouseDown={e=>e.stopPropagation()} onClick={e=>{setHoveredPatch(p);const b=e.currentTarget.closest('.panel')!.getBoundingClientRect();setPan({x:(.5-p.sx/stageW)*b.width*zoom,y:(.5-p.sy/stageH)*b.height*zoom})}}/>)}</svg>
              <div
                aria-hidden="true"
                style={{
                  position: 'absolute',
                  inset: 0,
                  backgroundImage:
                    'linear-gradient(rgba(213,200,184,0.035) 1px, transparent 1px), linear-gradient(90deg, rgba(213,200,184,0.035) 1px, transparent 1px)',
                  backgroundSize: '46px 46px',
                  pointerEvents: 'none',
                }}
              />

              <div
                style={{
                  position: 'relative',
                  width: '100%',
                  height: '540px',
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                  transformOrigin: 'center center',
                  transition: dragging ? 'none' : 'transform 0.18s ease',
                }}
              >
                {placed.map((p) => {
                  const leftPct = (p.sx / stageW) * 100;
                  const topPct = (p.sy / stageH) * 100;
                  return (
                    <div
                      key={p.image_id}
                      tabIndex={0} role="button" aria-label={'Inspect patch '+p.image_id} onFocus={()=>setHoveredPatch(p)} onClick={()=>setHoveredPatch(p)}
                      onPointerDown={()=>setHoveredPatch(p)} onMouseEnter={() => setHoveredPatch(p)}
                      style={{
                        position: 'absolute',
                        left: `${leftPct}%`,
                        top: `${topPct}%`,
                        width: `${tileSize}px`,
                        height: `${tileSize}px`,
                        transform: 'translate(-50%, -50%)',
                        border:
                          (hoveredPatch?.image_id === p.image_id||marks.includes(p.image_id))
                            ? '2px solid var(--accent-gold)'
                            : overlay === 'attention' && p.attention_norm > 0.7
                            ? '1.5px solid var(--accent-coral)'
                            : '1px solid rgba(213,200,184,0.28)',
                        boxShadow:
                          overlay === 'attention' && p.attention_norm > 0.65
                            ? '0 0 18px rgba(230,155,131,0.42)'
                            : 'none',
                        overflow: 'hidden',
                        background: 'var(--bg-graphite)',
                      }}
                    >
                      <img
                        src={api.patchImageUrl(p.image_id, stain)}
                        alt={`Slide patch ${p.image_id}`}
                        draggable={false}
                        style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                      />
                      {overlay !== 'none' && (
                        <div
                          style={{
                            position: 'absolute',
                            inset: 0,
                            background: overlayColor(p),
                            pointerEvents: 'none',
                          }}
                        />
                      )}
                    </div>
                  );
                })}
              </div>

              <div className="mono" style={{ position: 'absolute', bottom: '12px', left: '14px', fontSize: '0.66rem', color: '#f4efe6', background: 'rgba(23,19,18,0.82)', padding: '0.3rem 0.6rem', borderRadius: '2px' }}>
                DRAG TO PAN · ZOOM {zoom.toFixed(2)}× · OVERLAY: {overlay.toUpperCase()} · STAIN: {stain.toUpperCase()}
              </div>
            </div>

            {/* Slide & Patch Telemetry Inspector */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              {viewer && (
                <div className="panel">
                  <div className="mono" style={{ fontSize: '0.64rem', letterSpacing: '0.14em', color: 'var(--accent-gold)', marginBottom: '0.6rem' }}>
                    SLIDE TELEMETRY (OOC MIL)
                  </div>
                  <div className="serif" style={{ fontSize: '1.6rem', marginBottom: '0.4rem' }}>
                    {viewer.center_name} · Slide {viewer.slide}
                  </div>
                  <div className="mono" style={{ fontSize: '0.67rem', color: 'var(--ink-dim)', marginBottom: '1rem' }}>
                    {viewer.scanner}
                  </div>

                  <div style={{ display: 'grid', gap: '0.55rem', fontSize: '0.8rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--ink-muted)' }}>Ground Truth</span>
                      <span className={`tag ${viewer.slide_label === 1 ? 'tag-rose' : 'tag-sage'}`}>
                        {viewer.slide_label === 1 ? 'TUMOUR CELLS' : 'NEGATIVE'}
                      </span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--ink-muted)' }}>MIL P(Slide Tumour)</span>
                      <span className="mono" style={{ color: 'var(--accent-coral)' }}>
                        {fmtPct(viewer.mil_slide_tumor_prob)}
                      </span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--ink-muted)' }}>Patches (Tumour / Total)</span>
                      <span className="mono">
                        {viewer.n_tumor_patches} / {viewer.n_patches}
                      </span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--ink-muted)' }}>WILDS Split</span>
                      <span className="mono">{viewer.wilds_split}</span>
                    </div>
                  </div>
                </div>
              )}

              <div className="panel" style={{ flex: 1 }}>
                <div className="mono" style={{ fontSize: '0.64rem', letterSpacing: '0.14em', color: 'var(--accent-coral)', marginBottom: '0.7rem' }}>
                  PATCH INSPECTOR (RAW VS {stain.toUpperCase()})
                </div>
                {hoveredPatch ? (
                  <div>
                    <div className="grid-2" style={{ gap: '0.45rem', marginBottom: '0.75rem' }}>
                      <div>
                        <img
                          src={api.patchImageUrl(hoveredPatch.image_id, 'raw')}
                          alt={`Raw ${hoveredPatch.image_id}`}
                          style={{ width: '100%', aspectRatio: '1/1', objectFit: 'cover', border: '1px solid var(--line-strong)', display: 'block' }}
                        />
                        <div className="mono" style={{ fontSize: '0.55rem', color: 'var(--ink-dim)', marginTop: '0.2rem', textAlign: 'center' }}>RAW</div>
                      </div>
                      <div>
                        <img
                          src={api.patchImageUrl(hoveredPatch.image_id, stain)}
                          alt={`Processed ${hoveredPatch.image_id}`}
                          style={{ width: '100%', aspectRatio: '1/1', objectFit: 'cover', border: '1px solid var(--accent-teal)', display: 'block' }}
                        />
                        <div className="mono" style={{ fontSize: '0.55rem', color: 'var(--accent-teal)', marginTop: '0.2rem', textAlign: 'center' }}>{stain.toUpperCase()}</div>
                      </div>
                    </div>
                    <div className="mono" style={{ fontSize: '0.69rem', lineHeight: 1.85, color: 'var(--ink-muted)' }}>
                      <div className="lensView"><img alt="Selected raw tissue" src={photo(hoveredPatch.image_id)} style={{transform:'scale('+lens+')'}}/></div>
 <label>Optical lens · {lens}×<input type="range" min="1" max="5" step=".25" value={lens} onChange={e=>magnify(+e.target.value)}/></label>
 <Follow id={hoveredPatch.image_id}/><button aria-pressed={marks.includes(hoveredPatch.image_id)} onClick={()=>mark(marks.includes(hoveredPatch.image_id)?marks.filter(i=>i!==hoveredPatch.image_id):[...marks,hoveredPatch.image_id])}>Mark for review ({marks.length})</button>
 <InspectLinks id={hoveredPatch.image_id}/><div>Image ID: <strong style={{ color: 'var(--ink-primary)' }}>#{hoveredPatch.image_id}</strong></div>
                      <div>Coords: ({hoveredPatch.x_coord}, {hoveredPatch.y_coord})</div>
                      <div>GT Label: {hoveredPatch.ground_truth === 1 ? 'Tumour (1)' : 'Non-tumour (0)'}</div>
                      <div>Patch P(Tumour): <strong style={{ color: 'var(--accent-coral)' }}>{fmtPct(hoveredPatch.pred_prob)}</strong></div>
                      <div>Attention aₖ: <strong style={{ color: 'var(--accent-gold)' }}>{hoveredPatch.attention_weight?.toFixed(4) ?? '—'}</strong></div>
                    </div>
                  </div>
                ) : (
                  <div style={{ fontSize: '0.84rem', color: 'var(--ink-dim)' }}>
                    Hover any tissue tile in the spatial mosaic to inspect its exact coordinates, tumour probability, and
                    Attention-MIL weight.
                  </div>
                )}
              </div>

              <div className="panel-subtle">
                <div className="mono" style={{ fontSize: '0.61rem', letterSpacing: '0.12em', color: 'var(--ink-muted)', marginBottom: '0.5rem' }}>
                  HEATMAP LEGEND
                </div>
                <div style={{ height: '8px', background: 'linear-gradient(90deg, #2b2320, #d4af6a, #e07a52, #c83e58)', marginBottom: '0.35rem' }} />
                <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.59rem', color: 'var(--ink-dim)' }}>
                  <span>LOW WEIGHT</span>
                  <span>HIGH TUMOUR / ATTENTION</span>
                </div>
              </div>
            </div>
          </div>

          <ContextBridge
            eyebrow={hoveredPatch ? `Active tile #${hoveredPatch.image_id}` : 'From slide coordinates to analysis'}
            title="Test stain shifts or inspect live classifier predictions"
            description="Keep this sampled region in focus as you move into optical stain comparisons or the frozen-encoder workbench."
            actions={[
              { to: hoveredPatch ? `/preprocessing?id=${hoveredPatch.image_id}` : '/preprocessing', label: 'Compare stains', primary: true },
              { to: hoveredPatch ? `/lab?id=${hoveredPatch.image_id}` : '/lab', label: 'Test in Model Lab' },
              { to: hoveredPatch ? `/dataset?id=${hoveredPatch.image_id}` : '/dataset', label: 'Browse Dataset Explorer' },
            ]}
          />
        </div>
      </section>

      <style>{`
        @media (max-width: 980px) {
          .viewer-grid { grid-template-columns: 1fr !important; }
        }
      `}</style>
    </div>
  );
}
