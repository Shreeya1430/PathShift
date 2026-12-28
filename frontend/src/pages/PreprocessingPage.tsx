import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useSpecimen, follow } from '../components/Specimen';
import { Optics } from '../components/Optics';
import { ContextBridge } from '../components/ContextBridge';

export function PreprocessingPage() {
  const [params] = useSearchParams();
  const pinned = useSpecimen();
  const urlId = params.get('id') ? Number(params.get('id')) : null;
  const initialId = Number.isFinite(urlId) && urlId ? urlId : pinned ?? 47644;
  const [activeId, setActiveId] = useState<number>(initialId);

  useEffect(() => {
    if (urlId && Number.isFinite(urlId)) {
      setActiveId(urlId);
      follow(urlId);
    } else if (pinned !== null) {
      setActiveId(pinned);
    }
  }, [urlId, pinned]);

  return (
    <div className="container sheet">
      <div className="stain-header">
        <span className="kicker">Same patch / linked optical workstation</span>
        <h1 className="page-title">
          Stain <em>laboratory.</em>
        </h1>
        <p className="page-lead">
          Compare unmodified H&amp;E pixels against Macenko optical-density normalisation, Reinhard Lab matching, and
          seeded stain augmentation. All stain references are fitted strictly on the pilot training partition.
        </p>
      </div>

      <Optics
        full
        key={activeId}
        selected={activeId}
        onSample={(id) => {
          setActiveId(id);
          follow(id);
        }}
      />

      <p style={{ marginTop: '1.4rem', color: 'var(--ink-muted)' }}>
        <small>
          Note: Blending below 100% is display-only to help inspect colour shifts. Only 100% reflects the true method
          output. Live transform previews do not invoke classifier inference.
        </small>
      </p>

      <ContextBridge
        eyebrow={`Continue with specimen #${activeId}`}
        title="See how this patch shifts model predictions"
        description="Carry the currently selected tissue field directly into the classifier workbench or inspect its source metadata."
        actions={[
          {
            to: `/lab?id=${activeId}`,
            label: 'Test this specimen in Model Lab',
            primary: true,
            onClick: () => follow(activeId),
          },
          {
            to: `/dataset?id=${activeId}`,
            label: 'Inspect in Dataset Explorer',
            onClick: () => follow(activeId),
          },
          {
            to: '/viewer',
            label: 'Open Slide Viewer',
            onClick: () => follow(activeId),
          },
        ]}
      />
    </div>
  );
}
