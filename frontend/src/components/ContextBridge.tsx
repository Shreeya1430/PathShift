import { Link } from 'react-router-dom';
import { ArrowUpRight, ArrowRight } from 'lucide-react';
import { preloadRoute } from '../lib/navigation';

export interface BridgeAction {
  to: string;
  label: string;
  onClick?: () => void;
  primary?: boolean;
  download?: boolean;
}

export function ContextBridge({
  eyebrow,
  title,
  description,
  actions,
  variant = 'dark',
}: {
  eyebrow: string;
  title: string;
  description?: string;
  actions: BridgeAction[];
  variant?: 'dark' | 'editorial';
}) {
  return (
    <aside className={`context-bridge context-bridge--${variant}`} aria-label={eyebrow}>
      <div className="context-bridge__copy">
        <small>{eyebrow}</small>
        <strong>{title}</strong>
        {description && <p>{description}</p>}
      </div>
      <div className="context-bridge__actions">
        {actions.map((action) =>
          action.download ? (
            <a
              key={action.to + action.label}
              href={action.to}
              download
              className={`cb-link ${action.primary ? 'cb-link--primary' : ''}`}
            >
              <span>{action.label}</span>
              <ArrowRight size={15} />
            </a>
          ) : (
            <Link
              key={action.to + action.label}
              viewTransition
              to={action.to}
              onClick={action.onClick}
              onMouseEnter={() => preloadRoute(action.to)}
              onFocus={() => preloadRoute(action.to)}
              className={`cb-link ${action.primary ? 'cb-link--primary' : ''}`}
            >
              <span>{action.label}</span>
              <ArrowUpRight size={15} />
            </Link>
          )
        )}
      </div>
    </aside>
  );
}

export function ScenePortalLink({
  to,
  label,
  onClick,
  light = true,
  className = '',
}: {
  to: string;
  label: string;
  onClick?: () => void;
  light?: boolean;
  className?: string;
}) {
  return (
    <Link
      viewTransition
      to={to}
      onClick={onClick}
      onMouseEnter={() => preloadRoute(to)}
      onFocus={() => preloadRoute(to)}
      className={`scene-portal ${light ? 'scene-portal--light' : 'scene-portal--dark'} ${className}`}
    >
      <span>{label}</span>
      <ArrowUpRight size={14} aria-hidden />
    </Link>
  );
}
