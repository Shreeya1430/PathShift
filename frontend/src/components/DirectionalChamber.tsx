import { useRef } from 'react';
import { motion, MotionStyle, useScroll, useTransform } from 'framer-motion';

export type ChamberVariant =
  | 'sweepLeft'
  | 'sweepRight'
  | 'tiltFloor'
  | 'shutterCenter'
  | 'dropSwing'
  | 'fogZoom';

interface DirectionalChamberProps {
  variant: ChamberVariant;
  className?: string;
  style?: MotionStyle;
  children: React.ReactNode;
}

const PRESETS: Record<
  ChamberVariant,
  {
    initial: Record<string, any>;
    animate: Record<string, any>;
    parallaxX: [number, number];
    parallaxRotate: [number, number];
  }
> = {
  // Swings in from the LEFT edge like a fractured glass slab
  sweepLeft: {
    initial: { opacity: 0, x: -105, y: 20, rotateY: 10, clipPath: 'inset(0% 14% 0% 0%)' },
    animate: { opacity: 1, x: 0, y: 0, rotateY: 0, clipPath: 'inset(0% 0% 0% 0%)' },
    parallaxX: [16, -16],
    parallaxRotate: [0.4, -0.4],
  },
  // Counter-sweeps from the RIGHT edge with crisp optical wipe
  sweepRight: {
    initial: { opacity: 0, x: 105, y: 18, rotateY: -10, clipPath: 'inset(0% 0% 0% 14%)' },
    animate: { opacity: 1, x: 0, y: 0, rotateY: 0, clipPath: 'inset(0% 0% 0% 0%)' },
    parallaxX: [-16, 16],
    parallaxRotate: [-0.4, 0.4],
  },
  // Rises upward out of the floor in 3D perspective like a motorized specimen stage
  tiltFloor: {
    initial: { opacity: 0, y: 84, rotateX: 14, scale: 0.88 },
    animate: { opacity: 1, y: 0, rotateX: 0, scale: 1 },
    parallaxX: [0, 0],
    parallaxRotate: [0, 0],
  },
  // Parts open dramatically from the CENTRE seam like camera shutter blades
  shutterCenter: {
    initial: { opacity: 0, scale: 0.9, clipPath: 'inset(0% 42% 0% 42%)' },
    animate: { opacity: 1, scale: 1, clipPath: 'inset(0% 0% 0% 0%)' },
    parallaxX: [10, -10],
    parallaxRotate: [0, 0],
  },
  // Drops diagonally from TOP-LEFT with subtle damped rotation
  dropSwing: {
    initial: { opacity: 0, x: -64, y: -48, rotateZ: -1.8, scale: 0.93 },
    animate: { opacity: 1, x: 0, y: 0, rotateZ: 0, scale: 1 },
    parallaxX: [-12, 12],
    parallaxRotate: [-0.35, 0.35],
  },
  // Materializes FORWARD out of misty fog (reverse zoom!)
  fogZoom: {
    initial: { opacity: 0, scale: 1.11, filter: 'blur(14px)', y: 24 },
    animate: { opacity: 1, scale: 1, filter: 'blur(0px)', y: 0 },
    parallaxX: [0, 0],
    parallaxRotate: [0, 0],
  },
};

/**
 * Spatial multi-directional scroll chamber (Igloo Inc. / Lusion choreography).
 * Pairs a unique directional entrance with gentle continuous scroll-linked parallax.
 */
export function DirectionalChamber({ variant, className, style, children }: DirectionalChamberProps) {
  const outerRef = useRef<HTMLDivElement>(null);
  const p = PRESETS[variant];
  const { scrollYProgress } = useScroll({
    target: outerRef,
    offset: ['start end', 'end start'],
  });
  const driftX = useTransform(scrollYProgress, [0, 1], p.parallaxX);
  const driftRot = useTransform(scrollYProgress, [0, 1], p.parallaxRotate);

  return (
    <div ref={outerRef} style={{ perspective: '1300px', transformStyle: 'preserve-3d' }}>
      <motion.div
        style={{ x: driftX, rotateZ: driftRot }}
      >
        <motion.div
          className={className}
          style={{ ...style, transformOrigin: '50% 50%', willChange: 'transform, opacity, clip-path' }}
          initial={p.initial}
          whileInView={p.animate}
          viewport={{ once: true, amount: 0.12 }}
          transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1] }}
        >
          {children}
        </motion.div>
      </motion.div>
    </div>
  );
}
