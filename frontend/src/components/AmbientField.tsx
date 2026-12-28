import { useEffect, useRef } from 'react';
import * as T from 'three';

const VERT = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// Flowing phase-contrast microscopy caustics & organic tissue contours (Black Cherry / Oxblood / Champagne / Tissue Pink — zero blue)
const FRAG = `
  precision highp float;
  varying vec2 vUv;
  uniform float uTime;
  uniform vec2 uRes;
  uniform vec2 uMouse;
  uniform float uIntensity;

  float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
  }

  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
      mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 4; i++) {
      v += a * noise(p);
      p = rot * p * 2.03 + vec2(1.7, 9.2);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec2 aspect = vec2(uRes.x / max(uRes.y, 1.0), 1.0);
    vec2 uv = (vUv - 0.5) * aspect;
    vec2 m = (uMouse - 0.5) * aspect;

    float dMouse = length(uv - m);
    vec2 warp = (uv - m) * exp(-dMouse * 2.6) * 0.16;

    float t = uTime * 0.14;
    float n1 = fbm(uv * 2.1 + warp + vec2(t, -t * 0.6));
    float n2 = fbm(uv * 3.0 - warp * 0.5 + vec2(n1 * 1.4 - t * 0.5, t * 0.8));

    // Delicate topographic microscopy contour lines
    float contourA = smoothstep(0.028, 0.0, abs(fract(n2 * 7.5) - 0.5));
    float contourB = smoothstep(0.018, 0.0, abs(fract(n1 * 5.0 + 0.25) - 0.5));

    // Warm organic palette (Black Cherry → Deep Aubergine → Mulberry → Tissue Pink / Champagne)
    vec3 base = vec3(0.098, 0.051, 0.075);
    vec3 wine = vec3(0.28, 0.095, 0.155);
    vec3 rose = vec3(0.82, 0.54, 0.61);
    vec3 champ = vec3(0.79, 0.68, 0.50);

    float glow = smoothstep(0.25, 0.85, n2);
    float mouseHalo = exp(-dMouse * 3.2) * 0.42;

    vec3 col = mix(base, wine, glow * 0.62 * uIntensity);
    col += rose * contourA * (0.09 + mouseHalo * 0.28) * uIntensity;
    col += champ * contourB * (0.055 + mouseHalo * 0.16) * uIntensity;
    col += vec3(0.45, 0.18, 0.25) * mouseHalo * 0.25 * uIntensity;

    // Soft studio vignette
    float vig = 1.0 - smoothstep(0.42, 1.15, length((vUv - 0.5) * vec2(1.25, 1.05)));
    col *= 0.82 + 0.18 * vig;

    gl_FragColor = vec4(col, 1.0);
  }
`;

export function AmbientField({
  intensity = 1,
  className = '',
}: {
  intensity?: number;
  className?: string;
}) {
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2', { antialias: false, powerPreference: 'low-power' }) ||
      canvas.getContext('webgl', { antialias: false, powerPreference: 'low-power' });
    if (!gl) return;

    let renderer: T.WebGLRenderer;
    try {
      renderer = new T.WebGLRenderer({ canvas, alpha: false, antialias: false, powerPreference: 'low-power' });
    } catch {
      return;
    }

    el.appendChild(canvas);
    const scene = new T.Scene();
    const camera = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    const uniforms = {
      uTime: { value: 0 },
      uRes: { value: new T.Vector2(1, 1) },
      uMouse: { value: new T.Vector2(0.62, 0.45) },
      uIntensity: { value: intensity },
    };

    const geo = new T.PlaneGeometry(2, 2);
    const mat = new T.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms, depthTest: false, depthWrite: false });
    scene.add(new T.Mesh(geo, mat));

    const targetMouse = new T.Vector2(0.62, 0.45);
    let visible = false;
    let frame = 0;
    let last = 0;

    const resize = () => {
      const w = el.clientWidth || 1;
      const h = el.clientHeight || 1;
      const dpr = Math.min(window.devicePixelRatio || 1, 1.15);
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
      uniforms.uRes.value.set(w, h);
    };

    const onMove = (e: PointerEvent) => {
      const rect = el.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      targetMouse.x = T.MathUtils.clamp((e.clientX - rect.left) / rect.width, 0, 1);
      targetMouse.y = T.MathUtils.clamp(1 - (e.clientY - rect.top) / rect.height, 0, 1);
    };

    const render = (now: number) => {
      if (!visible) return;
      frame = requestAnimationFrame(render);
      if (now - last < 28) return; // gentle ~35fps cap for silkiness + low GPU overhead
      last = now;
      uniforms.uMouse.value.lerp(targetMouse, 0.06);
      uniforms.uTime.value = reduced ? 1.5 : now * 0.001;
      renderer.render(scene, camera);
    };

    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();

    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      cancelAnimationFrame(frame);
      if (visible) {
        if (reduced) {
          uniforms.uTime.value = 1.5;
          renderer.render(scene, camera);
        } else {
          frame = requestAnimationFrame(render);
        }
      }
    }, { rootMargin: '120px' });
    io.observe(el);

    window.addEventListener('pointermove', onMove, { passive: true });

    return () => {
      visible = false;
      cancelAnimationFrame(frame);
      io.disconnect();
      ro.disconnect();
      window.removeEventListener('pointermove', onMove);
      geo.dispose();
      mat.dispose();
      renderer.dispose();
      canvas.remove();
    };
  }, [intensity]);

  return <div ref={hostRef} className={`ps-ambient-field ${className}`} aria-hidden="true" />;
}
