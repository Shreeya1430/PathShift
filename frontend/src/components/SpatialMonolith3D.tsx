import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import type { StainMix } from './MicroscopeStageCanvas';

export interface MonolithTelemetry {
  fps: number;
  camZ: number;
}

interface SpatialMonolith3DProps {
  stainMix: StainMix;
  onTelemetry?: (t: MonolithTelemetry) => void;
}

/**
 * Hero-anchored, sunlit sculptural Three.js tissue monolith combining:
 * - Lusion: fluid GLSL morphing organic geometry + mouse inertia
 * - Igloo Inc.: frosted alabaster-quartz crystalline duality + wireframe cage
 * - darkroom.engineering: razor-sharp brass calibration arcs & clean coordinate ticks
 *
 * Contained strictly INSIDE the Hero section (`position: absolute`) so it NEVER
 * obscures or muddies lower charts and data tables.
 * ZERO blue, cyan, or purple — pure alabaster, oxblood, crimson, terracotta copper, brass & olive.
 */
export function SpatialMonolith3D({ stainMix, onTelemetry }: SpatialMonolith3DProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const mixRef = useRef(stainMix);
  const telRef = useRef(onTelemetry);
  const [fallback, setFallback] = useState(false);

  useEffect(() => { mixRef.current = stainMix; }, [stainMix]);
  useEffect(() => { telRef.current = onTelemetry; }, [onTelemetry]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) {
      setFallback(true);
      return;
    }

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'default' });
    } catch {
      setFallback(true);
      return;
    }

    const measure = () => ({
      w: Math.max(1, host.clientWidth || window.innerWidth),
      h: Math.max(1, host.clientHeight || window.innerHeight),
    });

    let { w, h } = measure();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(w, h);
    renderer.setClearColor(0x000000, 0);
    host.innerHTML = '';
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, w / h, 0.1, 100);
    camera.position.set(0, 0, 8.2);

    const root = new THREE.Group();
    scene.add(root);

    const vertexShader = /* glsl */ `
      uniform float uTime;
      uniform float uHema;
      uniform float uEosin;
      uniform vec2 uMouse;
      varying vec3 vNormal;
      varying vec3 vPos;
      varying float vDisp;

      float wave(vec3 p, float t) {
        float n = sin(p.x * 2.2 + t * 0.52) * cos(p.y * 2.4 - t * 0.38) * sin(p.z * 2.0 + t * 0.34);
        n += 0.42 * sin(p.x * 4.2 - t * 0.6 + p.z * 2.8) * cos(p.y * 3.8 + t * 0.25);
        return n;
      }

      void main() {
        float d = wave(position, uTime) * (0.12 + 0.14 * uEosin);
        vec3 displaced = position + normal * d;
        displaced.xy += uMouse * 0.12 * (1.0 - abs(position.z) * 0.14);
        vDisp = d;
        vNormal = normalize(normalMatrix * normal);
        vPos = (modelViewMatrix * vec4(displaced, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
      }
    `;

    const fragmentShader = /* glsl */ `
      uniform float uTime;
      uniform float uHema;
      uniform float uEosin;
      uniform float uTemp;
      uniform float uDark;
      varying vec3 vNormal;
      varying vec3 vPos;
      varying float vDisp;

      void main() {
        vec3 viewDir = normalize(-vPos);
        float ndotv = max(dot(viewDir, vNormal), 0.0);
        float fresnel = pow(1.0 - ndotv, 2.0);

        // Pure sunlit porcelain-quartz & histology pigment palette (ZERO BLUE):
        vec3 alabaster = vec3(0.945, 0.922, 0.882);
        vec3 espresso  = vec3(0.11, 0.085, 0.078);
        vec3 crimson   = vec3(0.58, 0.13, 0.23);
        vec3 copper    = vec3(0.77, 0.30, 0.176);
        vec3 brass     = vec3(0.68, 0.50, 0.19);
        vec3 olive     = vec3(0.32, 0.40, 0.22);

        float warm = clamp(0.5 + uTemp * 0.45, 0.0, 1.0);
        vec3 bodyBase = mix(alabaster, espresso, uDark);
        vec3 stainCore = mix(crimson, copper, clamp(uEosin * 0.72, 0.0, 1.0));
        float band = smoothstep(-0.18, 0.22, vDisp);

        // Sculptural studio shading
        vec3 keyDir = normalize(vec3(0.65, 0.8, 0.95));
        vec3 rimDir = normalize(vec3(-0.7, -0.35, 0.5));
        float diff = max(dot(vNormal, keyDir), 0.0);
        float back = max(dot(vNormal, rimDir), 0.0);

        vec3 col = mix(bodyBase, stainCore, band * (0.36 + uHema * 0.42));
        col *= (0.76 + 0.32 * diff);
        col += mix(copper, brass, warm * 0.55) * fresnel * (uDark > 0.5 ? 0.95 : 0.78);
        col += olive * back * 0.16;

        // Crisp optical scan lines
        float contour = smoothstep(0.935, 0.992, sin(vPos.y * 18.0 - uTime * 0.75));
        col += mix(crimson, brass, 0.4) * contour * (uDark > 0.5 ? 0.22 : 0.14);

        // Glossy ceramic specular highlight
        float spec = pow(max(dot(reflect(-keyDir, vNormal), viewDir), 0.0), 28.0);
        col += vec3(1.0, 0.97, 0.92) * spec * 0.45;

        gl_FragColor = vec4(col, 0.95);
      }
    `;

    const uniforms = {
      uTime: { value: 0 },
      uHema: { value: mixRef.current.hematoxylin },
      uEosin: { value: mixRef.current.eosin },
      uTemp: { value: mixRef.current.scannerTemp },
      uDark: { value: 0 },
      uMouse: { value: new THREE.Vector2(0, 0) },
    };

    const coreGeo = new THREE.IcosahedronGeometry(1.82, 3);
    const coreMat = new THREE.ShaderMaterial({ vertexShader, fragmentShader, uniforms, transparent: true });
    const core = new THREE.Mesh(coreGeo, coreMat);
    root.add(core);

    // Igloo-style sharp geodesic wireframe monolith cage
    const cageGeo = new THREE.IcosahedronGeometry(2.3, 1);
    const cageEdges = new THREE.EdgesGeometry(cageGeo);
    const cageMat = new THREE.LineBasicMaterial({ color: 0x171311, transparent: true, opacity: 0.22 });
    const cage = new THREE.LineSegments(cageEdges, cageMat);
    root.add(cage);

    // Calibrated optical rings
    const makeRing = (r: number, tube: number, color: number, opacity: number, rx: number, ry: number) => {
      const g = new THREE.TorusGeometry(r, tube, 6, 96);
      const m = new THREE.MeshBasicMaterial({ color, transparent: true, opacity });
      const mesh = new THREE.Mesh(g, m);
      mesh.rotation.set(rx, ry, 0);
      return { mesh, g, m };
    };
    const r1 = makeRing(2.86, 0.008, 0x9a7024, 0.42, Math.PI * 0.42, 0.2);
    const r2 = makeRing(3.38, 0.006, 0xc44d2d, 0.28, -Math.PI * 0.34, 0.55);
    const r3 = makeRing(3.92, 0.005, 0x4c6235, 0.22, Math.PI * 0.14, -0.45);
    root.add(r1.mesh, r2.mesh, r3.mesh);

    // Crisp orbiting microscopic spores
    const pCount = 190;
    const pPos = new Float32Array(pCount * 3);
    const pCol = new Float32Array(pCount * 3);
    const swatch = [
      new THREE.Color(0xc44d2d),
      new THREE.Color(0x8d2239),
      new THREE.Color(0x9a7024),
      new THREE.Color(0x4c6235),
    ];
    for (let i = 0; i < pCount; i++) {
      const rad = 2.65 + Math.random() * 3.1;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      pPos[i * 3] = rad * Math.sin(phi) * Math.cos(theta);
      pPos[i * 3 + 1] = rad * Math.sin(phi) * Math.sin(theta);
      pPos[i * 3 + 2] = rad * Math.cos(phi) * 0.72;
      const c = swatch[i % swatch.length];
      pCol[i * 3] = c.r;
      pCol[i * 3 + 1] = c.g;
      pCol[i * 3 + 2] = c.b;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    pGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));
    const pMat = new THREE.PointsMaterial({ size: 0.048, vertexColors: true, transparent: true, opacity: 0.72 });
    const points = new THREE.Points(pGeo, pMat);
    root.add(points);

    const mouseTarget = new THREE.Vector2(0, 0);
    const onMove = (e: MouseEvent) => {
      mouseTarget.x = (e.clientX / Math.max(window.innerWidth, 1)) * 2 - 1;
      mouseTarget.y = -(e.clientY / Math.max(window.innerHeight, 1)) * 2 + 1;
    };
    window.addEventListener('mousemove', onMove, { passive: true });

    const onResize = () => {
      const next = measure();
      w = next.w;
      h = next.h;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', onResize);

    let raf = 0;
    let frames = 0;
    let lastFpsAt = performance.now();
    let fps = 60;
    let lastTelAt = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      raf = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const dark = document.documentElement.getAttribute('data-theme') === 'dark';

      uniforms.uTime.value = t;
      uniforms.uHema.value += (mixRef.current.hematoxylin - uniforms.uHema.value) * 0.08;
      uniforms.uEosin.value += (mixRef.current.eosin - uniforms.uEosin.value) * 0.08;
      uniforms.uTemp.value += (mixRef.current.scannerTemp - uniforms.uTemp.value) * 0.08;
      uniforms.uDark.value += ((dark ? 1 : 0) - uniforms.uDark.value) * 0.08;
      uniforms.uMouse.value.lerp(mouseTarget, 0.06);

      cageMat.color.setHex(dark ? 0xdab770 : 0x171311);
      cageMat.opacity = dark ? 0.28 : 0.2;

      const isNarrow = window.innerWidth < 980;
      const targetX = isNarrow ? 0 : 2.15;
      root.position.x += (targetX - root.position.x) * 0.08;
      root.position.y = Math.sin(t * 0.65) * 0.09;
      camera.position.x += (uniforms.uMouse.value.x * 0.35 - camera.position.x) * 0.04;
      camera.position.y += (uniforms.uMouse.value.y * 0.25 - camera.position.y) * 0.04;
      camera.lookAt(0, 0, 0);

      core.rotation.y = t * 0.16;
      core.rotation.x = Math.sin(t * 0.12) * 0.16;
      cage.rotation.y = -t * 0.09;
      cage.rotation.z = t * 0.04;
      r1.mesh.rotation.z = t * 0.09;
      r2.mesh.rotation.z = -t * 0.07;
      r3.mesh.rotation.y = t * 0.05;
      points.rotation.y = -t * 0.04;

      renderer.render(scene, camera);

      frames++;
      const now = performance.now();
      if (now - lastFpsAt >= 650) {
        fps = Math.round((frames * 1000) / (now - lastFpsAt));
        frames = 0;
        lastFpsAt = now;
      }
      if (telRef.current && now - lastTelAt >= 320) {
        lastTelAt = now;
        telRef.current({ fps, camZ: Number(camera.position.z.toFixed(2)) });
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('resize', onResize);
      coreGeo.dispose(); coreMat.dispose();
      cageGeo.dispose(); cageEdges.dispose(); cageMat.dispose();
      r1.g.dispose(); r1.m.dispose();
      r2.g.dispose(); r2.m.dispose();
      r3.g.dispose(); r3.m.dispose();
      pGeo.dispose(); pMat.dispose();
      renderer.dispose();
    };
  }, []);

  if (fallback) {
    return (
      <div
        aria-hidden="true"
        style={{
          position: 'absolute',
          inset: 0,
          pointerEvents: 'none',
          background: 'radial-gradient(circle at 74% 48%, rgba(196,77,45,0.18) 0%, rgba(141,34,57,0.10) 28%, transparent 62%)',
        }}
      />
    );
  }

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none', overflow: 'hidden' }}
    />
  );
}
