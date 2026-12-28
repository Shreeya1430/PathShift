import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

/**
 * Original WebGL/Three.js organic cellular tissue field representing
 * stain & scanner domain shift across five medical centres.
 * Falls back gracefully to a static artistic SVG/CSS backdrop if WebGL fails
 * or `prefers-reduced-motion` is enabled.
 */
interface HeroScene3DProps {
  /** 0..1 shifts the virtual scanner staining profile from Hematoxylin-cool to Eosin-warm */
  shiftProgress?: number;
}

export function HeroScene3D({ shiftProgress = 0 }: HeroScene3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const shiftRef = useRef(shiftProgress);
  const [fallback, setFallback] = useState(false);

  useEffect(() => {
    shiftRef.current = shiftProgress;
  }, [shiftProgress]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) {
      setFallback(true);
      return;
    }

    let renderer: THREE.WebGLRenderer | null = null;
    let rafId = 0;

    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
    } catch {
      setFallback(true);
      return;
    }

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(width, height);
    renderer.setClearColor(0x000000, 0);
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(0, 0, 8.2);

    // Custom GLSL cellular membrane shader (organic tissue deformation + H&E chromatic shift)
    const vertexShader = /* glsl */ `
      uniform float uTime;
      uniform float uShift;
      uniform vec2 uMouse;
      varying vec3 vNormal;
      varying vec3 vPos;
      varying float vDisp;

      // Compact organic simplex-like trigonometric displacement
      float cellularNoise(vec3 p, float t) {
        float n = sin(p.x * 2.1 + t * 0.45) * cos(p.y * 2.3 - t * 0.32) * sin(p.z * 2.0 + t * 0.38);
        n += 0.48 * sin(p.x * 4.7 - t * 0.6 + p.z * 3.1) * cos(p.y * 4.1 + t * 0.25);
        n += 0.22 * cos((p.x + p.y - p.z) * 7.2 + t * 0.8);
        return n;
      }

      void main() {
        float d = cellularNoise(position, uTime);
        vec3 displaced = position + normal * (0.28 * d + 0.08 * uShift * sin(position.y * 5.0 + uTime));
        displaced.xy += uMouse * 0.18 * (1.0 - abs(position.z) * 0.15);
        vDisp = d;
        vNormal = normalize(normalMatrix * normal);
        vPos = (modelViewMatrix * vec4(displaced, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
      }
    `;

    const fragmentShader = /* glsl */ `
      uniform float uShift;
      uniform float uTime;
      varying vec3 vNormal;
      varying vec3 vPos;
      varying float vDisp;

      void main() {
        vec3 viewDir = normalize(-vPos);
        float fresnel = pow(1.0 - max(dot(viewDir, vNormal), 0.0), 2.2);

        // Two authentic microscopy colour poles representing scanner/stain shift:
        // Pole A: Hematoxylin-indigo / slate bone   Pole B: Eosin-rose / muted coral
        vec3 colObsidian = vec3(0.08, 0.085, 0.10);
        vec3 colHema = vec3(0.46, 0.50, 0.66);
        vec3 colCoral = vec3(0.90, 0.61, 0.51);
        vec3 colRose = vec3(0.72, 0.36, 0.44);
        vec3 colGold = vec3(0.77, 0.65, 0.42);

        float t = clamp(uShift * 0.85 + 0.15 * sin(uTime * 0.32), 0.0, 1.0);
        vec3 coreStain = mix(colHema, colRose, t);
        vec3 rimStain = mix(colCoral, colGold, 0.35 + 0.5 * t);

        float cellularBand = smoothstep(-0.6, 0.85, vDisp);
        vec3 base = mix(colObsidian, coreStain * 0.65, cellularBand * 0.82);
        vec3 color = mix(base, rimStain, fresnel * 0.92);

        // Subtle histological rim glint
        float spec = pow(max(dot(reflect(-normalize(vec3(0.6, 0.8, 1.0)), vNormal), viewDir), 0.0), 18.0);
        color += colGold * spec * 0.28;

        // Subtle optical scan grid ring along surface
        float scan = smoothstep(0.92, 0.99, sin(vPos.y * 14.0 - uTime * 1.1));
        color += rimStain * scan * 0.06;

        gl_FragColor = vec4(color, 0.88);
      }
    `;

    const uniforms = {
      uTime: { value: 0 },
      uShift: { value: shiftRef.current },
      uMouse: { value: new THREE.Vector2(0, 0) },
    };

    const geo = new THREE.IcosahedronGeometry(2.15, 5);
    const mat = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms,
      transparent: true,
    });
    const tissue = new THREE.Mesh(geo, mat);
    tissue.position.set(1.55, 0.05, 0);
    scene.add(tissue);

    // Subtle concentric optical microscope calibration rings
    const ringGeo = new THREE.RingGeometry(2.95, 2.97, 96);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xd5c8b8,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
    });
    const ring1 = new THREE.Mesh(ringGeo, ringMat);
    ring1.position.set(1.55, 0.05, -0.4);
    scene.add(ring1);

    const ringGeo2 = new THREE.RingGeometry(3.48, 3.495, 96);
    const ringMat2 = new THREE.MeshBasicMaterial({
      color: 0xe69b83,
      transparent: true,
      opacity: 0.1,
      side: THREE.DoubleSide,
    });
    const ring2 = new THREE.Mesh(ringGeo2, ringMat2);
    ring2.position.set(1.55, 0.05, -0.9);
    scene.add(ring2);

    // Sparse latent-space feature embedding particles orbiting the specimen
    const pCount = 260;
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {
      const r = 2.65 + Math.random() * 2.1;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      pPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pPos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pPos[i * 3 + 2] = r * Math.cos(phi) * 0.65;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      color: 0xd5c8b8,
      size: 0.028,
      transparent: true,
      opacity: 0.42,
    });
    const particles = new THREE.Points(pGeo, pMat);
    particles.position.set(1.55, 0.05, 0);
    scene.add(particles);

    const mouseTarget = new THREE.Vector2(0, 0);
    const onMouseMove = (e: MouseEvent) => {
      mouseTarget.x = (e.clientX / window.innerWidth) * 2 - 1;
      mouseTarget.y = -(e.clientY / window.innerHeight) * 2 + 1;
    };
    window.addEventListener('mousemove', onMouseMove, { passive: true });

    const onResize = () => {
      if (!container || !renderer) return;
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', onResize);

    const clock = new THREE.Clock();
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      uniforms.uTime.value = t;
      uniforms.uShift.value += (shiftRef.current - uniforms.uShift.value) * 0.06;
      uniforms.uMouse.value.lerp(mouseTarget, 0.05);

      tissue.rotation.y = t * 0.11;
      tissue.rotation.x = Math.sin(t * 0.08) * 0.16;
      particles.rotation.y = -t * 0.045;
      particles.rotation.z = t * 0.02;
      ring1.rotation.z = t * 0.03;
      ring2.rotation.z = -t * 0.025;

      // Responsive placement on narrower viewports
      const offsetX = window.innerWidth < 960 ? 0.0 : 1.75;
      tissue.position.x = offsetX;
      particles.position.x = offsetX;
      ring1.position.x = offsetX;
      ring2.position.x = offsetX;

      renderer?.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('resize', onResize);
      geo.dispose();
      mat.dispose();
      pGeo.dispose();
      pMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      ringGeo2.dispose();
      ringMat2.dispose();
      renderer?.dispose();
    };
  }, []);

  if (fallback) {
    return (
      <div
        aria-hidden="true"
        style={{
          position: 'absolute',
          inset: 0,
          background:
            'radial-gradient(circle at 72% 48%, rgba(184,93,112,0.22) 0%, rgba(230,155,131,0.10) 24%, rgba(17,18,20,0) 58%)',
          pointerEvents: 'none',
        }}
      />
    );
  }

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      style={{
        position: 'absolute',
        inset: 0,
        pointerEvents: 'none',
        overflow: 'hidden',
      }}
    />
  );
}
