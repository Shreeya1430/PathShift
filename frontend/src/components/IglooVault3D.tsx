import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import type { StainMix } from './MicroscopeStageCanvas';

export interface VaultTelemetry {
  fps: number;
  depthM: number;
  velocity: number;
  chapter: number;
}

interface IglooVault3DProps {
  stainMix: StainMix;
  onTelemetry?: (t: VaultTelemetry) => void;
}

/**
 * Igloo.inc-inspired continuous vertical 3D fog-descent experience translated into
 * warm mid-tone archival mineral stone (ZERO blue, ZERO cyan, ZERO purple!).
 *
 * Scroll choreography:
 *   y =  0  : Wireframe topography grid + fracturing Specimen Monolith (shards separate on scroll!)
 *   y = -13 : Five orbiting crystalline Hospital Specimen Cubes (C0–C4) drifting through dense mist
 *   y = -26 : Optical Aperture Cube & brass calibration rings
 *   y = -39 : Data Vault crystalline pillars rising from warm basalt fog
 *   y = -52 : Interactive 1,200-particle cloud (1 point per real WILDS patch!) reacting to cursor
 */
export function IglooVault3D({ stainMix, onTelemetry }: IglooVault3DProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const mixRef = useRef(stainMix);
  const telRef = useRef(onTelemetry);
  const [fallback, setFallback] = useState(false);

  useEffect(() => { mixRef.current = stainMix; }, [stainMix]);
  useEffect(() => { telRef.current = onTelemetry; }, [onTelemetry]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setFallback(true);
      return;
    }

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'default' });
    } catch {
      setFallback(true);
      return;
    }

    let w = window.innerWidth;
    let h = window.innerHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(w, h);
    host.innerHTML = '';
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const FOG_MID = new THREE.Color(0x6e665e);
    const FOG_DEEP = new THREE.Color(0x28231f);
    scene.background = FOG_MID.clone();
    scene.fog = new THREE.FogExp2(0x6e665e, 0.056);

    const camera = new THREE.PerspectiveCamera(44, w / h, 0.1, 120);
    camera.position.set(0, 0.8, 10.5);

    // Balanced warm museum lighting (NO blue anywhere!)
    const hemi = new THREE.HemisphereLight(0xf3ece0, 0x3b322b, 1.35);
    scene.add(hemi);
    const key = new THREE.DirectionalLight(0xf7ead4, 1.65);
    key.position.set(7, 12, 9);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0xe4794f, 1.1);
    rim.position.set(-8, -4, -6);
    scene.add(rim);

    // === 01. WIREFRAME ENTRY GRID (Igloo-style descent terrain dissolving into fog) ===
    const gridGeo = new THREE.PlaneGeometry(46, 46, 26, 26);
    gridGeo.rotateX(-Math.PI / 2);
    const gPos = gridGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < gPos.count; i++) {
      const gx = gPos.getX(i);
      const gz = gPos.getZ(i);
      const hill = Math.sin(gx * 0.24) * Math.cos(gz * 0.22) * 1.15 - Math.exp(-(gx * gx + gz * gz) * 0.015) * 1.2;
      gPos.setY(i, hill);
    }
    gridGeo.computeVertexNormals();
    const gridMat = new THREE.MeshBasicMaterial({ color: 0xf4ede2, wireframe: true, transparent: true, opacity: 0.16 });
    const gridFloor = new THREE.Mesh(gridGeo, gridMat);
    gridFloor.position.set(0, -3.2, -2);
    scene.add(gridFloor);

    // === 02. FRACTURING SPECIMEN MONOLITH (Shards fly outward dynamically on scroll!) ===
    const monolithGroup = new THREE.Group();
    monolithGroup.position.set(2.2, 0.3, 0);
    scene.add(monolithGroup);

    const coreGeo = new THREE.IcosahedronGeometry(1.72, 2);
    const coreMat = new THREE.MeshStandardMaterial({
      color: 0xd9cfc2,
      roughness: 0.32,
      metalness: 0.25,
      emissive: 0x5c1a28,
      emissiveIntensity: 0.28,
      transparent: true,
      opacity: 0.92,
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    monolithGroup.add(coreMesh);

    const cageGeo = new THREE.IcosahedronGeometry(2.35, 1);
    const cageEdges = new THREE.EdgesGeometry(cageGeo);
    const cageMat = new THREE.LineBasicMaterial({ color: 0xf4ede2, transparent: true, opacity: 0.36 });
    const cage = new THREE.LineSegments(cageEdges, cageMat);
    monolithGroup.add(cage);

    // 18 orbiting crystalline mineral shards that fracture & spread as you scroll past Hero!
    const shardGeo = new THREE.OctahedronGeometry(0.42, 0);
    const shardColors = [0xe4794f, 0xa62943, 0xd6b16c, 0x8b9d62, 0xe8dfd3];
    const shards: Array<{
      mesh: THREE.Mesh;
      base: THREE.Vector3;
      dir: THREE.Vector3;
      spin: THREE.Vector3;
    }> = [];
    for (let i = 0; i < 18; i++) {
      const mat = new THREE.MeshStandardMaterial({
        color: shardColors[i % shardColors.length],
        roughness: 0.28,
        metalness: 0.35,
        transparent: true,
        opacity: 0.85,
      });
      const m = new THREE.Mesh(shardGeo, mat);
      const phi = Math.acos(1 - (2 * (i + 0.5)) / 18);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const r = 2.05 + (i % 3) * 0.32;
      const base = new THREE.Vector3(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(theta));
      m.position.copy(base);
      m.scale.set(0.7 + (i % 4) * 0.28, 1.3 + (i % 3) * 0.45, 0.65);
      monolithGroup.add(m);
      shards.push({
        mesh: m,
        base,
        dir: base.clone().normalize(),
        spin: new THREE.Vector3(0.2 + (i % 3) * 0.15, 0.25 + (i % 4) * 0.1, 0.15),
      });
    }

    // === 03. FIVE ENCASED HOSPITAL SPECIMEN CUBES (y = -13 to -26, pure Igloo motif!) ===
    const cubeColors = [0x8b9d62, 0xd6b16c, 0xe4794f, 0xa62943, 0xc96274];
    const cubeGroup = new THREE.Group();
    scene.add(cubeGroup);
    const cubes: THREE.Group[] = [];
    const outerCubeGeo = new THREE.BoxGeometry(2.55, 2.55, 2.55);
    const outerCubeEdges = new THREE.EdgesGeometry(outerCubeGeo);
    const innerCrystalGeo = new THREE.IcosahedronGeometry(0.88, 1);

    for (let i = 0; i < 5; i++) {
      const g = new THREE.Group();
      const glassMat = new THREE.MeshStandardMaterial({
        color: 0xe6ddd0,
        roughness: 0.16,
        metalness: 0.12,
        transparent: true,
        opacity: 0.22,
      });
      const box = new THREE.Mesh(outerCubeGeo, glassMat);
      const wire = new THREE.LineSegments(outerCubeEdges, new THREE.LineBasicMaterial({ color: 0xf4ede2, transparent: true, opacity: 0.52 }));
      const inner = new THREE.Mesh(
        innerCrystalGeo,
        new THREE.MeshStandardMaterial({
          color: cubeColors[i],
          emissive: cubeColors[i],
          emissiveIntensity: 0.34,
          roughness: 0.3,
          metalness: 0.25,
        })
      );
      g.add(box, wire, inner);
      const side = i % 2 === 0 ? -4.2 : 4.2;
      g.position.set(side, -11.5 - i * 4.4, -2.5 + (i % 3) * 0.9);
      cubeGroup.add(g);
      cubes.push(g);
    }

    // === 04. CALIBRATED BRASS OPTICAL TUNNEL RINGS (y = -28 to -42) ===
    const ringGroup = new THREE.Group();
    const tGeo = new THREE.TorusGeometry(5.6, 0.032, 8, 96);
    for (let i = 0; i < 6; i++) {
      const rm = new THREE.MeshBasicMaterial({
        color: i % 2 === 0 ? 0xd6b16c : 0xe4794f,
        transparent: true,
        opacity: 0.32,
      });
      const ring = new THREE.Mesh(tGeo, rm);
      ring.position.set(0, -24 - i * 3.8, -3.5);
      ring.rotation.x = Math.PI / 2 + (i % 2 === 0 ? 0.12 : -0.12);
      ringGroup.add(ring);
    }
    scene.add(ringGroup);

    // === 05. VOLUMETRIC 1,200-PATCH PARTICLE FINALE (1 point = 1 real WILDS patch!) ===
    const pCount = 1200;
    const pBase = new Float32Array(pCount * 3);
    const pPos = new Float32Array(pCount * 3);
    const pCol = new Float32Array(pCount * 3);
    const pPalette = [
      new THREE.Color(0xe4794f),
      new THREE.Color(0xd6b16c),
      new THREE.Color(0xa62943),
      new THREE.Color(0x8b9d62),
      new THREE.Color(0xf4ede2),
    ];
    for (let i = 0; i < pCount; i++) {
      const spreadX = (Math.random() - 0.5) * 26;
      const spreadY = -56 + Math.random() * 68; // Ambient dust across entire descent, denser at bottom
      const spreadZ = (Math.random() - 0.5) * 18 - 1.5;
      pBase[i * 3] = spreadX;
      pBase[i * 3 + 1] = spreadY;
      pBase[i * 3 + 2] = spreadZ;
      pPos[i * 3] = spreadX;
      pPos[i * 3 + 1] = spreadY;
      pPos[i * 3 + 2] = spreadZ;
      const c = pPalette[i % pPalette.length];
      pCol[i * 3] = c.r;
      pCol[i * 3 + 1] = c.g;
      pCol[i * 3 + 2] = c.b;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    pGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));
    const pMat = new THREE.PointsMaterial({ size: 0.085, vertexColors: true, transparent: true, opacity: 0.72 });
    const particles = new THREE.Points(pGeo, pMat);
    scene.add(particles);

    const mouse = { x: 0, y: 0, sx: 0, sy: 0 };
    const onMove = (e: MouseEvent) => {
      mouse.x = (e.clientX / Math.max(w, 1)) * 2 - 1;
      mouse.y = -(e.clientY / Math.max(h, 1)) * 2 + 1;
    };
    window.addEventListener('mousemove', onMove, { passive: true });

    let scrollTarget = 0;
    let scrollSmooth = 0;
    let prevScroll = 0;
    let velSmooth = 0;
    const onScroll = () => {
      const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollTarget = Math.max(0, Math.min(1, window.scrollY / maxS));
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();

    const onResize = () => {
      w = window.innerWidth;
      h = window.innerHeight;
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

      // Scroll physics + velocity FOV punch!
      const rawVel = Math.abs(scrollTarget - prevScroll);
      prevScroll = scrollTarget;
      velSmooth += (rawVel - velSmooth) * 0.14;
      scrollSmooth += (scrollTarget - scrollSmooth) * 0.065;

      mouse.sx += (mouse.x - mouse.sx) * 0.055;
      mouse.sy += (mouse.y - mouse.sy) * 0.055;

      // Dynamic camera plunge through misty vertical shaft (y = 0.8 -> -51)
      const camY = 0.8 - scrollSmooth * 50.0;
      const camX = Math.sin(scrollSmooth * Math.PI * 2.5) * 1.45 + mouse.sx * 1.15;
      const camZ = 10.6 - Math.sin(scrollSmooth * Math.PI) * 1.65 + Math.min(2.2, velSmooth * 40);
      camera.position.set(camX, camY + mouse.sy * 0.48, camZ);
      camera.fov = 44 + Math.min(9, velSmooth * 180);
      camera.updateProjectionMatrix();
      camera.lookAt(mouse.sx * 0.55, camY - 1.1, -1.5);

      // Seamless fog tone transition (Mid-tone Mineral Fog -> Deep Slate Finale)
      const fogCol = (scene.background as THREE.Color);
      const targetBg = dark ? FOG_DEEP.clone() : FOG_MID.clone().lerp(new THREE.Color(0x4a433d), scrollSmooth * 0.72);
      fogCol.lerp(targetBg, 0.08);
      (scene.fog as THREE.FogExp2).color.copy(fogCol);

      // Stain dials tint core emissive live!
      const mix = mixRef.current;
      coreMat.emissive.setRGB(
        0.28 + mix.eosin * 0.48,
        0.06 + mix.eosin * 0.14 + mix.scannerTemp * 0.06,
        0.12 + mix.hematoxylin * 0.18
      );

      // Monolith rotation + dramatic shard fracture driven by scroll!
      const isNarrow = w < 960;
      monolithGroup.position.x = isNarrow ? 0 : 2.35;
      const fracture = Math.min(1, scrollSmooth * 4.2);
      coreMesh.rotation.y = t * 0.18 + scrollSmooth * 2.4;
      coreMesh.rotation.x = Math.sin(t * 0.14) * 0.18;
      cage.rotation.y = -t * 0.11;
      cage.scale.setScalar(1 + fracture * 0.55);

      for (const s of shards) {
        const push = fracture * 4.6 + Math.sin(t * 0.9 + s.base.x) * 0.14;
        s.mesh.position.copy(s.base).addScaledVector(s.dir, push);
        s.mesh.rotation.x += s.spin.x * (0.015 + velSmooth * 1.4);
        s.mesh.rotation.y += s.spin.y * (0.015 + velSmooth * 1.4);
      }

      // Spin 5 Hospital Specimen Cubes dynamically
      for (let i = 0; i < cubes.length; i++) {
        const c = cubes[i];
        c.rotation.y = t * 0.22 + i * 0.7 + scrollSmooth * 2.2;
        c.rotation.x = Math.sin(t * 0.35 + i) * 0.22;
        c.children[2].rotation.y = -t * 0.55;
      }

      // Drift Brass Optical Rings
      ringGroup.children.forEach((r, i) => {
        r.rotation.z = t * (i % 2 === 0 ? 0.12 : -0.1);
      });

      // Gentle cursor sway on volumetric patch particle cloud
      particles.rotation.y = t * 0.018 + mouse.sx * 0.08;
      particles.position.x = -mouse.sx * 0.85;

      renderer.render(scene, camera);

      frames++;
      const now = performance.now();
      if (now - lastFpsAt >= 650) {
        fps = Math.round((frames * 1000) / (now - lastFpsAt));
        frames = 0;
        lastFpsAt = now;
      }
      if (telRef.current && now - lastTelAt >= 260) {
        lastTelAt = now;
        const chapter = Math.min(5, Math.floor(scrollSmooth * 6));
        telRef.current({
          fps,
          depthM: Number((scrollSmooth * 500).toFixed(1)),
          velocity: Number((velSmooth * 100).toFixed(1)),
          chapter,
        });
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onResize);
      gridGeo.dispose(); gridMat.dispose();
      coreGeo.dispose(); coreMat.dispose();
      cageGeo.dispose(); cageEdges.dispose(); cageMat.dispose();
      shardGeo.dispose();
      outerCubeGeo.dispose(); outerCubeEdges.dispose(); innerCrystalGeo.dispose();
      tGeo.dispose();
      pGeo.dispose(); pMat.dispose();
      renderer.dispose();
    };
  }, []);

  if (fallback) {
    return (
      <div
        aria-hidden="true"
        style={{
          position: 'fixed',
          inset: 0,
          pointerEvents: 'none',
          zIndex: 0,
          background: 'linear-gradient(180deg, #746c64 0%, #5b534c 55%, #3c3530 100%)',
        }}
      />
    );
  }

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      style={{
        position: 'fixed',
        inset: 0,
        width: '100vw',
        height: '100vh',
        pointerEvents: 'none',
        zIndex: 0,
        overflow: 'hidden',
      }}
    />
  );
}
