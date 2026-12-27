"use client";

import { Grid, Html, Line, OrbitControls, RoundedBox } from "@react-three/drei";
import { Canvas, ThreeEvent, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import { cx } from "@/lib/utils";
import type { SceneLinkModel, SceneNodeModel } from "@/lib/sceneModel";
import { useSceneStore } from "@/store/useSceneStore";
import { SceneLighting } from "./SceneLighting";

type Vec3 = [number, number, number];

function CameraController({ focusPos }: { focusPos: Vec3 | null }) {
  const controlsRef = useRef<any>(null);
  const { camera } = useThree();
  const animation = useRef({
    active: false,
    t: 0,
    fromPos: new THREE.Vector3(0, 9.5, 16),
    fromTarget: new THREE.Vector3(0, 1.8, 0),
    toPos: new THREE.Vector3(0, 9.5, 16),
    toTarget: new THREE.Vector3(0, 1.8, 0),
  });

  useEffect(() => {
    const currentTarget = controlsRef.current
      ? controlsRef.current.target.clone()
      : new THREE.Vector3(0, 1.8, 0);
    const toTarget = focusPos
      ? new THREE.Vector3(focusPos[0], focusPos[1] + 0.2, focusPos[2])
      : new THREE.Vector3(0, 1.8, 0);
    const toPos = focusPos
      ? new THREE.Vector3(focusPos[0] + 0.6, focusPos[1] + 2.7, focusPos[2] + 5.6)
      : new THREE.Vector3(0, 9.5, 16);
    animation.current = {
      active: true,
      t: 0,
      fromPos: camera.position.clone(),
      fromTarget: currentTarget,
      toPos,
      toTarget,
    };
  }, [focusPos, camera]);

  useFrame((_, delta) => {
    const anim = animation.current;
    const controls = controlsRef.current;
    if (!anim.active || !controls) return;
    anim.t = Math.min(1, anim.t + delta * 1.35);
    const eased = 1 - Math.pow(1 - anim.t, 3);
    camera.position.lerpVectors(anim.fromPos, anim.toPos, eased);
    controls.target.lerpVectors(anim.fromTarget, anim.toTarget, eased);
    controls.update();
    if (anim.t >= 1) anim.active = false;
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      minDistance={2.2}
      maxDistance={28}
      minPolarAngle={0.12}
      maxPolarAngle={Math.PI / 2.05}
      enableDamping
      dampingFactor={0.07}
      rotateSpeed={0.6}
      zoomSpeed={0.85}
      target={[0, 1.8, 0]}
    />
  );
}

function Palette({
  color,
  alert,
  dimmed,
  emissive = 0.22,
  metalness = 0.2,
  roughness = 0.38,
}: {
  color: string;
  alert: boolean;
  dimmed: boolean;
  emissive?: number;
  metalness?: number;
  roughness?: number;
}) {
  return (
    <meshStandardMaterial
      color={color}
      emissive={alert ? "#ef4444" : color}
      emissiveIntensity={dimmed ? 0.05 : alert ? 0.5 : emissive}
      metalness={metalness}
      roughness={roughness}
      transparent
      opacity={dimmed ? 0.2 : 0.96}
    />
  );
}

function SceneNodeMesh({
  node,
  dimmed,
  focused,
  inContext,
}: {
  node: SceneNodeModel;
  dimmed: boolean;
  focused: boolean;
  inContext: boolean;
}) {
  const outerRef = useRef<THREE.Group>(null);
  const floatRef = useRef<THREE.Group>(null);
  const spinRef = useRef<THREE.Group>(null);
  const haloRef = useRef<THREE.Mesh>(null);

  const setHover = useSceneStore((s) => s.setHover);
  const clearHover = useSceneStore((s) => s.clearHover);
  const setFocus = useSceneStore((s) => s.setFocus);
  const hovered = useSceneStore((s) => s.hover?.id === node.id);
  const showLabels = useSceneStore((s) => s.showLabels);

  useFrame((state, delta) => {
    const targetScale = hovered || focused ? 1.15 : 1;
    if (outerRef.current) {
      const s = outerRef.current.scale.x;
      const next = s + (targetScale - s) * Math.min(1, delta * 9);
      outerRef.current.scale.setScalar(next);
    }
    if (floatRef.current && (node.kind === "ai-soar" || node.kind === "ip")) {
      floatRef.current.position.y =
        Math.sin(state.clock.elapsedTime * (node.kind === "ai-soar" ? 1.1 : 0.7) + node.position[0]) *
        (node.kind === "ai-soar" ? 0.16 : 0.08);
    }
    if (spinRef.current) {
      if (node.kind === "ai-soar") {
        spinRef.current.rotation.y = state.clock.elapsedTime * 0.55;
        spinRef.current.rotation.x = Math.sin(state.clock.elapsedTime * 0.4) * 0.25;
      } else if (node.kind === "ip") {
        spinRef.current.rotation.y = state.clock.elapsedTime * 0.4;
      } else if (node.kind === "system") {
        spinRef.current.rotation.y = state.clock.elapsedTime * 0.18;
      }
    }
    if (haloRef.current && node.alert && !dimmed) {
      const wave = (Math.sin(state.clock.elapsedTime * 2.2) + 1) / 2;
      haloRef.current.scale.setScalar(0.92 + wave * 0.28);
      const mat = haloRef.current.material as THREE.MeshBasicMaterial;
      mat.opacity = 0.28 + (1 - wave) * 0.4;
    }
  });

  const onOver = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    setHover({ type: "node", id: node.id, info: node.info });
    document.body.style.cursor = "pointer";
  };
  const onOut = () => {
    clearHover(node.id);
    document.body.style.cursor = "auto";
  };
  const onClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    setFocus({ kind: "node", id: node.id });
  };

  const labelY =
    node.kind === "system"
      ? 1.75
      : node.kind === "ai-soar"
        ? 1.55
        : node.kind === "category"
          ? 1.35
          : node.kind === "ip"
            ? 1.15
            : 0.95;

  return (
    <group
      ref={outerRef}
      position={node.position}
      onPointerOver={onOver}
      onPointerOut={onOut}
      onClick={onClick}
    >
      <group ref={floatRef}>
        <group ref={spinRef}>
          {node.kind === "system" && (
            <>
              <RoundedBox args={[1.9, 0.5, 1.45]} radius={0.08} smoothness={3} position={[0, -0.55, 0]}>
                <Palette color={node.color} alert={node.alert} dimmed={dimmed} metalness={0.4} />
              </RoundedBox>
              <RoundedBox args={[1.9, 0.5, 1.45]} radius={0.08} smoothness={3} position={[0, 0, 0]}>
                <Palette color={node.color} alert={node.alert} dimmed={dimmed} metalness={0.4} />
              </RoundedBox>
              <RoundedBox args={[1.9, 0.5, 1.45]} radius={0.08} smoothness={3} position={[0, 0.55, 0]}>
                <Palette color={node.color} alert={node.alert} dimmed={dimmed} metalness={0.4} />
              </RoundedBox>
              <mesh position={[0, 0.95, 0]}>
                <boxGeometry args={[0.5, 0.25, 0.5]} />
                <Palette color="#c7d2fe" alert={node.alert} dimmed={dimmed} emissive={0.5} />
              </mesh>
              <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, -0.86, 0]}>
                <torusGeometry args={[1.55, 0.035, 12, 48]} />
                <meshBasicMaterial color={node.color} transparent opacity={dimmed ? 0.15 : 0.65} />
              </mesh>
            </>
          )}

          {node.kind === "ai-soar" && (
            <>
              <mesh position={[0, 0.25, 0]}>
                <octahedronGeometry args={[0.78, 0]} />
                <Palette color={node.color} alert={node.alert} dimmed={dimmed} emissive={0.65} roughness={0.2} />
              </mesh>
              <mesh>
                <icosahedronGeometry args={[1.05, 1]} />
                <meshBasicMaterial
                  color={node.color}
                  wireframe
                  transparent
                  opacity={dimmed ? 0.08 : 0.32}
                />
              </mesh>
              <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, -0.15, 0]}>
                <torusGeometry args={[1.35, 0.035, 12, 48]} />
                <meshBasicMaterial color={node.color} transparent opacity={dimmed ? 0.1 : 0.75} />
              </mesh>
              <mesh rotation={[Math.PI / 2.3, 0.3, 0]} position={[0, 0.5, 0]}>
                <torusGeometry args={[0.95, 0.025, 12, 40]} />
                <meshBasicMaterial color="#c4b5fd" transparent opacity={dimmed ? 0.1 : 0.6} />
              </mesh>
            </>
          )}

          {node.kind === "category" && (
            <>
              <RoundedBox args={[1.3, 1.3, 1.3]} radius={0.24} smoothness={4}>
                <Palette color={node.color} alert={node.alert} dimmed={dimmed} emissive={0.28} />
              </RoundedBox>
              <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, -0.82, 0]}>
                <torusGeometry args={[0.95, 0.03, 12, 40]} />
                <meshBasicMaterial color={node.color} transparent opacity={dimmed ? 0.12 : 0.55} />
              </mesh>
            </>
          )}

          {node.kind === "app" && (
            <>
              <RoundedBox args={[0.82, 0.82, 0.82]} radius={0.16} smoothness={4}>
                <Palette color={node.color} alert={node.alert} dimmed={dimmed} />
              </RoundedBox>
              <mesh position={[0, 0.58, 0]}>
                <sphereGeometry args={[0.13, 14, 14]} />
                <meshBasicMaterial color={node.color} transparent opacity={dimmed ? 0.2 : 0.95} />
              </mesh>
            </>
          )}

          {node.kind === "ip" && (
            <>
              <mesh>
                <sphereGeometry args={[0.5, 24, 24]} />
                <Palette color={node.color} alert={node.alert} dimmed={dimmed} metalness={0.5} roughness={0.3} />
              </mesh>
              <mesh>
                <icosahedronGeometry args={[0.68, 1]} />
                <meshBasicMaterial color={node.color} wireframe transparent opacity={dimmed ? 0.12 : 0.6} />
              </mesh>
            </>
          )}

          {node.kind === "file" && (
            <mesh rotation={[0.05, 0.25, 0]}>
              <boxGeometry args={[0.58, 0.74, 0.12]} />
              <Palette color={node.color} alert={node.alert} dimmed={dimmed} metalness={0.1} roughness={0.5} />
            </mesh>
          )}
        </group>

        {node.alert && !dimmed && (
          <mesh ref={haloRef} rotation={[Math.PI / 2, 0, 0]} position={[0, -0.79, 0]}>
            <torusGeometry args={[1.05, 0.025, 12, 48]} />
            <meshBasicMaterial color="#ef4444" transparent opacity={0.5} />
          </mesh>
        )}

        {(focused || (inContext && !node.harmless)) && (
          <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, -0.88, 0]}>
            <torusGeometry args={[focused ? 1.3 : 1.12, 0.022, 12, 48]} />
            <meshBasicMaterial
              color={focused ? "#ffffff" : "#fca5a5"}
              transparent
              opacity={dimmed ? 0.1 : focused ? 0.85 : 0.5}
            />
          </mesh>
        )}

        {showLabels && !dimmed && (
          <Html
            center
            position={[0, labelY, 0]}
            distanceFactor={11}
            zIndexRange={[20, 0]}
            style={{ pointerEvents: "none", userSelect: "none" }}
          >
            <div
              className={cx(
                "whitespace-nowrap rounded-md border px-1.5 py-0.5 text-[10px] font-semibold shadow-sm backdrop-blur-sm",
                node.alert
                  ? "border-red-300/70 bg-red-50/90 text-red-700 dark:border-red-500/50 dark:bg-red-950/80 dark:text-red-200"
                  : node.kind === "ai-soar"
                    ? "border-violet-300/70 bg-violet-50/90 text-violet-700 dark:border-violet-500/50 dark:bg-violet-950/80 dark:text-violet-200"
                    : node.kind === "system"
                      ? "border-indigo-300/70 bg-indigo-50/90 text-indigo-700 dark:border-indigo-500/50 dark:bg-indigo-950/80 dark:text-indigo-200"
                      : "border-gray-200/80 bg-white/90 text-gray-700 dark:border-gray-700 dark:bg-gray-900/85 dark:text-gray-200",
              )}
            >
              {node.label}
            </div>
          </Html>
        )}
      </group>
    </group>
  );
}

function PulseDot({
  curve,
  color,
  speed,
  radius = 0.085,
}: {
  curve: THREE.QuadraticBezierCurve3;
  color: string;
  speed: number;
  radius?: number;
}) {
  const ref = useRef<THREE.Mesh>(null);
  useFrame((state) => {
    if (!ref.current) return;
    const t = (state.clock.elapsedTime * speed + 0.15) % 1;
    ref.current.position.copy(curve.getPoint(t));
  });
  return (
    <mesh ref={ref}>
      <sphereGeometry args={[radius, 12, 12]} />
      <meshBasicMaterial color={color} />
    </mesh>
  );
}

function SceneLinkMesh({
  link,
  from,
  to,
  dimmed,
  focused,
}: {
  link: SceneLinkModel;
  from: Vec3;
  to: Vec3;
  dimmed: boolean;
  focused: boolean;
}) {
  const setHover = useSceneStore((s) => s.setHover);
  const clearHover = useSceneStore((s) => s.clearHover);
  const setFocus = useSceneStore((s) => s.setFocus);
  const hovered = useSceneStore((s) => s.hover?.id === link.id);

  const curve = useMemo(() => {
    const start = new THREE.Vector3(...from);
    const end = new THREE.Vector3(...to);
    const mid = new THREE.Vector3(
      (start.x + end.x) / 2,
      Math.max(start.y, end.y) + 1.0,
      (start.z + end.z) / 2,
    );
    return new THREE.QuadraticBezierCurve3(start, mid, end);
  }, [from, to]);

  const points = useMemo(() => curve.getPoints(30), [curve]);
  const tubeGeo = useMemo(() => new THREE.TubeGeometry(curve, 30, 0.16, 5, false), [curve]);

  const opacity = dimmed ? 0.07 : focused || hovered ? 1 : link.alert ? 0.85 : 0.55;
  const width = focused || hovered ? 3.2 : link.alert ? 2.2 : 1.5;
  const color = hovered || focused ? "#e2e8f0" : link.color;

  return (
    <group>
      <Line
        points={points}
        color={link.alert && !hovered && !focused ? link.color : color}
        lineWidth={width}
        transparent
        opacity={opacity}
        raycast={() => null}
      />
      <mesh
        geometry={tubeGeo}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover({ type: "link", id: link.id, info: link.info });
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          clearHover(link.id);
          document.body.style.cursor = "auto";
        }}
        onClick={(e) => {
          e.stopPropagation();
          setFocus({ kind: "link", id: link.id });
        }}
      >
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
      {(link.animated || focused || hovered) && !dimmed && (
        <PulseDot
          curve={curve}
          color={link.alert ? "#fca5a5" : link.kind === "scan" ? "#ddd6fe" : "#a7f3d0"}
          speed={link.kind === "scan" ? 0.32 : 0.45}
        />
      )}
    </group>
  );
}

function SceneContents({
  nodes,
  links,
  positions,
  dark,
}: {
  nodes: SceneNodeModel[];
  links: SceneLinkModel[];
  positions: Record<string, Vec3>;
  dark: boolean;
}) {
  const focus = useSceneStore((s) => s.focus);
  const showGrid = useSceneStore((s) => s.showGrid);
  const setFocus = useSceneStore((s) => s.setFocus);

  const focusPos: Vec3 | null = useMemo(() => {
    if (!focus) return null;
    if (focus.kind === "node") return positions[focus.id] || null;
    const link = links.find((l) => l.id === focus.id);
    if (!link) return null;
    const a = positions[link.source];
    const b = positions[link.target];
    if (!a || !b) return null;
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.4, (a[2] + b[2]) / 2] as Vec3;
  }, [focus, links, positions]);

  const contextIds = useMemo(() => {
    const set = new Set<string>();
    if (!focus) return set;
    if (focus.kind === "node") {
      set.add(focus.id);
      links.forEach((l) => {
        if (l.source === focus.id) set.add(l.target);
        if (l.target === focus.id) set.add(l.source);
      });
    } else {
      const link = links.find((l) => l.id === focus.id);
      if (link) {
        set.add(link.source);
        set.add(link.target);
      }
    }
    return set;
  }, [focus, links]);

  return (
    <>
      <SceneLighting />

      {showGrid && (
        <Grid
          args={[36, 36]}
          cellSize={1}
          cellThickness={0.5}
          cellColor={dark ? "#1f2937" : "#e2e8f0"}
          sectionSize={4}
          sectionThickness={0.8}
          sectionColor={dark ? "#334155" : "#cbd5e1"}
          fadeDistance={32}
          fadeStrength={1.2}
          followCamera={false}
          infiniteGrid={false}
          position={[0, -0.05, 0]}
        />
      )}

      {links.map((link) => {
        const from = positions[link.source];
        const to = positions[link.target];
        if (!from || !to) return null;
        const isFocused = focus?.kind === "link" && focus.id === link.id;
        const relatedToNode =
          focus?.kind === "node" && (link.source === focus.id || link.target === focus.id);
        const dimmed = focus ? !(isFocused || relatedToNode) : false;
        return (
          <SceneLinkMesh
            key={link.id}
            link={link}
            from={from}
            to={to}
            dimmed={dimmed}
            focused={isFocused || relatedToNode}
          />
        );
      })}

      {nodes.map((node) => {
        const isFocused = focus?.kind === "node" && focus.id === node.id;
        const dimmed = focus ? !contextIds.has(node.id) : false;
        return (
          <SceneNodeMesh
            key={node.id}
            node={node}
            dimmed={dimmed}
            focused={isFocused}
            inContext={contextIds.has(node.id)}
          />
        );
      })}

      <CameraController focusPos={focusPos} />

      <mesh
        position={[0, -0.2, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        visible={false}
        onClick={() => setFocus(null)}
      >
        <planeGeometry args={[80, 80]} />
        <meshBasicMaterial />
      </mesh>
    </>
  );
}

export default function SystemScene({
  nodes,
  links,
  positions,
  dark,
}: {
  nodes: SceneNodeModel[];
  links: SceneLinkModel[];
  positions: Record<string, Vec3>;
  dark: boolean;
}) {
  const setFocus = useSceneStore((s) => s.setFocus);
  return (
    <Canvas
      camera={{ position: [0, 9.5, 16], fov: 45 }}
      dpr={[1, 2]}
      gl={{ alpha: true, antialias: true, powerPreference: "high-performance" }}
      className="!absolute !inset-0"
      onPointerMissed={() => setFocus(null)}
    >
      <SceneContents nodes={nodes} links={links} positions={positions} dark={dark} />
    </Canvas>
  );
}
