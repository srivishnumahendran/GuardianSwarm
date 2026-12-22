import { Html, OrbitControls } from '@react-three/drei';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { useEffect, useMemo, useRef, type RefObject } from 'react';
import * as THREE from 'three';
import { agentCode, aliveAt, isDefender, locate, position, type Marker } from '../lib/replay';
import type { Box, Environment, Replay } from '../lib/types';
import { PlanView } from './PlanView';
import type { Layers, View } from './layers';
import { useTheme } from './useTheme';

interface Props {
  replay: Replay; env: Environment; time: RefObject<number>; markers: Marker[]; layers: Layers; view: View;
  selected: number | null; onSelect?: (agent: number | null) => void; canvas?: RefObject<HTMLCanvasElement | null>;
  interactive?: boolean; t: number; className?: string;
}

const COLORS = {
  light: { bg: '#e9ecea', ground: '#dfe3df', road: '#cfd4d0', building: '#f8f9f7', asset: '#c9a24a', D: '#257de0', I: '#e2601d', ink: '#151b1d', bad: '#c42f30' },
  dark: { bg: '#0b0f11', ground: '#151b1e', road: '#20282c', building: '#36424a', asset: '#c39a3c', D: '#4a9df5', I: '#f07a38', ink: '#e8edec', bad: '#e65354' },
};
type Palette = (typeof COLORS)['light'];

let webgl: boolean | undefined;
export function hasWebGL() {
  if (webgl === undefined) try { webgl = !!document.createElement('canvas').getContext('webgl2'); } catch { webgl = false; }
  return webgl;
}

// Simulator axes are x east, y north, z up; three.js uses y up.
const place = ([x, y, z]: readonly number[]): [number, number, number] => [x, z, -y];

function Block({ box, color }: { box: Box; color: string }) {
  const [w, d, h] = box.size;
  const edges = useMemo(() => new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d)), [w, d, h]);
  return (
    <group position={place([...box.xy, h / 2])}>
      <mesh castShadow receiveShadow><boxGeometry args={[w, h, d]} /><meshStandardMaterial color={color} roughness={0.9} /></mesh>
      <lineSegments geometry={edges}><lineBasicMaterial color="#000" transparent opacity={0.16} /></lineSegments>
    </group>
  );
}

function City({ env, p, layers, values }: { env: Environment; p: Palette; layers: Layers; values: number[] }) {
  return (
    <>
      <mesh rotation-x={-Math.PI / 2} position-y={-0.05} receiveShadow><planeGeometry args={[164, 164]} /><meshStandardMaterial color={p.ground} roughness={1} /></mesh>
      {layers.roads && env.roads.map((r, i) => <mesh key={r.name} rotation-x={-Math.PI / 2} position={place([...r.xy, 0.02 + i * 0.012])} receiveShadow><planeGeometry args={[r.size[0], r.size[1]]} /><meshStandardMaterial color={p.road} roughness={1} /></mesh>)}
      {env.buildings.map((b) => <Block key={b.name} box={b} color={p.building} />)}
      {env.assets.map((b, i) => (
        <group key={b.name}>
          <Block box={b} color={p.asset} />
          {layers.labels && <Label at={[...b.xy, b.size[2] + 4]}>{b.name.replaceAll('_', ' ')} · value {values[i]}</Label>}
        </group>
      ))}
    </>
  );
}

function Label({ at, children, strong, z = 0 }: { at?: number[]; children: React.ReactNode; strong?: boolean; z?: number }) {
  return (
    <Html position={at ? place(at) : undefined} center zIndexRange={[z + 4, z]} style={{ pointerEvents: 'none' }}>
      <span className={`rounded px-1.5 py-0.5 text-[11px] whitespace-nowrap ${strong ? 'bg-ink font-medium text-bg' : 'bg-panel/90 text-ink'}`}>{children}</span>
    </Html>
  );
}

const ARMS = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
function Drone({ agent, p, replay, time, layers, selected, onSelect }: { agent: number; p: Palette } & Pick<Props, 'replay' | 'time' | 'layers' | 'selected' | 'onSelect'>) {
  const group = useRef<THREE.Group>(null), body = useRef<THREE.Group>(null), stem = useRef<THREE.Mesh>(null), trail = useRef<THREE.Line>(null);
  const color = isDefender(agent) ? p.D : p.I;
  // The whole path is uploaded once; playback only moves the visible window.
  const line = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(replay.track.pos.flatMap((_, f) => place(position(replay, agent, f))), 3));
    return new THREE.Line(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 }));
  }, [replay, agent, color]);
  useEffect(() => () => { line.geometry.dispose(); (line.material as THREE.Material).dispose(); }, [line]);
  useFrame(() => {
    const [f, k] = locate(replay, time.current), at = place(position(replay, agent, f, k)), active = aliveAt(replay, f, agent);
    group.current!.visible = active;
    group.current!.position.set(...at);
    stem.current!.scale.y = Math.max(at[1], 0.01);
    stem.current!.position.y = -at[1] / 2;
    const v = replay.track.vel[f].slice(agent * 3, agent * 3 + 3).map((x) => x / 100);
    body.current!.rotation.set(v[1] * -0.05, 0, v[0] * -0.05); // a visual lean; attitude was not recorded
    const start = Math.max(0, f - 120);
    line.geometry.setDrawRange(start, f - start + 1);
    line.visible = layers.trails;
  });
  return (
    <>
      <primitive object={line} ref={trail} />
      <group ref={group}>
        <mesh onClick={(e) => { e.stopPropagation(); onSelect?.(selected === agent ? null : agent); }}><sphereGeometry args={[4, 8, 8]} /><meshBasicMaterial transparent opacity={0} depthWrite={false} /></mesh>
        <group ref={body}>
          <mesh castShadow><boxGeometry args={[1.5, 0.7, 1.5]} /><meshStandardMaterial color={color} roughness={0.5} /></mesh>
          {ARMS.map(([x, z]) => (
            <group key={`${x}${z}`}>
              <mesh position={[x * 1.1, 0.1, z * 1.1]} rotation-y={(x * z * Math.PI) / 4}><boxGeometry args={[2.4, 0.2, 0.25]} /><meshStandardMaterial color={color} /></mesh>
              <mesh position={[x * 1.8, 0.4, z * 1.8]} castShadow><cylinderGeometry args={[1, 1, 0.1, 20]} /><meshStandardMaterial color={p.ink} transparent opacity={0.5} /></mesh>
            </group>
          ))}
        </group>
        <mesh ref={stem}><cylinderGeometry args={[0.07, 0.07, 1, 6]} /><meshBasicMaterial color={color} transparent opacity={0.4} /></mesh>
        {selected === agent && <mesh rotation-x={-Math.PI / 2}><ringGeometry args={[3.4, 3.9, 40]} /><meshBasicMaterial color={p.ink} side={THREE.DoubleSide} /></mesh>}
        {layers.sensors && isDefender(agent) && <mesh rotation-x={-Math.PI / 2}><ringGeometry args={[replay.sensor_range - 0.35, replay.sensor_range, 96]} /><meshBasicMaterial color={color} side={THREE.DoubleSide} transparent opacity={0.5} /></mesh>}
        {(layers.labels || selected === agent) && <group position-y={4}><Label strong={selected === agent} z={5}>{agentCode(agent)}</Label></group>}
      </group>
    </>
  );
}

function EventMark({ m, replay, p, time }: { m: Marker; replay: Replay; p: Palette; time: RefObject<number> }) {
  const ref = useRef<THREE.Mesh>(null);
  // Resolved agents hold their last recorded position, so the marker sits where the event happened.
  const at = place(position(replay, m.agent!, m.frame));
  useFrame(() => { ref.current!.visible = time.current >= m.t; });
  return <mesh ref={ref} position={at}>{m.kind === 'interception' ? <torusGeometry args={[3, 0.22, 8, 40]} /> : <octahedronGeometry args={[1.6]} />}<meshBasicMaterial color={m.kind === 'interception' ? p.D : p.bad} wireframe={m.kind === 'target_switch'} /></mesh>;
}

function Rig({ view, replay, time, selected }: Pick<Props, 'view' | 'replay' | 'time' | 'selected'>) {
  const camera = useThree((s) => s.camera), controls = useThree((s) => s.controls) as unknown as { target: THREE.Vector3; update(): void } | null;
  const aspect = useThree((s) => s.size.width / s.size.height);
  const far = aspect < 1 ? 1.5 : 1;
  useEffect(() => {
    if (!controls || view === 'follow') return;
    if (view === 'top') controls.target.set(0, 0, 0); else controls.target.set(0, -2, 10);
    if (view === 'top') camera.position.set(0, 205 * far, 0.1); else camera.position.set(72 * far, 82 * far, 118 * far);
    controls.update();
  }, [view, controls, camera, far]);
  useFrame(() => {
    if (view !== 'follow' || !controls) return;
    const [f, k] = locate(replay, time.current), target = new THREE.Vector3(...place(position(replay, selected ?? 3, f, k)));
    const offset = camera.position.clone().sub(controls.target);
    if (offset.length() > 75) offset.setLength(55);
    controls.target.lerp(target, 0.15);
    camera.position.copy(controls.target).add(offset);
    controls.update();
  });
  return null;
}

export function Scene(props: Props) {
  const { replay, env, time, markers, layers, view, selected, onSelect, canvas, interactive = true, className = '' } = props;
  const p = COLORS[useTheme()];
  if (!hasWebGL()) return <div className={className}><PlanView replay={replay} env={env} t={props.t} selected={selected} /></div>;
  return (
    <div className={className} role="img" aria-label="3D replay of the recorded episode. The timeline and telemetry panels give the same information as text and charts.">
      <Canvas shadows="percentage" dpr={[1, 2]} camera={{ fov: 42, near: 1, far: 900 }} gl={{ preserveDrawingBuffer: true, antialias: true }} onPointerMissed={() => onSelect?.(null)}
        onCreated={({ gl }) => { if (canvas) canvas.current = gl.domElement; }}>
        <color attach="background" args={[p.bg]} />
        <fog attach="fog" args={[p.bg, 260, 560]} />
        <hemisphereLight args={['#ffffff', p.ground, 1.6]} />
        <directionalLight position={[70, 120, 50]} intensity={1.9} castShadow shadow-mapSize={[2048, 2048]} shadow-camera-left={-110} shadow-camera-right={110} shadow-camera-top={110} shadow-camera-bottom={-110} shadow-camera-far={320} />
        <City env={env} p={p} layers={layers} values={replay.asset_values} />
        {[0, 1, 2, 3, 4, 5].map((i) => <Drone key={i} agent={i} p={p} {...{ replay, time, layers, selected, onSelect }} />)}
        {layers.events && markers.filter((m) => m.agent != null).map((m, i) => <EventMark key={i} m={m} replay={replay} p={p} time={time} />)}
        <OrbitControls makeDefault enabled={interactive} enableZoom={interactive} maxPolarAngle={Math.PI / 2.05} minDistance={15} maxDistance={360} autoRotate={!interactive && !matchMedia('(prefers-reduced-motion: reduce)').matches} autoRotateSpeed={0.35} />
        <Rig {...{ view, replay, time, selected }} />
      </Canvas>
    </div>
  );
}
export default Scene;
