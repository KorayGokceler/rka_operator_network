import { useEffect, useMemo, type ReactNode } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { GizmoHelper, GizmoViewport, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { useUi } from '../store/ui';
import type { Bounds } from './meshUtils';
import { SCENE } from './palette';

/** Directional light that follows the camera so the model is always lit from the viewer's side. */
function HeadLight() {
  const light = useMemo(() => new THREE.DirectionalLight('#ffffff', 1.6), []);
  const { camera, scene } = useThree();
  useEffect(() => {
    scene.add(light);
    scene.add(light.target);
    return () => {
      scene.remove(light);
      scene.remove(light.target);
    };
  }, [scene, light]);
  useFrame(() => {
    light.position.copy(camera.position);
  });
  return null;
}

/** Camera presets: direction from the target to the camera and the screen-up vector. The fixed views put the nose
 * (-x, the aircraft convention of the datasets) to the left of the screen. */
export type ViewPreset = 'iso' | 'top' | 'bottom' | 'side';
const VIEWS: Record<ViewPreset, { dir: [number, number, number]; up: [number, number, number] }> = {
  iso: { dir: [1.15, -1.6, 0.85], up: [0, 0, 1] },
  top: { dir: [0, 0, 1], up: [0, 1, 0] },
  bottom: { dir: [0, 0, -1], up: [0, -1, 0] },
  side: { dir: [0, -1, 0], up: [0, 0, 1] },
};

function FitCamera({ bounds, resetToken, view }: { bounds: Bounds; resetToken: number; view: ViewPreset }) {
  const { camera, controls, invalidate, size } = useThree();
  // a scene that is taller than wide is framed by its width (in coarse steps: resizing must not undo the user's view)
  const narrow = Math.max(0.25, Math.min(1, Math.round((4 * size.width) / Math.max(1, size.height)) / 4));
  useEffect(() => {
    const cam = camera as THREE.PerspectiveCamera;
    const fov = (cam.fov * Math.PI) / 180;
    const dist = (bounds.radius / Math.sin(fov / 2)) * (1.15 / narrow);
    const v = VIEWS[view];
    const dir = new THREE.Vector3(...v.dir).normalize();
    const c = new THREE.Vector3(...bounds.center);
    cam.position.copy(c).addScaledVector(dir, dist);
    cam.near = Math.max(bounds.radius * 0.01, 1e-4);
    cam.far = bounds.radius * 200;
    cam.up.set(...v.up);
    cam.lookAt(c);
    cam.updateProjectionMatrix();
    const ctl = controls as unknown as OrbitControlsImpl | null;
    if (ctl) {
      ctl.target.copy(c);
      ctl.update();
    }
    invalidate();
  }, [bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius, narrow, resetToken, view, camera, controls, invalidate]); // eslint-disable-line react-hooks/exhaustive-deps -- compared by the numbers in bounds: a new object with the same values must not move the camera
  return null;
}

export function Scene3D(props: {
  bounds: Bounds;
  children?: ReactNode;
  resetToken?: number;
  showGizmo?: boolean;
  height?: number | string;
  overlay?: ReactNode;
  /** 'low' disables antialiasing and caps the pixel ratio (very large meshes on weak GPUs) */
  quality?: 'high' | 'low';
  /** camera preset; the fixed views (top / bottom / side) pan and zoom but do not rotate */
  view?: ViewPreset;
}) {
  const view = props.view ?? 'iso';
  const theme = useUi((s) => s.theme);
  const { bounds } = props;
  return (
    <div className="viewport" style={{ height: props.height ?? '100%' }}>
      <Canvas
        frameloop="demand"
        dpr={props.quality === 'low' ? 1 : [1, 2]}
        gl={{ antialias: props.quality !== 'low', preserveDrawingBuffer: true }}
        camera={{ fov: 38, up: [0, 0, 1], position: [3, -4, 2.5], near: 0.01, far: 1000 }}
      >
        <color attach="background" args={[SCENE[theme].bg]} />
        <ambientLight intensity={0.55} />
        <hemisphereLight args={['#ffffff', '#445066', 0.45]} />
        <HeadLight />
        <FitCamera bounds={bounds} resetToken={props.resetToken ?? 0} view={view} />
        <OrbitControls makeDefault enableDamping={false} enableRotate={view === 'iso'} />
        {props.children}
        {props.showGizmo !== false && (
          <GizmoHelper alignment="bottom-right" margin={[46, 46]}>
            <GizmoViewport
              axisColors={[SCENE[theme].soft, SCENE[theme].soft, SCENE[theme].soft]}
              labelColor={SCENE[theme].bg}
              axisHeadScale={0.85}
              labels={['x', 'y', 'z']}
              hideNegativeAxes
              disabled
            />
          </GizmoHelper>
        )}
      </Canvas>
      {props.overlay}
    </div>
  );
}
