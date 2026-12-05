import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Grid } from '../sim/grid.ts';
import { CELL_STATE } from '../sim/params.ts';
import { getPalette, o2Color, type RGB } from './palette.ts';

export function createView(canvas: HTMLCanvasElement, g: Grid) {
    const { Nx, Ny, Nz, N } = g;
    const span = Math.max(Nx, Ny, Nz);
    const pal = getPalette();
    const toColor = (c: RGB) => new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);

    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0); // transparent background
    renderer.outputColorSpace = THREE.SRGBColorSpace;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 2000);
    camera.position.set(span * 2.1, span * 1.6, span * 3);

    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.rotateSpeed = 0.8;
    controls.minDistance = span * 0.8;
    controls.maxDistance = span * 5;

    scene.add(new THREE.HemisphereLight(0xd5eee9, 0x273038, 2.4));
    const keyLight = new THREE.DirectionalLight(0xe5fff4, 2.3);
    keyLight.position.set(3.5, 7, 5);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x65d4bd, 1.5);
    rimLight.position.set(-6, 2.2, -4);
    scene.add(rimLight);

    scene.add(new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(Nx, Ny, Nz)),
        new THREE.LineBasicMaterial({ color: 0x6caaa1, transparent: true, opacity: 0.15 }),
    ));

    const dummy = new THREE.Object3D();
    const place = (c: number) => {
        const i = c % Nx;
        const j = Math.floor(c / Nx) % Ny;
        const k = Math.floor(c / (Nx * Ny));
        dummy.position.set(i - Nx / 2 + 0.5, j - Ny / 2 + 0.5, k - Nz / 2 + 0.5);
    };

    // tumor cells
    const cellMaterial = new THREE.MeshStandardMaterial({
        roughness: 0.62, metalness: 0, emissive: 0x11170f, emissiveIntensity: 0.14,
        transparent: true, opacity: 1, depthWrite: true,
    });
    const cellMesh = new THREE.InstancedMesh(
        new THREE.SphereGeometry(0.5, 12, 10),
        cellMaterial,
        N,
    );
    cellMesh.count = 0;
    cellMesh.renderOrder = 1;
    scene.add(cellMesh);
    const cellColor: Record<number, THREE.Color> = {
        [CELL_STATE.PROLIFERATING]: toColor(pal.proliferating),
        [CELL_STATE.QUIESCENT]: toColor(pal.quiescent),
        [CELL_STATE.NECROTIC]: toColor(pal.necrotic),
    };

    // vessels
    const vesselMat = new THREE.MeshStandardMaterial({
        color: toColor(pal.vessel), emissive: toColor(pal.vessel), emissiveIntensity: 0.35, roughness: 0.5,
    });
    const vesselNodes = new THREE.InstancedMesh(new THREE.SphereGeometry(0.5, 10, 8), vesselMat, N);
    const vesselTubes = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.5, 0.5, 1, 10, 1, true), vesselMat, N);
    vesselNodes.count = vesselTubes.count = 0;
    vesselNodes.renderOrder = vesselTubes.renderOrder = 1;
    scene.add(vesselNodes, vesselTubes);

    // O2 field, drawn last
    const o2Material = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.18, depthWrite: false, toneMapped: false, });
    const o2Mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.96, 0.96, 0.96), o2Material, N);
    for (let c = 0; c < N; c++) {
        place(c);
        dummy.scale.setScalar(1);
        dummy.updateMatrix();
        o2Mesh.setMatrixAt(c, dummy.matrix);
    }
    o2Mesh.instanceMatrix.needsUpdate = true;
    o2Mesh.renderOrder = 2;
    scene.add(o2Mesh);

    const rgb: RGB = [0, 0, 0];
    const col = new THREE.Color();

    const resize = () => {
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (!w || !h) return;
        renderer.setSize(w, h, false);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
    };
    new ResizeObserver(resize).observe(canvas);
    (function frame() {
        requestAnimationFrame(frame);
        controls.update();
        renderer.render(scene, camera);
    })();
    resize();

    return {
        setField(pMax: number) {
            for (let c = 0; c < N; c++) {
                o2Color(g.p[c]! / pMax, rgb);
                col.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
                o2Mesh.setColorAt(c, col);
            }
            if (o2Mesh.instanceColor) o2Mesh.instanceColor.needsUpdate = true;
        },
        setCells() {
            let n = 0;
            for (let c = 0; c < N; c++) {
                const s = g.state[c]!;
                if (s === CELL_STATE.EMPTY) continue;
                place(c);
                dummy.scale.setScalar(1);
                dummy.updateMatrix();
                cellMesh.setMatrixAt(n, dummy.matrix);
                cellMesh.setColorAt(n, cellColor[s]!);
                n++;
            }
            cellMesh.count = n;
            cellMesh.instanceMatrix.needsUpdate = true;
            if (cellMesh.instanceColor) cellMesh.instanceColor.needsUpdate = true;
        },
        setVessels() {
            let n = 0;
            for (let c = 0; c < N; c++) {
                if (!g.vessel[c]) continue;
                place(c);
                dummy.updateMatrix();
                vesselNodes.setMatrixAt(n++, dummy.matrix);
            }
            vesselNodes.count = n;
            vesselNodes.instanceMatrix.needsUpdate = true;

            const a = new THREE.Vector3(), b = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
            let m = 0;
            for (let l = 0; l < g.vesselLinks.length; l += 2) {
                place(g.vesselLinks[l]!);
                a.copy(dummy.position);
                place(g.vesselLinks[l + 1]!);
                b.copy(dummy.position);
                dummy.position.copy(a).add(b).multiplyScalar(0.5);
                dummy.quaternion.setFromUnitVectors(up, b.clone().sub(a).normalize());
                dummy.scale.set(1, a.distanceTo(b), 1);
                dummy.updateMatrix();
                vesselTubes.setMatrixAt(m++, dummy.matrix);
            }
            vesselTubes.count = m;
            vesselTubes.instanceMatrix.needsUpdate = true;
            // reset shared dummy
            dummy.quaternion.identity();
            dummy.scale.setScalar(1);
        },
        setVesselsVisible(v: boolean) { vesselNodes.visible = vesselTubes.visible = v; },
        setOxygenVisible(v: boolean) { o2Mesh.visible = v; },
        setCellsTransparent(v: boolean) {
            cellMaterial.opacity = v ? 0.7 : 1;
            cellMaterial.depthWrite = !v;
        },
    };
}
export type View = ReturnType<typeof createView>;
