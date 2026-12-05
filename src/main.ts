import './style.css';
import { DEFAULTS, type Params, BASE_TPS } from './sim/params.ts';
import { Grid } from './sim/grid.ts';
import { relaxOxygen } from './sim/oxygen.ts';
import { makeRng, STREAM } from './sim/rng.ts';
import { createView } from './render/scene.ts';
import { createHud } from './ui/hud.ts';
import { createPanel } from './ui/panel.ts';
import { createCells, seedTumor, type Cells } from './sim/cells.ts';

const canvas = document.getElementById('scene');
if (!(canvas instanceof HTMLCanvasElement)) throw new Error('index.html is missing <canvas id="scene">');

const prm: Params = { ...DEFAULTS, seed: 1 + Math.floor(Math.random() * 9999) };
const g = new Grid(prm);
const view = createView(canvas, g);
const hud = createHud();
let cells: Cells | null = null;
let running = false;
let last = 0;
let acc = 0;
const boundaryChip = document.getElementById('boundary-chip')!;
let boundaryHit = false;

const boundaryWarning = document.getElementById('boundary-warning')!;
function setBoundary(hit: boolean) {
    boundaryHit = hit;
    boundaryChip.textContent = hit ? 'BOUNDARY REACHED' : 'BOUNDARY CLEAR';
    boundaryChip.dataset['kind'] = hit ? 'warn' : 'ok';
    boundaryWarning.hidden = !hit;
}

const panel = createPanel(
    document.getElementById('panel-sections')!,
    document.getElementById('panel-actions')!,
    prm,
    {
        recompute: () => void recompute(),
        setOxygenVisible: (v) => { view.setOxygenVisible(v); hud.setOxygenKeyVisible(v); },
        setVesselsVisible: (v) => { view.setVesselsVisible(v) },
        setCellsTransparent: (v) => { view.setCellsTransparent(v); },
        run: () => toggleRun(),
    },
);

let busy = false;
async function recompute() {
    if (busy) return;
    busy = true;
    running = false;
    panel.setRunning(false);
    panel.setBusy(true);
    hud.setStatus('COMPUTING O₂…', 'busy');
    // paint status before blocking solve
    await new Promise<void>((r) => requestAnimationFrame(() => setTimeout(r, 0)));

    g.resetCells(prm.p0);
    g.placeVessels(prm.vesselDensity, makeRng(prm.seed, STREAM.VESSELS), prm.pBlood);
    const r = relaxOxygen(g, prm);
    seedTumor(g);
    setBoundary(false);
    cells = createCells(g, prm, makeRng(prm.seed, STREAM.DIVISION), makeRng(prm.seed, STREAM.IMMUNE));
    console.log('relax', r);

    view.setVessels();
    view.setCells();
    view.setField(prm.pBlood);
    hud.setLegendMax(prm.pBlood);
    hud.update(0, g.countStates());
    hud.setStatus(r.converged ? 'O₂ STEADY STATE' : 'NOT CONVERGED', r.converged ? 'ok' : 'warn');
    panel.setBusy(false);
    panel.setLocked(false);
    busy = false;
}

function toggleRun() {
    if (busy || !cells) return;
    const c = g.countStates();
    if (!running && c.proliferating + c.quiescent + c.necrotic === 0) return; // extinct
    running = !running;
    panel.setRunning(running);
    if (running) {
        panel.setLocked(true);
        last = performance.now();
        acc = 0;
        requestAnimationFrame(tick);
    } else hud.setStatus('PAUSED', 'ok');
}

function tick(now: number) {
    if (!running || !cells) return;
    acc += Math.min(now - last, 100) / 1000 * BASE_TPS * prm.speed;
    last = now;
    if (acc < 1) { requestAnimationFrame(tick); return; }
    while (acc >= 1) { cells.step(); acc -= 1; }
    const r = relaxOxygen(g, prm); // warm start
    view.setCells();
    if (!boundaryHit && g.touchesBoundary()) setBoundary(true);
    view.setField(prm.pBlood);
    const c = g.countStates();

    hud.update(cells.time, c, cells.killed);
    if (c.proliferating + c.quiescent + c.necrotic === 0) {
        running = false;
        panel.setRunning(false);
        hud.setStatus('TUMOR CLEARED', 'warn');
        return;
    }
    hud.setStatus(r.converged ? 'RUNNING' : 'NOT CONVERGED', r.converged ? 'ok' : 'warn');
    requestAnimationFrame(tick);
}

void recompute();
