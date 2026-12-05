// Headless dataset generator.
// npx tsx scripts/generate.ts --runs 100 --out data
// Parallel:
//   npx tsx scripts/generate.ts --start 0  --count 25 &
//   npx tsx scripts/generate.ts --start 25 --count 25 &

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { DEFAULTS, AGGRESSIVENESS_OPTIONS, type Params } from '../src/sim/params.ts';
import { Grid } from '../src/sim/grid.ts';
import { relaxOxygen } from '../src/sim/oxygen.ts';
import { makeRng, STREAM } from '../src/sim/rng.ts';
import { createCells, seedTumor } from '../src/sim/cells.ts';

const SNAPSHOTS = 10;
const INTERVAL_H = 50;          // t = 0, 50, ..., 450 h
const VD_MIN = 0.01, VD_MAX = 0.04;
const CTL_FIXED = DEFAULTS.ctlDensity;
const MASTER_SEED = 20261127;

function arg(name: string, def: number | string): string {
    const i = process.argv.indexOf(`--${name}`);
    return i >= 0 && process.argv[i + 1] ? process.argv[i + 1]! : String(def);
}
const RUNS = Number(arg('runs', 100));
const START = Number(arg('start', 0));
const COUNT = Number(arg('count', RUNS - START));
const OUT = arg('out', 'data');
mkdirSync(OUT, { recursive: true });

// design table: A cycled, vessel density stratified per A
function design(): Array<{ A: number; vd: number; seed: number }> {
    const rng = makeRng(MASTER_SEED, 99);
    const nA = AGGRESSIVENESS_OPTIONS.length;
    const byA: number[][] = AGGRESSIVENESS_OPTIONS.map(() => []);
    for (let r = 0; r < RUNS; r++) byA[r % nA]!.push(r);
    const vd = new Array<number>(RUNS);
    for (const runs of byA) {
        const m = runs.length;
        const strata = Array.from({ length: m }, (_, i) => i);
        for (let i = m - 1; i > 0; i--) {
            const j = Math.floor(rng() * (i + 1));
            [strata[i], strata[j]] = [strata[j]!, strata[i]!];
        }
        runs.forEach((r, i) => { vd[r] = VD_MIN + (VD_MAX - VD_MIN) * (strata[i]! + rng()) / m; });
    }
    const used = new Set<number>();
    return Array.from({ length: RUNS }, (_, r) => {
        let seed: number;
        do { seed = 1 + Math.floor(rng() * 2_000_000_000); } while (used.has(seed));
        used.add(seed);
        return { A: AGGRESSIVENESS_OPTIONS[r % nA]!, vd: vd[r]!, seed };
    });
}

function runOne(r: number, d: { A: number; vd: number; seed: number }): void {
    const prm: Params = { ...DEFAULTS, aggressiveness: d.A, vesselDensity: d.vd, ctlDensity: CTL_FIXED, seed: d.seed };
    const g = new Grid(prm);
    const t0 = Date.now();

    // redraw layout until the seed voxel can proliferate
    let init = { steps: 0, maxDelta: 0, converged: false };
    let layoutRedraws = 0;
    for (;;) {
        g.resetCells(prm.p0);
        g.placeVessels(prm.vesselDensity, makeRng(prm.seed, STREAM.VESSELS), prm.pBlood);
        init = relaxOxygen(g, prm);
        const c0 = seedTumor(g);
        if (c0 >= 0 && g.p[c0]! >= prm.pProliferating) break;
        if (++layoutRedraws > 200) throw new Error(`run ${r}: no viable layout after 200 redraws`);
        prm.seed = 1 + Math.floor(makeRng(d.seed + layoutRedraws, 98)() * 2_000_000_000);
    }
    const cells = createCells(g, prm, makeRng(prm.seed, STREAM.DIVISION), makeRng(prm.seed, STREAM.IMMUNE));

    const N = g.N;
    const buf = new Uint8Array((SNAPSHOTS + 1) * N);
    const times: number[] = [];
    const counts: Array<{ proliferating: number; quiescent: number; necrotic: number }> = [];
    let boundaryHitAt: number | null = null;
    let extinctAt: number | null = null;
    let notConverged = init.converged ? 0 : 1;
    const ticksPerSnap = Math.round(INTERVAL_H / prm.cellTickHours);

    for (let s = 0; s < SNAPSHOTS; s++) {
        if (s > 0) {
            for (let k = 0; k < ticksPerSnap; k++) {
                cells.step();
                // one relaxation per tick
                if (extinctAt === null && !relaxOxygen(g, prm).converged) notConverged++;
            }
        }
        buf.set(g.state, s * N);
        times.push(cells.time);
        const c = g.countStates();
        counts.push(c);
        if (boundaryHitAt === null && g.touchesBoundary()) boundaryHitAt = cells.time;
        if (extinctAt === null && c.proliferating + c.quiescent + c.necrotic === 0) extinctAt = cells.time;
    }
    buf.set(g.vessel, SNAPSHOTS * N);

    let vesselVoxels = 0;
    for (let c = 0; c < N; c++) vesselVoxels += g.vessel[c]!;

    const name = `run_${String(r).padStart(3, '0')}`;
    writeFileSync(join(OUT, `${name}.bin`), buf);
    writeFileSync(join(OUT, `${name}.json`), JSON.stringify({
        run: r, grid: [g.Nx, g.Ny, g.Nz], snapshots: SNAPSHOTS, intervalHours: INTERVAL_H,
        times, counts,
        aggressiveness: d.A, vesselDensityTarget: d.vd, vesselDensityActual: vesselVoxels / N,
        ctlDensity: CTL_FIXED, seed: prm.seed, designSeed: d.seed, layoutRedraws,
        boundaryHitAt, extinctAt, killed: cells.killed, notConvergedRelaxations: notConverged,
        initialRelaxSteps: init.steps,
    }, null, 1));

    const last = counts[counts.length - 1]!;
    console.log(`${name}  A=${d.A}  vd=${(d.vd * 100).toFixed(2)}%  cells@${times.at(-1)}h=${last.proliferating + last.quiescent + last.necrotic}` +
        `  redraws=${layoutRedraws}  kills=${cells.killed}  boundary=${boundaryHitAt ?? '-'}  extinct=${extinctAt ?? '-'}  ${((Date.now() - t0) / 1000).toFixed(1)}s`);
}

const table = design();
for (let r = START; r < Math.min(RUNS, START + COUNT); r++) runOne(r, table[r]!);