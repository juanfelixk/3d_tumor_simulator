import type { Params } from './params.ts';
import { CELL_STATE } from './params.ts';
import type { Grid } from './grid.ts';

const { EMPTY, PROLIFERATING, QUIESCENT, NECROTIC } = CELL_STATE;

function clearCell(g: Grid, c: number): void {
    g.state[c] = EMPTY;
    g.age[c] = 0; g.tLow[c] = 0; g.tNec[c] = 0; g.tRec[c] = 0;
}

function startCell(g: Grid, c: number): void {
    g.state[c] = PROLIFERATING;
    g.age[c] = 0; g.tLow[c] = 0; g.tNec[c] = 0; g.tRec[c] = 0;
}

// a free voxel = valid, empty, not a vessel
const free = new Int32Array(6);
function pickFreeNeighbor(g: Grid, c: number, rng: () => number): number {
    let n = 0;
    for (let d = 0; d < 6; d++) {
        const k = 6 * c + d;
        if (!g.nbrValid[k]) continue;
        const q = g.nbr[k]!;
        if (g.state[q] === EMPTY && !g.vessel[q]) free[n++] = q;
    }
    return n ? free[Math.floor(rng() * n)]! : -1;
}

function isExposed(g: Grid, c: number): boolean {
    for (let d = 0; d < 6; d++) {
        const k = 6 * c + d;
        if (!g.nbrValid[k]) continue;
        const q = g.nbr[k]!;
        if (g.state[q] === EMPTY && !g.vessel[q]) return true;
    }
    return false;
}

// 1 proliferating cell at the non-vessel voxel nearest the domain center.
// p is left as-is: the field was already relaxed, so it holds the equilibrium value.
export function seedTumor(g: Grid): number {
    const cx = (g.Nx - 1) / 2, cy = (g.Ny - 1) / 2, cz = (g.Nz - 1) / 2;
    let best = -1, bd = Infinity;
    for (let k = 0; k < g.Nz; k++)
        for (let j = 0; j < g.Ny; j++)
            for (let i = 0; i < g.Nx; i++) {
                const c = g.idx(i, j, k);
                if (g.vessel[c]) continue;
                const d = (i - cx) ** 2 + (j - cy) ** 2 + (k - cz) ** 2;
                if (d < bd) { bd = d; best = c; }
            }
    if (best >= 0) startCell(g, best);
    return best;
}

export function createCells(g: Grid, prm: Params, rngCell: () => number, rngImmune: () => number) {
    const order = new Int32Array(g.N);
    const kills: number[] = [];
    let time = 0;          // hours
    let immuneClock = 0;   // hours since last immune event
    let killed = 0;

    function updateCells(dt: number): void {
        const { p, state, age, tLow, tNec, tRec, updated } = g;
        const tDiv = prm.tDivision / prm.aggressiveness;

        // snapshot occupied voxels, shuffled so growth has no scan-order bias
        updated.fill(0);
        let n = 0;
        for (let c = 0; c < g.N; c++) if (state[c] !== EMPTY) order[n++] = c;
        for (let i = n - 1; i > 0; i--) {
            const j = Math.floor(rngCell() * (i + 1));
            const t = order[i]!; order[i] = order[j]!; order[j] = t;
        }

        for (let m = 0; m < n; m++) {
            const c = order[m]!;
            if (updated[c]) continue;
            const s = state[c]!;
            if (s === NECROTIC) continue; // irreversible
            const pc = p[c]!;

            tNec[c] = (pc < prm.pNecrotic && s === QUIESCENT) ? tNec[c]! + dt : 0;
            tLow[c] = (pc < prm.pProliferating) ? tLow[c]! + dt : 0;
            tRec[c] = (pc > prm.pResume) ? tRec[c]! + dt : 0;

            if (s === QUIESCENT && tNec[c]! >= prm.tNecrosis) state[c] = NECROTIC;
            else if (s === PROLIFERATING && tLow[c]! >= prm.tQuiescent) state[c] = QUIESCENT; // age paused, not reset
            else if (s === QUIESCENT && tRec[c]! >= prm.tResume) state[c] = PROLIFERATING;

            if (state[c] === PROLIFERATING && pc >= prm.pProliferating) {
                age[c] = age[c]! + dt;
                if (age[c]! >= tDiv) {
                    const q = pickFreeNeighbor(g, c, rngCell);
                    if (q >= 0) {
                        startCell(g, c);
                        startCell(g, q);
                        updated[q] = 1;
                    } // blocked: age keeps accumulating and division retries next tick
                }
            }
        }
    }

    function immuneEvent(): void {
        let alive = 0;
        for (let c = 0; c < g.N; c++) if (g.state[c] !== EMPTY) alive++;
        if (alive < prm.immuneMinCells) return;

        const base = prm.killProb * prm.ctlDensity;
        kills.length = 0;
        // decide against the pre-event configuration, then apply
        for (let c = 0; c < g.N; c++) {
            if (g.state[c] === EMPTY) continue;
            const pk = Math.min(1, base * (isExposed(g, c) ? 1 : prm.nonExposedFactor));
            if (rngImmune() < pk) kills.push(c);
        }
        for (const c of kills) clearCell(g, c);
        killed += kills.length;
    }

    return {
        get time() { return time; },
        get killed() { return killed; },
        reset() { time = 0; immuneClock = 0; killed = 0; },
        step(): void {
            const dt = prm.cellTickHours;
            updateCells(dt);
            immuneClock += dt;
            const period = 1 / prm.hitFreq;
            while (immuneClock >= period) { immuneEvent(); immuneClock -= period; }
            time += dt;
        },
    };
}
export type Cells = ReturnType<typeof createCells>;