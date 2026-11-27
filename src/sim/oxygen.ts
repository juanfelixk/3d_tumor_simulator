import type { Params } from './params.ts';
import { CELL_STATE, oxygenDt } from './params.ts';
import type { Grid } from './grid.ts';
import { F_QUIESCENT } from './params.ts';

function tumorFactors(prm: Params): Float32Array {
    const t = new Float32Array(4);
    t[CELL_STATE.EMPTY] = 0;
    t[CELL_STATE.PROLIFERATING] = prm.f;
    t[CELL_STATE.QUIESCENT] = F_QUIESCENT * prm.f;
    t[CELL_STATE.NECROTIC] = 0;
    return t;
}

export function stepOxygen(g: Grid, prm: Params, dt: number, fTumor: Float32Array): number {
    const { p, pNext, nbr, state, vessel, N } = g;
    const coef = (prm.D * dt) / (g.h * g.h);
    const { qMax, qHealthy, Km, pBlood } = prm;
    let maxDelta = 0;

    for (let c = 0; c < N; c++) {
        if (vessel[c]) {
            pNext[c] = pBlood; // reset for vessel voxel
            continue;
        }
        const pc = p[c]!;
        const b = 6 * c;
        const lap = p[nbr[b]!]! + p[nbr[b + 1]!]! + p[nbr[b + 2]!]! + p[nbr[b + 3]!]! + p[nbr[b + 4]!]! + p[nbr[b + 5]!]! - 6 * pc;

        const s = state[c]!;
        const R = (s === CELL_STATE.EMPTY) ? qHealthy : qMax * (pc / (Km + pc)) * fTumor[s]!;

        let pn = pc + (coef * lap) - (dt * R); // calculate new p
        if (pn < 0) pn = 0; // prevents p < 0
        pNext[c] = pn;

        const d = Math.abs(pn - pc); 
        if (d > maxDelta) maxDelta = d; // to determine equilibrium state
    }

    g.swapOxygen(); // set next voxel
    return maxDelta; // to determine equilibrium state
}

export interface RelaxResult {
    steps: number;
    maxDelta: number;
    converged: boolean;
}

export function relaxOxygen(g: Grid, prm: Params, maxSteps = 200_000): RelaxResult {
    if (prm.dtSafety > 1) throw new Error('dtSafety must be <= 1 for stability'); // stability check
    const dt = oxygenDt(prm);
    const fTumor = tumorFactors(prm);
    let steps = 0;
    let maxDelta = Infinity;
    while (steps < maxSteps) {
        maxDelta = stepOxygen(g, prm, dt, fTumor);
        steps++;
        if (maxDelta < prm.steadyTol) return { steps, maxDelta, converged: true };
    }
    return { steps, maxDelta, converged: false };
}