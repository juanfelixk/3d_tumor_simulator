import type { Params } from './params.ts';
import { CELL_STATE } from './params.ts';

export class Grid {
    readonly Nx: number;
    readonly Ny: number;
    readonly Nz: number;
    readonly N: number;
    readonly h: number;

    // oxygen (double buffer)
    p: Float32Array;
    pNext: Float32Array;

    // cells
    readonly state: Uint8Array;
    readonly vessel: Uint8Array;
    vesselLinks: number[] = [];
    readonly age: Float32Array;
    readonly tLow: Float32Array;
    readonly tNec: Float32Array;
    readonly tRec: Float32Array;
    readonly updated: Uint8Array;

    // 6 neighbors per voxel: [-x, +x, -y, +y, -z, +z]
    readonly nbr: Int32Array;
    // 1 if real voxel, 0 if wall
    readonly nbrValid: Uint8Array;

    constructor(prm: Params) {
        this.Nx = prm.Nx;
        this.Ny = prm.Ny;
        this.Nz = prm.Nz;
        this.N = prm.Nx * prm.Ny * prm.Nz;
        this.h = prm.h;

        const N = this.N;
        this.p = new Float32Array(N);
        this.pNext = new Float32Array(N);
        this.state = new Uint8Array(N);
        this.vessel = new Uint8Array(N);
        this.age = new Float32Array(N);
        this.tLow = new Float32Array(N);
        this.tNec = new Float32Array(N);
        this.tRec = new Float32Array(N);
        this.updated = new Uint8Array(N);
        this.nbr = new Int32Array(6 * N);
        this.nbrValid = new Uint8Array(6 * N);

        this.buildNeighbors();
    }

    idx(i: number, j: number, k: number): number {
        return i + this.Nx * (j + this.Ny * k);
    }

    private buildNeighbors(): void {
        const { Nx, Ny, Nz } = this;
        const offsets: Array<[number, number, number]> = [
            [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1],
        ];
        for (let k = 0; k < Nz; k++) {
            for (let j = 0; j < Ny; j++) {
                for (let i = 0; i < Nx; i++) {
                    const c = this.idx(i, j, k);
                    for (let n = 0; n < 6; n++) {
                        const [di, dj, dk] = offsets[n]!;
                        const ni = i + di, nj = j + dj, nk = k + dk;
                        const inside = ni >= 0 && ni < Nx && nj >= 0 && nj < Ny && nk >= 0 && nk < Nz;
                        this.nbr[6 * c + n] = inside ? this.idx(ni, nj, nk) : c;
                        this.nbrValid[6 * c + n] = inside ? 1 : 0;
                    }
                }
            }
        }
    }

    // clear cells
    resetCells(p0: number): void {
        this.state.fill(CELL_STATE.EMPTY);
        this.age.fill(0);
        this.tLow.fill(0);
        this.tNec.fill(0);
        this.tRec.fill(0);
        this.updated.fill(0);
        this.p.fill(p0);
        this.pNext.fill(p0);
    }

    // place random vessels
    placeVessels(density: number, rng: () => number, pBlood: number): void {
        this.vessel.fill(0);
        this.vesselLinks = [];
        const { Nx: L, Ny, Nz } = this;
        const target = Math.round(density * this.N);
        const U = (lo: number, hi: number) => lo + rng() * (hi - lo);                 // float in [lo, hi]
        const I = (lo: number, hi: number) => lo + Math.floor(rng() * (hi - lo + 1)); // int in [lo, hi]
        const cl = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.round(v)));

        // per-reseed randomness
        const pDead = U(0.4, 0.8);                      // fraction ending early
        const minD = U(0.5, 0.8) / Math.sqrt(density);  // min spacing between vessel starts

        let placed = 0;
        const trace = (pts: number[][]): number[][] => {
            const out: number[][] = [];
            let prev = -1;
            for (let s = 0; s < pts.length - 1; s++) {
                const P = pts[s]!, Q = pts[s + 1]!;
                const steps = Math.max(Math.abs(Q[0]! - P[0]!), Math.abs(Q[1]! - P[1]!), Math.abs(Q[2]! - P[2]!));
                for (let t = s === 0 ? 0 : 1; t <= steps; t++) {
                    const f = steps === 0 ? 0 : t / steps;
                    const q = [0, 1, 2].map(i => Math.round(P[i]! + (Q[i]! - P[i]!) * f));
                    const c = this.idx(q[0]!, q[1]!, q[2]!);
                    if (c === prev) continue;
                    if (!this.vessel[c]) { this.vessel[c] = 1; placed++; }
                    if (prev >= 0) this.vesselLinks.push(prev, c);
                    prev = c;
                    out.push(q);
                }
            }
            return out;
        };

        const seeds: number[][] = [];
        const byX: number[][][] = [];   // byX[vessel][x] = [x, y, z]

        // add vessels until target density
        while (placed < target) {
            let s: number[] | null = null;
            for (let t = 0; t < 200 && !s; t++) {
                const p = [rng() * Ny, rng() * Nz];
                if (seeds.every(q => Math.hypot(q[0]! - p[0]!, q[1]! - p[1]!) >= minD)) s = p;
            }
            if (!s) break;               // no room left
            seeds.push(s);

            // main vessel along x
            const drift = U(0, 5), jitter = U(0, 2.5);
            const y1 = s[0]! + U(-drift, drift), z1 = s[1]! + U(-drift, drift);
            const ym = (s[0]! + y1) / 2 + U(-jitter, jitter), zm = (s[1]! + z1) / 2 + U(-jitter, jitter);
            const xe = rng() < pDead ? Math.floor(L * U(0.35, 0.9)) : L - 1;
            const path = trace([
                [0, cl(s[0]!, Ny), cl(s[1]!, Nz)],
                [xe >> 1, cl(ym, Ny), cl(zm, Nz)],
                [xe, cl(y1, Ny), cl(z1, Nz)],
            ]);
            const row: number[][] = new Array(L);
            for (const q of path) row[q[0]!] = q;
            byX.push(row);

            // random branches
            const nBr = I(0, 3);
            for (let b = 0; b < nBr; b++) {
                const x0 = I(2, Math.max(2, L - 8));
                const P = row[x0];
                if (!P) continue;
                let sy = 0, sz = 0;
                while (!sy && !sz) { sy = I(-1, 1); sz = I(-1, 1); }
                const D = I(2, 7);                              // diagonal divergence
                const x1 = Math.min(L - 1, x0 + D);
                const yb = cl(P[1]! + sy * D, Ny), zb = cl(P[2]! + sz * D, Nz);
                const pts = [P, [x1, yb, zb]];
                const xb = rng() < pDead ? I(Math.min(x1 + 3, L - 1), L - 1) : L - 1;
                if (xb > x1) pts.push([xb, yb, zb]);
                trace(pts);
            }
        }

        // short bridges to nearest vessel
        for (let i = 0; i < byX.length; i++) {
            const nBridge = I(0, 3);
            for (let b = 0; b < nBridge; b++) {
                const x0 = I(0, Math.max(0, L - 7));
                const P = byX[i]![x0];
                if (!P) continue;
                let best = -1, bd = Infinity;
                for (let j = 0; j < byX.length; j++) {
                    const Q = byX[j]![x0];
                    if (j === i || !Q) continue;
                    const d = Math.hypot(Q[1]! - P[1]!, Q[2]! - P[2]!);
                    if (d < bd) { bd = d; best = j; }
                }
                if (best < 0 || bd > 2 * minD) continue;
                const x1 = x0 + Math.max(2, Math.round(bd));
                const Q2 = x1 < L ? byX[best]![x1] : undefined;
                if (Q2) trace([P, Q2]);
            }
        }
        this.applyVessels(pBlood);
    }

    // maintain pO2 at vessels
    applyVessels(pBlood: number): void {
        for (let c = 0; c < this.N; c++) {
            if (this.vessel[c]) {
                this.p[c] = pBlood;
                this.pNext[c] = pBlood;
            }
        }
    }

    // set next voxel
    swapOxygen(): void {
        const t = this.p;
        this.p = this.pNext;
        this.pNext = t;
    }

    // counter
    countStates(): { proliferating: number; quiescent: number; necrotic: number } {
        let a = 0, b = 0, c = 0;
        for (let i = 0; i < this.N; i++) {
            const s = this.state[i];
            if (s === CELL_STATE.PROLIFERATING) a++;
            else if (s === CELL_STATE.QUIESCENT) b++;
            else if (s === CELL_STATE.NECROTIC) c++;
        }
        return { proliferating: a, quiescent: b, necrotic: c };
    }

    touchesBoundary(): boolean {
        for (let c = 0; c < this.N; c++) {
            if (this.state[c] === CELL_STATE.EMPTY) continue;
            for (let d = 0; d < 6; d++) {
                if (!this.nbrValid[6 * c + d]) return true;
            }
        }
        return false;
    }
}