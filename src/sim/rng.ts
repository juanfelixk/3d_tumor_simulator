export type Rng = () => number;

export function mulberry32(seed: number): Rng {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

// independent streams derived from one user seed, so changing one subsystem (e.g. vessel density) doesn't shift the random sequence of another
export const STREAM = { VESSELS: 1, DIVISION: 2, IMMUNE: 3 } as const;

export function makeRng(seed: number, stream: number): Rng {
    return mulberry32((seed ^ Math.imul(stream, 0x9e3779b9)) >>> 0);
}

export function randInt(rng: Rng, n: number): number {
    return Math.floor(rng() * n);
}