export const CELL_STATE = {
    EMPTY: 0,
    PROLIFERATING: 1,
    QUIESCENT: 2,
    NECROTIC: 3,
} as const;
export type CellState = (typeof CELL_STATE)[keyof typeof CELL_STATE];
export const F_QUIESCENT = 0.2;

export const AGGRESSIVENESS_OPTIONS = [0.6, 1.1, 2.0] as const;

export interface Params {
    // grid
    Nx: number; Ny: number; Nz: number;
    h: number; // cm

    // oxygen field
    D: number; // cm^2/s
    pBlood: number; // mmHg
    alpha: number; // cm^3 per cm^3 of O2 per mmHg
    p0: number; // mmHg
    vesselDensity: number;

    // consumption
    qMax: number; // mmHg/s
    qHealthy: number; // mmHg/s
    Km: number; // mmHg
    f: number; // proliferating = 1, quiescent = 0.2 (Gerlee & Anderson, 2010), necrotic/empty = 0

    // cell-state thresholds
    pNecrotic: number; // mmHg
    pProliferating: number; // mmHg
    pResume: number; // mmHg
    tQuiescent: number; // hours
    tNecrosis: number; // hours
    tResume: number; // hours

    // growth
    tDivision: number; // hours
    aggressiveness: number; // multiplier, 0.6, 1.1, 2.0

    // immune
    killProb: number; // per contact
    hitFreq: number; // contacts/h 
    nonExposedFactor: number;
    immuneMinCells: number; // min cells before immune killing starts
    ctlDensity: number;

    // numerics
    cellTickHours: number; // tick per hour
    dtSafety: number;
    steadyTol: number;
    seed: number;
    speed: number;
}

export const DEFAULTS: Params = {
    Nx: 48, Ny: 48, Nz: 48,
    h: 20e-4, // (Carballo-Pacheco et al., 2020)

    D: 2e-5, // (Lagerlof & Bernhardt, 2016)
    pBlood: 40, // (Lagerlof & Bernhardt, 2016)
    alpha: 3.1e-5, // (Secomb et al., 2013)
    p0: 0,
    vesselDensity: 0.03, // tune, (Kahawara et al., 2020; Truslow & Tien, 2011)

    qMax: 15, // (Lagerlof & Bernhardt, 2016)
    qHealthy: 10, // (Taylor & Létourneau, 2024)
    Km: 1, // (Lagerlof & Bernhardt, 2016)
    f: 1, 

    pNecrotic: 10,
    pProliferating: 14,
    pResume: 20,
    tQuiescent: 24,
    tNecrosis: 48,
    tResume: 24,

    tDivision: 33,
    aggressiveness: 1.1,

    killProb: 0.05,
    hitFreq: 1.2,
    nonExposedFactor: 1/250,
    immuneMinCells: 10, // tune
    ctlDensity: 0.10,

    cellTickHours: 0.25, // 15 mins
    dtSafety: 0.95, // tune
    steadyTol: 1e-3, // tune
    seed: 1,
    speed: 1,
};

// forward euler stability, (Langtangen & Linge, 2017)
export function maxStableDt(p: Params): number {
    return 1 / ((6 * p.D) / (p.h * p.h) + p.qMax / p.Km);
}

export function oxygenDt(p: Params): number {
    return p.dtSafety * maxStableDt(p);
}

// h to s
export const HOUR = 3600;

export const BASE_TPS = 10;