export type RGB = [number, number, number];

export interface Palette {
    o2Stops: RGB[];
    proliferating: RGB;
    quiescent: RGB;
    necrotic: RGB;
    vessel: RGB;
}

// CSS color -> sRGB via 1x1 canvas
let probe: CanvasRenderingContext2D | null = null;
function readToken(name: string): RGB {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    if (!probe) {
        const c = document.createElement('canvas');
        c.width = c.height = 1;
        probe = c.getContext('2d', { willReadFrequently: true });
    }
    if (!probe) return [1, 1, 1];
    probe.clearRect(0, 0, 1, 1);
    probe.fillStyle = value;
    probe.fillRect(0, 0, 1, 1);
    const d = probe.getImageData(0, 0, 1, 1).data;
    return [(d[0] ?? 255) / 255, (d[1] ?? 255) / 255, (d[2] ?? 255) / 255];
}

let cache: Palette | null = null;
export function getPalette(): Palette {
    if (!cache) {
        cache = {
            o2Stops: ['--o2-0', '--o2-1', '--o2-2', '--o2-3', '--o2-4'].map(readToken),
            proliferating: readToken('--tone-proliferating'),
            quiescent: readToken('--tone-quiescent'),
            necrotic: readToken('--tone-necrotic'),
            vessel: readToken('--tone-vessel'),
        };
    }
    return cache;
}

/** Writes the sRGB color for t in [0,1] into out. */
export function o2Color(t: number, out: RGB): void {
    const stops = getPalette().o2Stops;
    const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
    const i = Math.min(Math.floor(x), stops.length - 2);
    const f = x - i;
    const a = stops[i]!, b = stops[i + 1]!;
    out[0] = a[0] + (b[0] - a[0]) * f;
    out[1] = a[1] + (b[1] - a[1]) * f;
    out[2] = a[2] + (b[2] - a[2]) * f;
}
