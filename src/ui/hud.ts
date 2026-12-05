const $ = (id: string) => document.getElementById(id)!;

export type StatusKind = 'busy' | 'ok' | 'warn';

export function createHud() {
    const fmt = (n: number) => n.toLocaleString('en-US');
    return {
        update(timeH: number, c: { proliferating: number; quiescent: number; necrotic: number }, killed = 0) {
            $('hud-time').textContent = timeH.toFixed(1);
            $('hud-total').textContent = fmt(c.proliferating + c.quiescent + c.necrotic);
            $('hud-prolif').textContent = fmt(c.proliferating);
            $('hud-quiesc').textContent = fmt(c.quiescent);
            $('hud-necro').textContent = fmt(c.necrotic);
            $('hud-kills').textContent = fmt(killed);
        },
        setStatus(text: string, kind: StatusKind) {
            const chip = $('status-chip');
            chip.textContent = text;
            chip.dataset['kind'] = kind;
        },
        setLegendMax(pMax: number) { $('legend-max').textContent = String(pMax); },
        setOxygenKeyVisible(v: boolean) { $('oxygen-key').hidden = !v; },
    };
}
export type Hud = ReturnType<typeof createHud>;
