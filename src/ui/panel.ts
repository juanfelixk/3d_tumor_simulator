import type { Params } from '../sim/params.ts';
import { AGGRESSIVENESS_OPTIONS } from '../sim/params.ts';
import { DEFAULTS } from '../sim/params.ts';

export interface PanelHandlers {
    recompute(): void;
    run(): void;
    setOxygenVisible(v: boolean): void;
    setVesselsVisible(v: boolean): void;
    setCellsTransparent(v: boolean): void;
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, html?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}

interface RangeOpts {
  label: string; 
  unit: string;
  min: number; max: number; step: number; value: number;
  scale?: number; decimals?: number;          // display = value * scale
  minLabel: string; maxLabel: string;
  onInput?: (v: number) => void;
  onCommit?: (v: number) => void;
}

function rangeRow(o: RangeOpts): { el: HTMLElement; set(v: number): void; setDisabled(d: boolean): void } {
  const scale = o.scale ?? 1, dec = o.decimals ?? 0;
  const row = el('div');
  const head = el('div', 'parameter-head');
  const valueEl = el('span', 'parameter-value');
  head.append(el('span', 'parameter-name', o.label), valueEl);

  const input = el('input', 'parameter-range');
  input.type = 'range';
  input.min = String(o.min); input.max = String(o.max); input.step = String(o.step);
  input.value = String(o.value);
  input.setAttribute('aria-label', o.label);

  const paint = () => {
    const v = Number(input.value);
    valueEl.innerHTML = `${(v * scale).toFixed(dec)} <span class="parameter-unit">${o.unit}</span>`;
    input.style.setProperty('--progress', `${((v - o.min) / (o.max - o.min)) * 100}%`);
  };
  input.addEventListener('input', () => { paint(); o.onInput?.(Number(input.value)); });
  input.addEventListener('change', () => o.onCommit?.(Number(input.value)));
  paint();

  const bounds = el('div', 'range-bounds');
  bounds.append(el('span', undefined, o.minLabel), el('span', undefined, o.maxLabel));
  row.append(head, input, bounds);
  return { 
    el: row, 
    set(v) { input.value = String(v); paint(); },
    setDisabled(d) { input.disabled = d; },
  };
}

function switchRow(name: string, sub: string, checked: boolean, onChange: (v: boolean) => void): HTMLElement {
  const row = el('div', 'switch-row');
  const text = el('div');
  text.append(el('span', 'switch-name', name), el('span', 'switch-sub', sub));
  const label = el('label', 'switch');
  const input = el('input');
  input.type = 'checkbox'; input.checked = checked;
  input.setAttribute('role', 'switch'); input.setAttribute('aria-label', name);
  input.addEventListener('change', () => onChange(input.checked));
  label.append(input, el('span', 'switch-track'));
  row.append(text, label);
  return row;
}

function setSwitch(row: HTMLElement, v: boolean): void {
  row.querySelector<HTMLInputElement>('input')!.checked = v;
}

function section(title: string): { root: HTMLElement, body: HTMLElement} {
  const root = el('div');
  root.append(el('div', 'divider'));
  root.append(el('div', 'group-label', `<span>${title}</span>`));
  const body = el('div', 'parameter-list');
  root.append(body);
  return { root, body };
}

export function createPanel(sections: HTMLElement, actions: HTMLElement, prm: Params, h: PanelHandlers) {
    const recompute = () => h.recompute();

    const oxy = section('Oxygen Field');
    const vd = rangeRow({
        label: 'Vessel density', 
            unit: '%', 
            min: 0.01, 
            max: 0.04, 
            step: 0.005, 
            value: prm.vesselDensity,
            scale: 100, 
            decimals: 1, 
            minLabel: '1%', 
            maxLabel: '4%', 
            onInput: (v) => (prm.vesselDensity = v), 
            onCommit: recompute 
    });
    oxy.body.append(vd.el);

    const bio = section('Tumor Biology');
    const aggr = el('div');
    const aggrHead = el('div', 'parameter-head');
    const aggrVal = el('span', 'parameter-value');
    aggrHead.append(el('span', 'parameter-name', 'Aggressiveness'), aggrVal);
    const seg = el('div', 'segmented');
    const paintAggr = () => {
        aggrVal.innerHTML = `${prm.aggressiveness} <span class="parameter-unit">x</span>`;
        seg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset['v']) === prm.aggressiveness)));
    };
    for (const v of AGGRESSIVENESS_OPTIONS) {
        const b = el('button', undefined, `${v}x`);
        b.type = 'button'; b.dataset['v'] = String(v);
        b.addEventListener('click', () => { prm.aggressiveness = v; paintAggr(); });
        seg.append(b);
    }
    aggr.append(aggrHead, seg);
    bio.body.append(aggr);

    const imm = section('Immune Strength');
    const im = rangeRow({
        label: 'Killer T Cell Density', 
            unit: '%', 
            min: 0.05, 
            max: 0.15, 
            step: 0.05,
            value: prm.ctlDensity,
            decimals: 0,
            scale: 100, 
            minLabel: '5%', 
            maxLabel: '15%', 
            onInput: (v) => (prm.ctlDensity = v) 
    });
    imm.body.append(im.el);

    const disp = el('div');
    disp.append(el('div', 'divider'), el('div', 'group-label', '<span>Display layers</span>'));
        const oxyRow: HTMLElement = switchRow('Oxygen distribution', 'Display oxygen distribution', true, (v) => {
        h.setOxygenVisible(v);
        if (v) {
            h.setCellsTransparent(false);
            setSwitch(transRow, false);
        }
    });
    const transRow: HTMLElement = switchRow('Transparent cells', 'Set tumor cell opacity to 0.7', false, (v) => {
        h.setCellsTransparent(v);
        if (v) {
            h.setOxygenVisible(false);
            setSwitch(oxyRow, false);
        }
    });
    disp.append(
        oxyRow,
        switchRow('Blood vessels', 'Display blood vessels', true, h.setVesselsVisible),
        transRow,
    );

    const sim = section('Simulation');
    const sp = rangeRow({
        label: 'Speed', unit: 'x',
        min: 1, max: 10, step: 1, value: prm.speed,
        minLabel: '1x', maxLabel: '10x',
        onInput: (v) => (prm.speed = v),
    });
    sim.body.append(sp.el);

    sections.append(oxy.root, bio.root, imm.root, disp, sim.root);
    paintAggr();

    // BUTTON SHOULD BE FOR RUNNING THE SIMULATION
    const run = el('button', 'btn btn-primary', 'Run Simulation');
    run.type = 'button';
    run.addEventListener('click', () => h.run());

    const reseed = el('button', 'btn btn-outline', // for reseed and reset all params to default
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-3-6.7L21 8M21 3v5h-5"/></svg> Reset');
    reseed.type = 'button';
    reseed.title = 'New random vessel layout and default parameters';
    reseed.setAttribute('aria-label', 'Reseed and reset parameters');
    reseed.addEventListener('click', () => {
        Object.assign(prm, DEFAULTS, { seed: 1 + Math.floor(Math.random() * 9999) });
        vd.set(prm.vesselDensity);
        im.set(prm.ctlDensity);
        sp.set(prm.speed);
        paintAggr();
        recompute();
    });
    actions.append(run, reseed);

    return {
        setBusy(b: boolean) {
            run.disabled = b;
            reseed.disabled = b;
        },
        setRunning(r: boolean) {
            run.textContent = r ? 'Pause Simulation' : 'Run Simulation';
        },
        setLocked(l: boolean) {
            vd.setDisabled(l);
        },
    };
}