# Tumor Growth Simulator

An interactive 3D simulation of how a tumor grows inside tissue, viewed in the browser.

The tissue is a 3D grid of small cubes. Blood vessels run through it and supply oxygen, which spreads outward and is used up by the cells around it. The tumor starts as a single cell in the center, and each tumor cell reacts to the oxygen it gets:

- **Enough oxygen:** the cell keeps dividing and the tumor grows.
- **Too little oxygen for a while:** the cell goes dormant and stops dividing. It wakes up again if oxygen comes back.
- **Very little oxygen for too long:** the cell dies.

Immune cells (killer T cells) also attack the tumor, mostly at its edges. You can change how dense the blood vessels are, how aggressive the tumor is and how strong the immune response is, then watch how the tumor develops.

The project also trains a machine learning model (a 3D U-Net) on many simulated tumors. Given a snapshot of the tumor and its blood vessels, the model predicts where the tumor will be some time later (up to about 19 days ahead). Its predictions are compared with two simple baselines: that the tumor doesn't change, or that it grows evenly in all directions.

Running a full simulation means stepping through thousands of small time steps. Once trained, the model jumps straight to any future time in a single pass, about 56 times faster than a default simulation run. On the test set it reaches a Dice overlap of **0.746**, compared with 0.320 for "no change" and 0.622 for "grows evenly". So it learns *where* the tumor grows, not only *how much*.

## Paper

**📄 [main.pdf](main.pdf): *3D Oxygen-Driven Tumor Growth Simulation and Spatial Prediction Using 3D U-Net***
Juan Felix Kusnadi, Muhammad Rafi Athallah, Nunung Nurul Qomariyah. Computer Science Department, School of Computing and Creative Arts, Bina Nusantara University.

This repository contains all the code and data behind [main.pdf](main.pdf), which explains the motivation, the related work and the results. This README covers how to run the code and the implementation details [main.pdf](main.pdf) leaves out. Section, figure and table numbers below (Section III-A, Fig. 3, Table II, …) refer to [main.pdf](main.pdf). Numbers in square brackets, such as [4], are its reference numbers (see [References](#references)).

Everything here runs on simulated data with generalized biological parameters. It is a research and teaching tool, not a clinical one.

## Contents

- [Run the simulator](#run-the-simulator)
- [Generate training data](#generate-training-data)
- [Train and evaluate the model](#train-and-evaluate-the-model)
- [Project layout](#project-layout)
- [How the simulation works](#how-the-simulation-works)
- [Parameters](#parameters)
- [Dataset](#dataset)
- [Prediction model](#prediction-model)
- [Evaluation](#evaluation)
- [Results](#results)
- [Limitations](#limitations)
- [References](#references)
- [Citation](#citation)

## Run the simulator

```
npm install
npm run dev
```

Open the link shown in the terminal. Use the side panel to change vessel density, tumor aggressiveness and immune strength, then press **Run Simulation**.

Fig. 2 in [main.pdf](main.pdf) shows the interface. The side panel controls:

- **Vessel density** (1–4 % of voxels): how many blood vessels there are.
- **Aggressiveness** $A$ (0.6, 1.1 or 2.0): how fast the tumor cells divide.
- **CTL density** (5–15 %): how strong the immune response is.
- **Layers:** show or hide the oxygen field and vessels, and make the tumor cells see-through.
- **Speed:** how fast the simulation plays.

Changing a setting rebuilds the vessel layout and recomputes the oxygen field before the tumor is seeded. The status chips show when oxygen has reached steady state (`O₂ STEADY STATE`) and when the tumor has reached the edge of the grid (`BOUNDARY REACHED`). After that point, growth is limited by the box itself, so results stop being meaningful. The stats panel shows simulated time, cell counts per state and total immune kills.

## Generate training data

```
npx tsx scripts/generate.ts --runs 100 --out data
```

- `--runs` sets how many simulations to generate. Each run saves two files (`run_XXX.bin` and `run_XXX.json`), so `--runs 100` gives 200 files.
- `--out` sets the folder the files are saved to.

To generate faster, split the runs across several terminals with `--start` (first run number) and `--count` (how many runs that terminal makes). For example:

```
npx tsx scripts/generate.ts --runs 100 --start 0  --count 50 --out data
npx tsx scripts/generate.ts --runs 100 --start 50 --count 50 --out data
```

> **Keep `--runs` the same in every terminal.** The list of parameters for each run (aggressiveness, vessel density, seed) is built from `--runs` and a fixed master seed. Terminals with different `--runs` values would make overlapping or inconsistent runs.

The 200-run dataset used in [main.pdf](main.pdf) is already in [data_200/](data_200/). It was made with `--runs 200`.

## Train and evaluate the model

```
pip install torch numpy pandas scipy
python ml/train.py --data data --out checkpoints
python ml/evaluate.py --data data --ckpt checkpoints
```

On a Mac, put `PYTORCH_ENABLE_MPS_FALLBACK=1` in front of the train command. Use `--data data_200` to train on the dataset included in the repo.

`train.py` options:

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 150 | Maximum number of epochs |
| `--patience` | 15 | Epochs without improvement before early stopping |
| `--batch` | 4 | Batch size |
| `--lr` | 1e-3 | Learning rate |
| `--base` | 16 | Channels in the first U-Net level |
| `--seed` | 0 | Sets the train/val/test split and weight initialization |
| `--workers` | 2 | Data loader worker processes |

If you stop training early (Ctrl-C), the best checkpoint is already saved. Run `ml/finalize.py` to pick the threshold τ and write `train_log.json`, which `evaluate.py` needs:

```
PYTORCH_ENABLE_MPS_FALLBACK=1 python ml/finalize.py --data data --ckpt checkpoints
```

Files written to the checkpoint folder:

| File | Written by | Contents |
|---|---|---|
| `split.json` | train | Run IDs in train / val / test |
| `best.pt` | train | Weights with the lowest validation loss |
| `history.json` | train | Train and validation BCE per epoch |
| `train_log.json` | train / finalize | Arguments, best validation BCE, chosen τ, validation Dice for every τ tried |
| `dilation_radii.json` | evaluate | Isotropic-baseline radius for each (A, Δt), fitted on training runs (`--refit-radii` refits it) |
| `test_pairs.csv` | evaluate | Metrics for every test pair and every method |
| `test_by_dt.csv` | evaluate | Metrics averaged per Δt |

## Project layout

- `src/sim/` – the simulation itself: the 3D grid, how oxygen spreads from blood vessels, and how tumor cells divide, go dormant, die or get killed by immune cells. `params.ts` holds all default settings.
  - `grid.ts` – voxel arrays, neighbor table, vessel layout generator.
  - `oxygen.ts` – finite-difference oxygen solver.
  - `cells.ts` – cellular automaton (state changes, division, immune killing, tumor seeding).
  - `rng.ts` – seeded random number generator with separate streams for each part of the model.
  - `params.ts` – parameters, stability limit for the time step.
- `src/render/` – draws the tumor, vessels and oxygen field in 3D.
- `src/ui/` – the side panel and on-screen readouts.
- `scripts/generate.ts` – runs the simulation without the browser and saves snapshots of the tumor over time, used as training data.
- `ml/` – the prediction model:
  - `train.py` trains the model on the generated data.
  - `evaluate.py` tests it on unseen runs and compares it with two simple baselines.
  - `finalize.py` finishes a training run that was stopped early.
  - `dataset.py`, `unet3d.py`, `metrics.py` and `baselines.py` are the supporting code those scripts use.
- `data_200/` – the 200-run dataset used in [main.pdf](main.pdf).
- `results/` – the graphs (`figures/`) and the tables behind them (`tables/`) (see [Figures and tables](#figures-and-tables)).

Stack: TypeScript, Vite and Three.js for the simulator; PyTorch for the model.

---

## How the simulation works

This section follows Section III-A (mathematical model) and Section III-B (simulation and parameters) of [main.pdf](main.pdf). It adds implementation details from the code that [main.pdf](main.pdf) does not cover.

### Domain

The tissue is a cube of $48 \times 48 \times 48$ voxels with spacing $h = 20$ µm, which is about one cell or one capillary diameter [22]. The whole box is 0.96 mm on each side. Each voxel stores:

- its oxygen partial pressure $p_{i,j,k}$ (mmHg),
- a tumor state: `EMPTY` (healthy tissue), `PROLIFERATING`, `QUIESCENT` or `NECROTIC`,
- a vessel flag,
- cell timers: division age, time spent below the quiescence threshold, time below the necrosis threshold, and time above the recovery threshold.

Arrays are flat, in x-fastest order: `idx = i + Nx·(j + Ny·k)`. A precomputed table holds the 6 face neighbors of every voxel.

### Oxygen: diffusion and consumption

Oxygen follows Fick's law with local consumption [3], [4], [17]. Henry's law ($c = \alpha p$) [11] lets the equation be written in partial pressure:

```math
\frac{\partial p}{\partial t} = D\,\nabla^2 p - R(p, S)
```

Tumor cells consume oxygen with Michaelis–Menten kinetics [4], [11]. Healthy tissue consumes at a constant rate. This is Eq. (1) in [main.pdf](main.pdf):

```math
R(p,S) = q_{\max}\,\frac{p}{K_m + p}\,f(S_\text{tumor}) + q_\text{healthy}\,f(S_\text{healthy})
```

| State | $f(S_\text{tumor})$ | $f(S_\text{healthy})$ |
|---|---|---|
| Empty (healthy tissue) | 0 | 1 |
| Proliferating | 1 | 0 |
| Quiescent | 0.2 (lower metabolism [3]) | 0 |
| Necrotic | 0 | 0 |

**Discretization** ([oxygen.ts](src/sim/oxygen.ts)): a 7-point central-difference Laplacian in space and explicit forward Euler in time [7]:

```math
p^{n+1}_{i,j,k} = p^n_{i,j,k} + \frac{D\Delta t}{h^2}\Big[\textstyle\sum_\text{6 nbrs} p^n - 6p^n_{i,j,k}\Big] - \Delta t\,R(p^n_{i,j,k}, S)
```

- **Stability.** Forward Euler needs $D\Delta t/h^2 \le 1/6$ and $q_{\max}\Delta t/K_m \le 1$. The code combines both into one bound, $\Delta t_{\max} = 1 / (6D/h^2 + q_{\max}/K_m) \approx 0.022\text{ s}$, and uses $0.95 \Delta t_{\max} \approx 0.021$ s (`maxStableDt`, `dtSafety` in [params.ts](src/sim/params.ts)). With these values, $D\Delta t/h^2 \approx 0.106$.
- **Vessels** are fixed sources (Dirichlet): every step resets them to $p_\text{blood} = 40$ mmHg.
- **Outer walls** are zero-flux (Neumann) [10]. A neighbor outside the grid is mapped to the voxel itself, so its term cancels in the Laplacian.
- **Non-negativity.** $p$ is clamped at 0, because the constant healthy-tissue consumption would otherwise push it below zero in starved regions.
- A double buffer (`p` / `pNext`) keeps every update in one step reading from the same time level.

**Quasi-steady oxygen.** Oxygen settles in seconds, while cells change over hours. So the solver does not advance oxygen alongside the cells in real time. Instead, `relaxOxygen` runs Euler steps until the largest per-voxel change in one step is below `steadyTol` = $10^{-3}$ mmHg (capped at 200,000 steps). This happens:

1. once at the start, from $p = 0$ everywhere except the vessels, before the tumor is seeded, and
2. after every cell tick (0.25 h) in the data generator, starting from the previous field. In the browser it runs once per animation frame after that frame's ticks.

Steps that fail to converge are counted (`notConvergedRelaxations` in each run's JSON). In the browser they show as `NOT CONVERGED`. This relaxation loop takes 95–97 % of the run time.

### Vessel layout

`Grid.placeVessels` ([grid.ts](src/sim/grid.ts)) draws a random, roughly parallel vascular network until the target fraction of voxels is vessel:

- Vessel start points on the $x = 0$ face are drawn with a minimum spacing of $\approx (0.5\text{–}0.8)/\sqrt{\text{density}}$ voxels.
- Each main vessel runs along $x$ through a jittered midpoint, with some drift in $y$ and $z$. A random 40–80 % of vessels end partway through the grid instead of reaching the far side.
- Each vessel gets 0–3 diagonal branches and 0–3 short bridges to its nearest neighbor vessel.

The vessel layout is fixed for the whole run: no angiogenesis.

### Cellular automaton

[cells.ts](src/sim/cells.ts) advances cells in ticks of $\Delta t_\text{cell} = 0.25$ h. Each tick visits the occupied voxels in a fresh random order (Fisher–Yates shuffle), so no direction is favored. For each living, non-necrotic cell with local oxygen $p$:

1. **Update timers.** Time below $p_\text{proliferating}$ (14 mmHg), time below $p_\text{necrotic}$ (10 mmHg, counted only while quiescent), and time above $p_\text{resume}$ (20 mmHg). A timer resets to 0 as soon as its condition stops holding.
2. **Change state.** The first rule that applies is used:
   - quiescent, below 10 mmHg for $T_\text{necrosis}$ = 48 h → **necrotic** (permanent);
   - proliferating, below 14 mmHg for $T_\text{quiescent}$ = 24 h → **quiescent**;
   - quiescent, above 20 mmHg for $T_\text{resume}$ = 24 h → **proliferating**.
3. **Divide.** A proliferating cell with $p \ge 14$ mmHg gains age $\Delta t_\text{cell}$. Quiescent cells keep their age but do not add to it. Once age reaches $T_\text{division}/A$ (33 h / A) [8], a random empty, non-vessel face neighbor is chosen. Parent and daughter both restart at age 0. The daughter is marked as already updated, so it cannot act again in the same tick. If no neighbor is free, division is retried on the next tick. Cells never push other cells aside.

The tumor starts as one proliferating cell in the non-vessel voxel closest to the center of the grid.

### Immune killing

Cytotoxic T cell (CTL) encounters happen 1.2 times per simulated hour. At each encounter, every tumor cell is killed with probability

```math
P = P_\text{kill}\cdot\rho_\text{CTL}\cdot E,\qquad E = \begin{cases}1 & \text{if the cell has an empty, non-vessel face neighbor}\\ 1/250 & \text{otherwise}\end{cases}
```

with $P_	ext{kill}$ = 5 % [15], an encounter rate of 1.2 per hour [16] and $\rho_\text{CTL}$ between 5 and 15 % [28]. Which cells die is decided for all cells first, and the kills are applied afterwards, so the order of visiting does not matter. A killed voxel turns back into healthy tissue. Immune killing only starts once the tumor has at least 10 cells (`immuneMinCells`). This is a modeling choice, not biology: it stops a newly seeded tumor from being wiped out immediately.

### Randomness and reproducibility

All randomness comes from `mulberry32`, a seeded generator. Vessel layout, cell division and immune killing each get their own stream, derived from one run seed (`makeRng(seed, STREAM.*)`). So changing, for example, the immune strength does not change the vessel layout for the same seed. The browser picks a random seed on load. The data generator derives every run's seed from a fixed master seed (`20261127`), so a dataset can be regenerated exactly.

## Parameters

This is Table I of [main.pdf](main.pdf), plus the numerical settings that only appear in the code. Defaults live in [src/sim/params.ts](src/sim/params.ts).

| Parameter | Value | Source |
|---|---|---|
| Grid | 48 × 48 × 48, $h$ = 20 µm | Carballo-Pacheco et al. [22] |
| Oxygen diffusion coefficient $D$ | 2 × 10⁻⁵ cm²/s | Lagerlöf & Bernhardt [4] |
| Vessel $pO_2$ | 40 mmHg | Lagerlöf & Bernhardt [4] |
| Oxygen solubility $\alpha$ | 3.1 × 10⁻⁵ cm³ O₂ / (cm³ tissue · mmHg) | Secomb et al. [11] |
| Vessel density | 1–4 % (default 3 %) | Kawahara et al. [5]; Truslow & Tien [23] |
| Healthy consumption $q_\text{healthy}$ | 10 mmHg/s | Taylor & Létourneau [17] |
| Max tumor consumption $q_{\max}$ | 15 mmHg/s | Lagerlöf & Bernhardt [4] |
| Half-max pressure $K_m$ | 1 mmHg | Lagerlöf & Bernhardt [4] |
| Quiescent metabolic factor | 0.2 | Gerlee & Anderson [3] |
| Necrosis threshold $p_\text{necrotic}$ | 10 mmHg | Lee et al. [24] |
| Proliferation threshold $p_\text{proliferating}$ | 14 mmHg | Azevedo et al. [9] |
| Recovery threshold $p_\text{resume}$ | 20 mmHg | Ho et al. [14] |
| Time to quiescence $T_\text{quiescent}$ | 24 h | Laham et al. [18]; Peng et al. [19] |
| Time to necrosis $T_\text{necrosis}$ | 48 h | Celora et al. [12] |
| Recovery duration $T_\text{resume}$ | 24 h | Menegakis et al. [13]; Peixoto et al. [25] |
| Baseline division time $T_\text{division}$ | 33 h | NCI-60 cell lines [26]; Chen et al. [27] |
| Aggressiveness $A$ | 0.6, 1.1, 2.0 (default 1.1) | Miller et al. [8] |
| Kill probability per CTL $P_\text{kill}$ | 5 % | Weigelin et al. [15] |
| CTL density $\rho_\text{CTL}$ | 5–15 % (default 10 %) | Song et al. [28] |
| Immune encounter frequency | 1.2 / h | Halle et al. [16] |
| Exposure factor, buried cells | 1/250 | Section III-A |
| Min. cells before immune killing | 10 | modeling choice (Section III-B) |
| Cell tick | 0.25 h | code only |
| Oxygen time step safety factor | 0.95 × stability limit | code only |
| Oxygen steady-state tolerance | 10⁻³ mmHg / step | code only |

## Dataset

This section covers Section III-C of [main.pdf](main.pdf), plus the run design and file format from the code.

### Run design ([scripts/generate.ts](scripts/generate.ts))

- 200 runs. Aggressiveness cycles through 0.6 / 1.1 / 2.0 (`run % 3`).
- Within each aggressiveness level, vessel density is spread evenly over [1 %, 4 %]: the range is split into equal bins, each run gets one bin, and the value is drawn uniformly inside it. Every level therefore covers the whole density range.
- CTL density is fixed at 10 % to reduce noise.
- Each run has its own seed, which sets its vessel layout, divisions and kills.
- **Viable start.** If the center voxel ends up with less than 14 mmHg once oxygen has settled, the seed could never divide. In that case the vessel layout is redrawn with a new seed, up to 200 times. Each run's JSON records the number of redraws (`layoutRedraws`).
- A snapshot is saved every 50 h, which gives 10 snapshots ($t$ = 0, 50, …, 450 h). [main.pdf](main.pdf) describes the cap as 500 h. In practice, the last snapshot, and the end of each run, is at 450 h. The length is capped so that tumors mostly stay clear of the grid edges.

### File format

`run_XXX.bin` is raw `uint8` data, 11 × 48³ bytes: the 10 state snapshots (0 = empty, 1 = proliferating, 2 = quiescent, 3 = necrotic) followed by the vessel mask. In NumPy, reshape to `(s, Nz, Ny, Nx)`.

`run_XXX.json` holds the metadata: `grid`, `snapshots`, `intervalHours`, `times`, `counts` (per-state counts for each snapshot), `aggressiveness`, `vesselDensityTarget` / `vesselDensityActual`, `ctlDensity`, `seed` / `designSeed`, `layoutRedraws`, `boundaryHitAt`, `extinctAt`, `killed`, `notConvergedRelaxations` and `initialRelaxSteps`.

### Training pairs ([ml/dataset.py](ml/dataset.py))

Any snapshot at time $t$ can be paired with any later snapshot $t + \Delta t$ of the same run. That gives $\binom{10}{2} = 45$ pairs per run, with $\Delta t \in \lbrace 50, 100, \dots, 450 \rbrace$ h. Training on pairs instead of whole time series means the model does not depend on a fixed start time or sequence length, and each run yields many more samples.

**Split.** Runs are split 70 / 15 / 15, separately within each aggressiveness level (seed 0). All pairs from one run stay in the same set, so the model is always tested on vessel layouts it has never seen. With 200 runs this gives 140 / 30 / 30 runs and 6,300 / 1,350 / 1,350 pairs.

**Input** (8 channels × 48³):

| Channel | Contents |
|---|---|
| 0–3 | One-hot cell state at $t$ |
| 4 | Vessel mask |
| 5 | Aggressiveness, min-max scaled from [0.6, 2.0] to [0, 1] (constant channel) |
| 6 | Target vessel density, scaled from [0.01, 0.04] (constant channel) |
| 7 | $\Delta t / 450$ h (constant channel) |

**Target:** a binary map of whether each voxel holds a tumor cell of any state at $t + \Delta t$.

**Mask:** vessel voxels can never hold a tumor, so they are left out of the loss and all metrics.

**Augmentation (training only):** the input, target and mask are flipped together along each axis with probability 0.5. The physics has the same symmetry, so flipped samples are still valid examples.

## Prediction model

### Architecture ([ml/unet3d.py](ml/unet3d.py))

A 3D U-Net [6] with 1,404,289 parameters. Section III-C of [main.pdf](main.pdf) describes the model in general terms. The exact layers are:

- **Encoder:** 4 levels with 16 → 32 → 64 → 128 channels. Each level is a double block of (3×3×3 conv → GroupNorm(8) → ReLU) × 2, and levels are joined by 2×2×2 max-pooling. Resolution goes 48³ → 24³ → 12³ → 6³.
- **Decoder:** 2×2×2 transposed convolutions, each joined to the matching encoder level by a skip connection and followed by a double conv block.
- **Head:** a 1×1×1 conv to one channel of logits. A sigmoid turns these into the probability that each voxel holds a tumor cell.

Grid sizes must be divisible by $2^\text{depth} = 8$.

### Training ([ml/train.py](ml/train.py))

- Loss: binary cross-entropy on logits, averaged over non-vessel voxels only.
- Optimizer: AdamW with learning rate 1e-3 and weight decay 1e-4, batch size 4. ReduceLROnPlateau halves the learning rate after 5 epochs without improvement in validation loss.
- Early stopping: training stops after 15 epochs without improvement in validation BCE (maximum 150 epochs). The checkpoint with the best validation BCE is kept.
- Mixed precision (AMP) on CUDA. On Apple GPUs (MPS), training runs in fp32.
- **Threshold τ:** after training, the probability maps for the validation set are turned into binary maps using τ ∈ {0.05, 0.075, …, 0.95}. The single global τ with the highest mean validation Dice is kept.

In the run reported in [main.pdf](main.pdf) (Section IV-B), training stopped at epoch 74. The best validation BCE was 0.0032, at epoch 59, and the chosen τ was 0.3. A threshold below 0.5 is expected when the goal is the highest Dice: for well-calibrated probabilities, the best threshold is about half the achievable Dice [30], here 0.37. Deep segmentation networks are usually not perfectly calibrated [29], which explains the remaining gap.

## Evaluation

### Metrics ([ml/metrics.py](ml/metrics.py))

These are defined in Section III-C of [main.pdf](main.pdf), following [29]. All metrics are computed over non-vessel voxels and reported for each Δt.

- **Brier score** of the probability map: $\frac{1}{V}\sum(\hat y - y)^2$, where $V$ is the number of non-vessel voxels. Most voxels are empty and easy to predict, so absolute values are tiny. Brier is mainly useful for comparing methods with each other.
- **Dice** of the binary map $\hat b = [\hat y > \tau]$: $2|\hat b \cap y| / (|\hat b| + |y|)$. If both maps are empty, Dice counts as 1.
- **Relative volume error** $|V_\text{pred} - V_\text{true}| / \max(V_\text{true}, 1)$. For the U-Net, $V_\text{pred}$ is the *expected* volume $\sum \hat y$, not the voxel count of the binary map.

### Baselines ([ml/baselines.py](ml/baselines.py))

No earlier work uses this exact setup, so the U-Net is compared with two baselines that do not learn:

- **Persistence:** the tumor at $t + \Delta t$ is the same as at $t$.
- **Isotropic growth:** every voxel within Euclidean distance $r$ of the current tumor is predicted to be tumor. The radius $r \in \lbrace 0, 0.5, \dots, 20 \rbrace$ voxels is fitted on the **training** runs, separately for each (A, Δt), to maximize mean Dice. This baseline therefore knows the average growth for each aggressiveness level and horizon, but not the direction of growth.

Both baselines output binary maps. Their Brier score is therefore the fraction of misclassified voxels.

## Results

This is a summary of Section IV of [main.pdf](main.pdf), which has the full discussion.

### Simulated growth (Section IV-A)

Averaged over the dataset ($\rho_\text{CTL}$ = 10 %) at 450 h:

- **Aggressiveness dominates size** (Fig. 3a): mean tumor size is 51 cells at A = 0.6, 581 at A = 1.1 and 4,237 at A = 2.0. The A = 2.0 curve grows exponentially.
- **Oxygen matters more for faster tumors.** The Spearman correlation between vessel density and final size is 0.28 at A = 0.6, 0.69 at A = 1.1 and 0.81 at A = 2.0. Slow tumors are limited by their division time. Fast tumors outgrow their local oxygen supply.
- **Faster tumors outpace the immune system.** The total fraction of cells killed is 38 % at A = 0.6, 27 % at A = 1.1 and 23 % at A = 2.0.
- **Hypoxia mostly causes quiescence, not necrosis** (Fig. 4). Necrotic cells make up only 0.8–2.1 % of cells at 450 h. The tumor grows *around* vessels rather than pushing them aside, so its core stays oxygenated. Hypoxic and necrotic cells appear at edges that face poorly supplied tissue, not as a central necrotic core.
- **Vessel density has diminishing returns** (Fig. 3b; A = 1.1, ρ_CTL = 5 %, 10 seeds per density). Final sizes are about 255, 490, 790 and 880 cells at 1, 2, 3 and 4 %. Going from 1 % to 2 % nearly doubles the size, while going from 3 % to 4 % adds only about 12 %.
- **Vessel density also sets the quiescent fraction** (Fig. 5). The median quiescent fraction falls from about 27 % at 1 % density to 5–6 % at 3–4 % (Spearman ρ = −0.72). The wide spread at middle densities shows that the vessel layout matters as well as the density.
- **Immune strength** (Fig. 3c; A = 1.1, 3 % vessels): final sizes are about 790, 610 and 435 cells at ρ_CTL = 5, 10 and 15 %. Tripling the CTL density has roughly the same effect as lowering the vessel density from 3 % to 2 %.
- Growth curves for different settings overlap for the first ~200 h and only separate once the tumor has grown beyond the reach of its nearest vessels.

### Prediction (Section IV-B; test set, 30 runs, 1,350 pairs, τ = 0.3)

This is Table II of [main.pdf](main.pdf).

| Δt [h] | n | U-Net Brier | U-Net Dice | U-Net \|ΔV\|/V | Persist. Dice | Persist. \|ΔV\|/V | Iso. Dice | Iso. \|ΔV\|/V |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 270 | **0.00043** | **0.769 ± 0.161** | **0.166** | 0.669 ± 0.174 | 0.419 | 0.720 ± 0.134 | 0.511 |
| 100 | 240 | **0.00056** | **0.747 ± 0.161** | **0.174** | 0.452 ± 0.198 | 0.644 | 0.667 ± 0.117 | 0.636 |
| 150 | 210 | **0.00070** | **0.744 ± 0.160** | **0.155** | 0.310 ± 0.191 | 0.771 | 0.630 ± 0.154 | 0.849 |
| 200 | 180 | **0.00087** | **0.736 ± 0.167** | **0.176** | 0.210 ± 0.170 | 0.852 | 0.580 ± 0.180 | 1.521 |
| 250 | 150 | **0.00107** | **0.745 ± 0.160** | **0.177** | 0.138 ± 0.144 | 0.906 | 0.573 ± 0.191 | 1.650 |
| 300 | 120 | **0.00132** | **0.739 ± 0.166** | **0.185** | 0.091 ± 0.120 | 0.941 | 0.551 ± 0.212 | 2.632 |
| 350 | 90 | **0.00164** | **0.727 ± 0.170** | **0.180** | 0.057 ± 0.079 | 0.966 | 0.540 ± 0.215 | 3.197 |
| 400 | 60 | **0.00200** | **0.722 ± 0.176** | **0.187** | 0.036 ± 0.049 | 0.980 | 0.522 ± 0.213 | 3.793 |
| 450 | 30 | **0.00239** | **0.711 ± 0.210** | **0.216** | 0.027 ± 0.036 | 0.985 | 0.532 ± 0.218 | 4.476 |
| **All** | 1,350 | **0.00090** | **0.746 ± 0.165** | **0.173** | 0.320 ± 0.272 | 0.746 | 0.622 ± 0.180 | 1.449 |

Overall Brier for the baselines: 0.00637 for persistence and 0.00488 for isotropic growth.

How to read this:

- **The U-Net degrades slowly.** Dice drops only from 0.769 to 0.711 between 50 h and 450 h, and the volume error stays between 0.155 and 0.216. Brier rises about 5.6× over the same range. Larger tumors have more uncertain edge voxels, because random division events add up over time. Fig. 6 shows an example: the overall shape and growth direction are right, but the edges are uncertain. Dice is normalized by tumor size, so it is less affected.
- **Persistence** is only competitive at Δt = 50 h, when the tumor has barely changed. By 450 h its Dice falls to 0.027.
- **Isotropic growth** does better (Dice 0.622) but declines with Δt. Its volume error reaches about 450 %, because uniform expansion fills space the irregular, vessel-directed tumor never reaches. Its Dice spread also widens (0.134 → 0.218), while the U-Net's stays at about 0.16–0.21.
- Both the U-Net and the isotropic baseline know the expected *amount* of growth. The gap between them therefore shows that the U-Net has learned the *direction* of growth from the oxygen supply.
- **Comparison with earlier work.** These results agree with earlier deep-learning surrogates for tumor growth models. Haouari et al. [32] found that a U-Net (nnU-Net) performed best among the architectures they compared. Ezhov et al. [31] found that prediction errors grow with tumor size.

### Speed (Section IV-B; Apple M4 MacBook Pro)

| | Time |
|---|---|
| One 450 h simulation, 1 CPU thread, A = 1.1 (median) | 4.04 s |
| One 450 h simulation, 1 CPU thread, A = 2.0 (median) | 11.06 s |
| One U-Net prediction, M4 GPU | 71.9 ms |
| One U-Net prediction, CPU | 151.1 ms |

That is about 56× faster than a default simulation run, and the U-Net predicts any Δt in one pass instead of stepping through every tick.

### Figures and tables

The graphs are in [results/figures/](results/figures/), saved as both PNG and PDF. The numbers behind them are in [results/tables/](results/tables/). These experiments are separate from the training dataset: they use their own seeds and record the tumor state every simulated hour.

| File in `results/figures/` | In [main.pdf](main.pdf) |
|---|---|
| `growth_by_vessel_density` | Fig. 3b |
| `growth_by_ctl_density` | Fig. 3c |
| `oxygen_cell_state_cross_section` (top row) | Fig. 4 |
| `quiescent_fraction_vs_vessel_density` | Fig. 5 |
| `oxygen_cell_state_cross_section` (bottom row), `oxygen_cell_state_timecourse` | not in [main.pdf](main.pdf) (extra detail) |

Fig. 1 (research flow), Fig. 2 (interface), Fig. 3a (growth by aggressiveness, from the training dataset) and Fig. 6 (simulated vs predicted shape) are only in [main.pdf](main.pdf).

**The graphs:**

- **`growth_by_vessel_density`**: tumor cell count over 450 h at vessel densities of 1, 2, 3 and 4 % (A = 1.1, ρ_CTL = 5 %, 10 seeds each). The curves overlap for about 200 h and then separate. The gap between 3 % and 4 % is much smaller than the gap between 1 % and 2 %, so extra vessels help less and less.
- **`growth_by_ctl_density`**: the same plot for ρ_CTL = 5, 10 and 15 % (A = 1.1, 3 % vessels). The effect of immune killing builds up over time and only becomes visible once the tumor is large.
- **`quiescent_fraction_vs_vessel_density`**: the quiescent fraction at 450 h against vessel density, one point per run, with the median and IQR. It falls steeply up to about 3 % and then levels off (Spearman ρ = −0.72, p = 5 × 10⁻¹², n = 69 runs; one run that stayed under 10 cells is excluded). The wide spread at middle densities comes from vessel layout: vessels can be clustered or spread out at the same density.
- **`oxygen_cell_state_cross_section`**: one run (A = 1.1, 3 % vessels, ρ_CTL = 5 %) at 100, 250 and 450 h.
  - *Top row:* a slice of the oxygen field at x = 460 µm with vessels and tumor cells colored by state. Contours mark 14 mmHg and 10 mmHg. The tumor spreads toward the vessel cluster and avoids the large hypoxic region. Quiescent cells appear along its poorly supplied edges, and necrotic cells only on the side facing the hypoxic region.
  - *Bottom row:* pO₂ at every tumor cell in 3D against its distance to the nearest vessel. The grey band shows tumor-free tissue at the same distance. Cells switch from proliferating to quiescent at about 40–60 µm from a vessel.
- **`oxygen_cell_state_timecourse`**: the same run over time.
  - *Left:* counts of proliferating, quiescent and necrotic cells. The step pattern comes from divisions happening almost in sync.
  - *Right:* the cumulative number of cells entering quiescence (P → Q) and recovering (Q → P). No cell recovers within 450 h. Once a cell becomes quiescent, the growing tumor around it keeps the local oxygen too low for it to recover.

**The tables** (in `results/tables/`):

- `growth_by_*_density.csv`: the data behind the growth curves.
- `summary_vessel_density*.md`, `summary_ctl_density.md`: mean ± SD at 450 h for each setting. Columns are cell count, quiescent and necrotic counts, quiescent fraction, Q→P recoveries, CTL kills and extinctions.
  - These are raw means at exactly 450 h, for example about 300 / 591 / 982 / 1,111 cells at 1–4 % vessel density. The end values quoted in [main.pdf](main.pdf) (about 255 / 490 / 790 / 880) are the end points of the curves in Fig. 3b–c. Those curves are a rolling mean over one 30 h division cycle, used to smooth out the steps caused by cells dividing at almost the same time. Each curve's last point is therefore the average over roughly 420–450 h, which is lower than the value at exactly 450 h for a tumor that is still growing fast.
- `quiescent_fraction_correlation.json`: the Spearman statistics.
- `runtime.md` / `runtime.csv`: the speed benchmark, with hardware and software versions.

## Limitations

These follow Section IV-C of [main.pdf](main.pdf).

- Only oxygen is modeled. Glucose, lactate and acidity also drive tumor growth but are left out. There is no angiogenesis, cell migration, metastasis or treatment response, and vessels stay where they are.
- Parameters come from many different experimental settings, so they are generalized and not tied to any specific tumor.
- Cell division direction is purely random. Genetic and other biological factors are not modeled.
- The 48³ grid (≈ 1 mm³) limits how long a tumor can grow before reaching the edge. This is also why necrotic cores are rare within 450 h.
- In the dataset, CTL density is fixed at 10 %, so the model has never seen other immune strengths. The seed is always in the center, and layouts where the center is too hypoxic are redrawn, so tumors that never start are excluded.
- The results come from one training seed. Only 30 test pairs exist at Δt = 450 h, so the longest-horizon numbers are less certain.
- Everything here is simulated. None of it is meant for clinical use.

**Possible next steps** (Future Works in [main.pdf](main.pdf)): use CTL density as an extra model input; rerun simulations from identical snapshots to estimate the best accuracy possible given the randomness; train with several seeds and plot a learning curve; add angiogenesis, other nutrients and treatment to the simulator.

## References

These are the references cited in this README, numbered as in [main.pdf](main.pdf), which has the full list of 32.

- [3] P. Gerlee and A. R. A. Anderson, "Diffusion-limited tumour growth: Simulations and analysis," *Mathematical Biosciences and Engineering*, 7(2), 2010. doi:10.3934/mbe.2010.7.385
- [4] J. Lagerlöf and P. Bernhardt, "Oxygen distributions—evaluation of computational methods, using a stochastic model for large tumour vasculature, to elucidate the importance of considering a complete vascular network," *PLOS ONE*, 11(11), 2016. doi:10.1371/journal.pone.0166251
- [5] D. Kawahara, L. Wu, and Y. Watanabe, "Optimization of irradiation interval for fractionated stereotactic radiosurgery by a cellular automata model with reoxygenation effects," *Phys. Med. Biol.*, 65(8), 2020. doi:10.1088/1361-6560/ab7974
- [6] Ö. Çiçek, A. Abdulkadir, S. S. Lienkamp, T. Brox, and O. Ronneberger, "3D U-Net: Learning dense volumetric segmentation from sparse annotation," 2016. arXiv:1606.06650
- [7] H. P. Langtangen and S. Linge, *Finite Difference Computing with PDEs: A Modern Software Approach*, Springer, 2017. doi:10.1007/978-3-319-55456-3
- [8] H. A. Miller, J. Lowengrub, and H. B. Frieboes, "Modeling of tumor growth with input from patient-specific metabolomic data," *Ann. Biomed. Eng.*, 50(3), 2022. doi:10.1007/s10439-022-02904-5
- [9] T. Azevedo et al., "In silico modeling of radiobiological effects using tumor spheroids," *Phys. Med. Biol.*, 71, 2026. doi:10.1088/1361-6560/aeafa3
- [10] M. Hendrata and J. Sudiono, "A hybrid multiscale model for investigating tumor angiogenesis and its response to cell-based therapy," *In Silico Biology*, 13(1-2), 2019. doi:10.3233/ISB-170469
- [11] T. Secomb, J. Alberding, M. Dewhirst, and A. Pries, "Angiogenesis: An adaptive dynamic biological patterning problem," *PLOS Comput. Biol.*, 9(3), 2013. doi:10.1371/journal.pcbi.1002983
- [12] G. Celora et al., "Characterising cancer cell responses to cyclic hypoxia using mathematical modelling," *Bull. Math. Biol.*, 86(12), 2024. doi:10.1007/s11538-024-01359-0
- [13] A. Menegakis et al., "Resistance of hypoxic cells to ionizing radiation is mediated in part via hypoxia-induced quiescence," *Cells*, 10(3), 2021. doi:10.3390/cells10030610
- [14] Y. Ho, R. Thao, and C. Yeh, "Overcoming hypoxia-induced drug resistance via promotion of drug uptake and reoxygenation by acousto-mechanical oxygen delivery," *Pharmaceutics*, 14(5), 2022. doi:10.3390/pharmaceutics14050902
- [15] B. Weigelin, A. den Boer, and E. Wagena, "Cytotoxic T cells are able to efficiently eliminate cancer cells by additive cytotoxicity," *Nat. Commun.*, 12, 2021. doi:10.1038/s41467-021-25282-3
- [16] S. Halle et al., "In vivo killing capacity of cytotoxic T cells is limited and involves dynamic interactions and T cell cooperativity," *Immunity*, 44(2), 2016. doi:10.1016/j.immuni.2016.01.010
- [17] E. Taylor and D. Létourneau, "How quickly does FLASH need to be delivered? A theoretical study of radiolytic oxygen depletion kinetics in tissues," *Phys. Med. Biol.*, 69(11), 2024. doi:10.1088/1361-6560/ad3e5e
- [18] A. Laham, R. El-Awady, and M. Saber-Ayad, "Targeting the DYRK1A kinase prevents cancer progression and metastasis…," *npj Precision Oncology*, 8, 2024. doi:10.1038/s41698-024-00614-w
- [19] H. Peng et al., "EGFRvIII-driven microenvironmental fibroblast activation and transformation accelerate oral cancer progression via lipocalin-2/STAT3 axis," *Neoplasia*, 2025. doi:10.1016/j.neo.2025.101193
- [22] M. Carballo-Pacheco et al., "Phenotypic delay in the evolution of bacterial antibiotic resistance: Mechanistic models and their implications," *PLOS Comput. Biol.*, 16(5), 2020. doi:10.1371/journal.pcbi.1007930
- [23] J. Truslow and J. Tien, "Perfusion systems that minimize vascular volume fraction in engineered tissues," *Biomicrofluidics*, 5, 2011. doi:10.1063/1.3576926
- [24] P. Lee, N. S. Chandel, and M. C. Simon, "Cellular adaptation to hypoxia through HIFs and beyond," *Nat. Rev. Mol. Cell Biol.*, 21, 2020. doi:10.1038/s41580-020-0227-y
- [25] A. Peixoto et al., "Multilevel plasticity and altered glycosylation drive aggressiveness in hypoxic and glucose-deprived bladder cancer cells," *iScience*, 28(2), 2025.
- [26] National Cancer Institute, "Current NCI60 cell lines," NIH.
- [27] D. Chen, S. Lu, and K. Huang, "Cell cycle duration determines oncogenic transformation capacity," *Nature*, 641, 2025. doi:10.1038/s41586-025-08935-x
- [28] J. Y. Song et al., "Low T-cell proportion in the tumor microenvironment is associated with immune escape and poor survival in diffuse large B-cell lymphoma," *Haematologica*, 108(8), 2023. doi:10.3324/haematol.2022.282265
- [29] A. Mehrtash et al., "Confidence calibration and predictive uncertainty estimation for deep medical image segmentation," *IEEE Trans. Med. Imaging*, 39(12), 2020. doi:10.1109/TMI.2020.3006437
- [30] Z. C. Lipton, C. Elkan, and B. Naryanaswamy, "Optimal thresholding of classifiers to maximize F1 measure," *LNCS* 8725, 2014. doi:10.1007/978-3-662-44851-9_15
- [31] I. Ezhov et al., "Geometry-aware neural solver for fast Bayesian calibration of brain tumor models," *IEEE Trans. Med. Imaging*, 41(5), 2022. doi:10.1109/TMI.2021.3136582
- [32] Z. Haouari et al., "Efficient deep learning-based forward solvers for brain tumor growth models," *Bildverarbeitung für die Medizin 2025*, Springer, 2025. doi:10.1007/978-3-658-47422-5_14

## Citation

If you use this code or the dataset, please cite [main.pdf](main.pdf):

> J. F. Kusnadi, M. R. Athallah, and N. N. Qomariyah, "3D Oxygen-Driven Tumor Growth Simulation and Spatial Prediction Using 3D U-Net," Computer Science Department, School of Computing and Creative Arts, Bina Nusantara University.

**Contributions** (from [main.pdf](main.pdf)): Juan Felix Kusnadi worked on app development, the literature review and model testing. Muhammad Rafi Athallah worked on app development and the background review. Nunung Nurul Qomariyah supervised and reviewed the work.
