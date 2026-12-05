# Tumor Growth Simulator

An interactive 3D simulation of how a tumor grows inside tissue, viewed in the browser.

The tissue is a 3D grid of small cubes. Blood vessels run through it and supply oxygen, which spreads outward and is used up by the cells around it. The tumor starts as a single cell in the center, and each tumor cell reacts to the oxygen it gets:

- **Enough oxygen:** the cell keeps dividing and the tumor grows.
- **Too little oxygen for a while:** the cell goes dormant and stops dividing. It wakes up again if oxygen comes back.
- **Very little oxygen for too long:** the cell dies.

Immune cells (killer T cells) also attack the tumor, mostly at its edges. You can change how dense the blood vessels are, how aggressive the tumor is and how strong the immune response is, then watch how the tumor develops.

The project also trains a machine learning model (a 3D U-Net) on many simulated tumors. Given a snapshot of the tumor and its blood vessels, the model predicts where the tumor will be some time later (up to about 19 days ahead). Its predictions are compared with two simple baselines: that the tumor doesn't change, or that it grows evenly in all directions.

## Run the simulator

```
npm install
npm run dev
```

Open the link shown in the terminal. Use the side panel to change vessel density, tumor aggressiveness and immune strength, then press **Run Simulation**.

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

## Train and evaluate the model

```
pip install torch numpy pandas scipy
python ml/train.py --data data --out checkpoints
python ml/evaluate.py --data data --ckpt checkpoints
```

On a Mac, put `PYTORCH_ENABLE_MPS_FALLBACK=1` in front of the train command.

## Project layout

- `src/sim/` – the simulation itself: the 3D grid, how oxygen spreads from blood vessels, and how tumor cells divide, go dormant, die or get killed by immune cells. `params.ts` holds all default settings.
- `src/render/` – draws the tumor, vessels and oxygen field in 3D.
- `src/ui/` – the side panel and on-screen readouts.
- `scripts/generate.ts` – runs the simulation without the browser and saves snapshots of the tumor over time, used as training data.
- `ml/` – the prediction model:
  - `train.py` trains the model on the generated data.
  - `evaluate.py` tests it on unseen runs and compares it with two simple baselines.
  - `finalize.py` finishes a training run that was stopped early.
  - `dataset.py`, `unet3d.py`, `metrics.py` and `baselines.py` are the supporting code those scripts use.
