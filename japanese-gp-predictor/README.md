# 🏎️ 2026 Japanese GP Predictor

A purpose-built Monte Carlo simulation system for the 2026 Japanese Grand Prix at Suzuka. It combines a **Logistic Regression-weighted model** with 100,000 randomized race simulations.

## How It Works

### Stage 1 — Data Pipeline
- Automatically fetches 18 years of Japanese GP results via FastF1 to calculate the track's historically accurate **chaos coefficient**.
- Uses an exponential decay penalty across past results so recent races matter more.

### Stage 2 — Logistic Regression Weighted Scoring Model
Based on the driver's current form and historical performance, we generate a base probability score using 6 dynamic factors. The factor weights were fitted and optimized via a logistic regression model trained on all historical wins vs the independent feature metrics.

| Factor | Weight | Why |
|---|---|---|
| Grid Position | 28% | Strongest single predictor in F1 (uses Sprint result proxy) |
| Qualifying Pace | 23% | Direct measure of car + driver pace (combined FP1 / FP2) |
| Total Season Points | 17% | Indicates overall championship momentum and driver confidence |
| Sprint Result | 14% | Recent form metric reflecting performance limits under pressure |
| Constructor Pace | 11% | Underlying average car performance for both drivers |
| Suzuka History | 7% | Experience on this highly technical circuit (10-year average) |

### Stage 3 — Monte Carlo Engine
Simulates 100k races handling safety cars (35% probability), per-team DNF probabilities, and asymmetric variance scaled precisely to Suzuka's chaos coefficient.

## Usage

1. **Setup your environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Supply the live data**:
   The `predictor.py` script automatically runs everything, but it requires input data. You can either:
   1. Populate the variables `FP1_INPUT`, `FP2_INPUT`, `SPRINT_INPUT`, and `POINTS_INPUT` directly in `predictor.py`.
   2. Use the interactive GUI.

3. **Interactive Dashboard**:
   ```bash
   streamlit run dashboard.py
   ```
   Once opened, simply select **"Provide Real Session Data"** in the sidebar and paste your JSONs for each respective metric.

*Note: You can instantly test the simulation engine with mathematically structured placeholder inputs by running `python run_fake.py`. In this fake set, Mercedes features highly based on recent performance updates.*
