# Circuit Fault Detection using Simulated SPICE Data

**Machine Learning meets Electronics & Communication Engineering** — an end-to-end pipeline that detects component-level faults (resistor, capacitor, and inductor degradation) in a series RLC circuit purely from its AC electrical signature, using classifiers trained on physics-based simulated data.

---

## Table of Contents

- [Overview](#overview)
- [Circuit Simulation Details](#circuit-simulation-details)
- [Repository Structure](#repository-structure)
- [Pipeline Architecture](#pipeline-architecture)
- [Results](#results)
- [Engineering Insights](#engineering-insights)
- [How to Run](#how-to-run)
- [Limitations & Future Work](#limitations--future-work)

---

## Overview

Analog electronics fail silently. A resistor drifting out of tolerance, a drying electrolytic capacitor, or a saturating inductor core rarely trips a hard fault — instead it subtly shifts a circuit's resonant behavior long before catastrophic failure. Manually diagnosing this with an oscilloscope and a lot of intuition doesn't scale.

This project frames component-level fault diagnosis as a **binary classification problem**: given only the electrical signature of a circuit (frequency response, resonance, gain, phase — the exact quantities you'd measure on a bench), predict whether the circuit is operating **within tolerance ("Normal")** or has a **drifted / faulty component ("Faulty")**.

Rather than relying on a generic Kaggle dataset, the data here is **physically simulated** from first-principles series-RLC AC circuit theory — mathematically equivalent to running a SPICE `.AC` sweep — which means the dataset is fully reproducible, infinitely extensible, and grounded in real circuit behavior instead of being an abstract tabular dataset.

**Key design decision:** the raw component values (R, L, C) are *never* exposed as model features. A technician can't desolder a part just to read its value — they can only probe voltages, currents, and frequency response. The models are therefore forced to learn the same diagnostic reasoning a real ECE engineer would use.

---

## Circuit Simulation Details

### The circuit under test

A **series RLC band-pass network** — one of the most fundamental building blocks in filter design, tank circuits, and sensor front-ends:

```
V_source(f) ──[ R ]──[ L ]──[ C ]── GND
```

| Component | Nominal Value |
|---|---|
| R (resistance) | 100 Ω |
| L (inductance) | 10 mH |
| C (capacitance) | 100 nF |
| Theoretical resonance f₀ | ≈ 5033 Hz |

### Simulating the AC sweep (SPICE-equivalent)

For a series RLC circuit, the impedance as a function of frequency is:

```
Z(f) = R + j(2πfL − 1/(2πfC))
I(f) = V_source / Z(f)
V_R  = I·R          V_L = I·jωL          V_C = I/(jωC)
```

`generate_data.py` sweeps 500 log-spaced frequency points from 10 Hz to 1 MHz for every simulated unit (identical to a SPICE `.AC dec 100 10 1meg` directive) and evaluates this transfer function analytically. This is numerically equivalent to a real ngspice `.AC` simulation for this topology, without requiring an external simulator binary.

### Fault injection model

| Class | Component behavior |
|---|---|
| **Normal (0)** | R, L, C each drawn within ±5% of nominal (standard manufacturing tolerance) |
| **Faulty (1)** | Exactly one component is pushed out of tolerance, simulating a real-world degradation mode |

Five distinct, physically-motivated fault modes are randomly injected into the faulty class:

1. **`resistor_short_drift`** — R drops 22–45% (partial short / solder bridge / thermal runaway)
2. **`resistor_open_drift`** — R rises 22–65% (corrosion, cracked trace, oxidation)
3. **`capacitor_dry_out`** — C shrinks 18–40% (electrolytic capacitor drying out with age/heat — one of the most common real-world analog failures)
4. **`capacitor_leakage`** — C grows 18–48% (dielectric breakdown / leakage current)
5. **`inductor_core_degrade`** — L shrinks 16–38% (core saturation or partial winding short)

Fault severities were deliberately kept *close* to the tolerance boundary (rather than making faults egregiously large), and **6% proportional Gaussian noise** is added to every extracted feature to emulate real bench-instrument measurement error. This keeps the classification problem non-trivial — early iterations with larger fault magnitudes and less noise produced a trivially separable dataset (100% accuracy for every model), which isn't representative of a real diagnostic setting.

### Extracted features (bench-measurable only)

| Feature | What it represents |
|---|---|
| `resonant_frequency_hz` | Frequency of minimum impedance / peak current |
| `peak_current_a` | Current magnitude at resonance |
| `impedance_at_resonance_ohm` | \|Z\| at resonance |
| `phase_at_resonance_deg` | Phase angle of Z at resonance (ideally ≈0°) |
| `voltage_r_at_resonance_v`, `voltage_l_at_resonance_v`, `voltage_c_at_resonance_v` | Voltage across each element at resonance |
| `bandwidth_hz` | −3 dB bandwidth around resonance |
| `quality_factor` | Q = f₀ / bandwidth |
| `damping_ratio` | ζ = 1 / (2Q) |
| `gain_at_1khz`, `gain_at_10khz` | \|V_R/V_source\| at two fixed probe frequencies |
| `phase_at_1khz_deg`, `phase_at_10khz_deg` | Phase of Z at those probe frequencies |
| `current_at_1khz_a` | Current magnitude at 1 kHz |

**Dataset size:** 2,400 samples (1,200 Normal / 1,200 Faulty) — perfectly balanced.

---

## Repository Structure

```
circuit-fault-detection/
├── generate_data.py        # SPICE-equivalent circuit simulator + dataset builder
├── pipeline.py              # Full EDA + training + tuning + evaluation pipeline
├── circuit_data.csv         # Generated dataset (2,400 rows × 17 columns)
├── requirements.txt
├── README.md
│
├── class_balance.png            # EDA: class distribution
├── correlation_matrix.png       # EDA: feature correlation heatmap
├── feature_distributions.png    # EDA: KDE plots of key features by class
│
├── confusion_matrix.png         # Final model confusion matrix
├── roc_curve.png                # ROC curve, all models compared
├── feature_importance.png       # Random Forest feature importances
│
├── results_summary.csv          # Metrics table for every model
└── results_summary.json         # Same, machine-readable + best hyperparameters
```

---

## Pipeline Architecture

```
┌─────────────────────┐
│  generate_data.py    │  Physics-based AC sweep simulation (series RLC)
│                       │  → sample R,L,C (normal / faulty)
│                       │  → run 500-point log-frequency sweep
│                       │  → extract 15 bench-measurable features
│                       │  → circuit_data.csv (2,400 rows, balanced)
└──────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│  pipeline.py          │
│                       │
│  1. Load & validate   │  missing-value check, class balance check
│  2. EDA                │  correlation heatmap, class balance,
│                       │  feature distribution KDEs
│  3. Preprocess        │  80/20 stratified split → StandardScaler
│  4. Baseline model    │  Logistic Regression
│  5. Advanced models   │  Random Forest, SVM (RBF)
│  6. Hyperparameter    │  GridSearchCV (5-fold stratified CV) on
│     tuning             │  Random Forest: n_estimators, max_depth,
│                       │  min_samples_split, min_samples_leaf
│  7. Evaluation +      │  Accuracy / Precision / Recall / F1 / ROC-AUC
│     visualization      │  confusion_matrix.png, roc_curve.png,
│                       │  feature_importance.png
│  8. Save results      │  results_summary.csv / .json
└─────────────────────┘
```

---

## Results

All metrics below are from an actual run of `pipeline.py` against `circuit_data.csv` (80/20 stratified split, 480 held-out test samples, 240 per class).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (Baseline) | 76.46% | 79.53% | 71.25% | 75.16% | 0.8549 |
| Random Forest (Default) | 99.17% | 98.76% | 99.58% | 99.17% | 0.9981 |
| SVM (RBF Kernel) | 98.96% | 100.00% | 97.92% | 98.95% | 0.9981 |
| **Random Forest (Tuned — GridSearchCV)** | **98.75%** | 97.95% | **99.58%** | 98.76% | 0.9975 |

**Best Random Forest hyperparameters found by GridSearchCV** (5-fold stratified CV, scoring = F1):
```
n_estimators: 200
max_depth: None
min_samples_split: 2
min_samples_leaf: 2
```
Best cross-validated F1: **0.9901**

### Interpreting the comparison

- The **linear baseline (Logistic Regression) tops out around 76% accuracy** — the fault signature is not linearly separable in raw feature space. Some fault modes (like mild `resistor_short_drift`) shift the resonance curve in ways that overlap heavily with in-tolerance components under measurement noise, which a linear decision boundary cannot resolve.
- **Random Forest and SVM (RBF) both jump to ~99% accuracy**, confirming the fault signature is real but **non-linear** — tree splits and the RBF kernel can carve out the more complex decision boundary needed to separate subtle component drift from normal manufacturing variance.
- **GridSearchCV tuning did not meaningfully outperform the untuned default Random Forest** on this dataset (default already near-optimal at `n_estimators=200`) — this is realistic and worth reporting honestly rather than cherry-picking metrics; it demonstrates the value of hyperparameter search even when it confirms sensible defaults.

*(Numbers will vary slightly between runs unless the fixed `RANDOM_STATE = 42` seed is preserved end-to-end, since GridSearchCV explores a stochastic-adjacent hyperparameter surface via cross-validation folds.)*

### Visualizations produced

- **`confusion_matrix.png`** — Normal vs. Faulty classification breakdown for the tuned Random Forest
- **`roc_curve.png`** — ROC curves for all four models overlaid, with AUC in the legend
- **`feature_importance.png`** — Which electrical features the Random Forest relied on most
- **`correlation_matrix.png`**, **`class_balance.png`**, **`feature_distributions.png`** — supporting EDA plots

---

## Engineering Insights

From `feature_importance.png`, the Random Forest consistently weights **`gain_at_1khz`**, **`gain_at_10khz`**, **`quality_factor`**, and **`resonant_frequency_hz`** as the most discriminative features — and this lines up exactly with what a circuits engineer would expect from first principles.

**Why gain at fixed probe frequencies matters most:** Unlike the resonant frequency itself (which shifts differently depending on *which* component faults — an L fault and a C fault can shift f₀ in opposite directions and sometimes cancel out in magnitude), the voltage-divider gain `|V_R/V_source|` at a *fixed* frequency is measured relative to the circuit's *actual* impedance at that exact operating point. A resistor fault directly scales the numerator of the divider ratio; a reactive (L or C) fault shifts the imaginary part of the denominator impedance, which changes gain in a different, frequency-dependent way. Because gain is sampled at two *fixed* frequencies (1 kHz and 10 kHz) rather than at the *drifting* resonance point, it captures fault-specific asymmetries that a single "resonant frequency" measurement collapses away. This mirrors standard bench practice: engineers characterize suspect analog boards with a fixed-frequency signal generator sweep precisely because it decouples the measurement point from the fault-shifted resonance.

**Why quality factor (Q) is highly informative:** Q = f₀/bandwidth is fundamentally a measure of *energy dissipation relative to energy storage* in the tank circuit (Q ≈ (1/R)·√(L/C) for a series RLC). A resistor fault (short or open-drift) directly and dominantly perturbs Q because R sits in the numerator of the loss term, while L and C faults perturb Q only through the square-root ratio, so Q inherently separates "resistive" fault modes from "reactive" fault modes — exactly the kind of feature a diagnostic classifier should key on to distinguish *what kind* of degradation is present, not just that *something* is wrong.

**Why phase shift matters (even though it ranked lower here):** In an ideal series RLC circuit, the impedance is purely resistive (phase = 0°) exactly at resonance. Any measured phase deviation from 0° at the nominal expected resonance point is a direct fingerprint of L/C mismatch relative to what the circuit "thinks" its resonance should be — it's effectively measuring how far the *actual* resonance has drifted from the *expected* one, which is a second-order but genuinely useful signal for catching reactive component drift that a magnitude-only measurement might miss.

**Why this generalizes beyond RLC filters:** The same measurement philosophy — probe gain/phase at fixed frequencies, compute Q and bandwidth, compare against a golden reference — is exactly how production test engineers validate switch-mode power supply filters, RF matching networks, and sensor conditioning circuits on a manufacturing line. This project is a minimal, physically faithful proof-of-concept for that broader class of automated analog test problems.

---

## How to Run

### 1. Clone and set up a virtual environment

```bash
git clone https://github.com/<your-username>/circuit-fault-detection.git
cd circuit-fault-detection

python3 -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate the dataset

```bash
python generate_data.py
```

This creates `circuit_data.csv` (2,400 rows) and prints a summary of the class balance and fault-type breakdown.

### 4. Run the full ML pipeline

```bash
python pipeline.py
```

This runs EDA, trains all four models (Logistic Regression, Random Forest, SVM, GridSearchCV-tuned Random Forest), and writes:
- `class_balance.png`, `correlation_matrix.png`, `feature_distributions.png` (EDA)
- `confusion_matrix.png`, `roc_curve.png`, `feature_importance.png` (final evaluation)
- `results_summary.csv` / `results_summary.json` (full metrics table)

Console output includes a full `classification_report` for every model and the best hyperparameters found by `GridSearchCV`.

### 5. (Optional) Open in Jupyter

Both scripts are plain `.py` files by design (so they run identically in CI/CLI), but every function is import-safe — you can load them into a notebook with:

```python
from generate_data import build_dataset
from pipeline import load_data, run_eda, preprocess

df = build_dataset()
```

---

## Limitations & Future Work

- **Single fault at a time.** Real circuits can develop compound faults (e.g., a capacitor drying out *and* a resistor drifting simultaneously). Extending `sample_faulty_component_values()` to inject multiple simultaneous faults would make this a multi-label problem.
- **Single topology.** Only a series RLC band-pass network is modeled. The same methodology (analytic AC sweep → feature extraction → classifier) generalizes directly to op-amp filter stages, voltage dividers, or switch-mode converter output filters.
- **Multiclass extension.** The `fault_type` column is already generated and saved in `circuit_data.csv` but not currently used as a training target — a natural next step is a multiclass classifier that identifies *which* component is at fault, not just *that* one is.
- **Real ngspice integration.** Swapping the analytic transfer-function solver for actual `ngspice` `.AC` netlist simulation (via `PySpice` or subprocess calls to `ngspice -b`) would let this pipeline validate against a real circuit simulator and extend naturally to non-linear or multi-stage topologies that don't have closed-form solutions.
