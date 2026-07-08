"""
generate_data.py
=================
Synthetic SPICE-style dataset generator for a series RLC band-pass/resonant
circuit used for fault detection.

Circuit under test
-------------------
A series RLC circuit (V_source -> R -> L -> C -> GND) is the classic
"textbook" ECE building block used in filters, tank circuits, and sensor
front-ends. Its behaviour is fully described by three lumped components:

    R  - series resistance   (nominal 100 ohm)
    L  - series inductance   (nominal 10 mH)
    C  - series capacitance  (nominal 100 nF)

Instead of shelling out to ngspice, this script performs the equivalent
frequency-domain (AC) analysis analytically using the standard series-RLC
transfer function, which is exactly what a SPICE `.AC` sweep would produce
for this topology. This keeps the pipeline dependency-free while remaining
numerically identical to a real SPICE AC sweep.

For every simulated "unit" we:
  1. Draw R, L, C either within tolerance (NORMAL) or with an injected
     component-level fault (FAULTY).
  2. Run a log-frequency AC sweep (10 Hz - 1 MHz, 500 points).
  3. Extract circuit-level electrical features an engineer could actually
     measure on a bench (resonant frequency, Q, bandwidth, voltages across
     each element, phase, impedance, gain at fixed probe frequencies).
  4. Add small Gaussian measurement noise to emulate instrument tolerance.

We deliberately do NOT expose the raw R, L, C values as features -- a real
technician cannot directly "read" component values without desoldering the
part. The model must learn to recognise a fault purely from the electrical
signature, exactly like a real diagnostic tool would.

Output: circuit_data.csv  (binary `target` column: 0 = normal, 1 = faulty)
"""

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

# --------------------------------------------------------------------------
# Nominal component values (series RLC band-pass network)
# --------------------------------------------------------------------------
R_NOM = 100.0        # ohms
L_NOM = 10e-3        # henries
C_NOM = 100e-9        # farads
V_SOURCE = 1.0        # volts (AC source amplitude, 0 dB reference)

# Frequency sweep identical to a SPICE `.AC dec 100 10 1meg` sweep
FREQ_SWEEP = np.logspace(1, 6, 500)          # 10 Hz -> 1 MHz, 500 points
OMEGA_SWEEP = 2 * np.pi * FREQ_SWEEP

# Fixed "probe" frequencies an engineer would measure with a bench signal
# generator + oscilloscope regardless of where resonance lands
PROBE_FREQS = [1_000.0, 10_000.0]            # 1 kHz and 10 kHz

# Samples per class
N_PER_CLASS = 1200
SAMPLES_TOTAL = 2 * N_PER_CLASS


# --------------------------------------------------------------------------
# Core circuit physics
# --------------------------------------------------------------------------
def series_rlc_response(R, L, C, freqs=FREQ_SWEEP):
    """
    Compute the full complex AC response of a series RLC circuit.

    Z(f)  = R + j*(2*pi*f*L - 1/(2*pi*f*C))
    I(f)  = V_source / Z(f)
    V_R   = I * R
    V_L   = I * j*2*pi*f*L
    V_C   = I / (j*2*pi*f*C)

    Returns dict of complex numpy arrays keyed by signal name.
    """
    omega = 2 * np.pi * freqs
    Z_L = 1j * omega * L
    Z_C = 1.0 / (1j * omega * C)
    Z = R + Z_L + Z_C

    I = V_SOURCE / Z
    V_R = I * R
    V_L = I * Z_L
    V_C = I * Z_C

    return {"Z": Z, "I": I, "V_R": V_R, "V_L": V_L, "V_C": V_C, "freqs": freqs}


def extract_features(R, L, C, noise_std=0.06):
    """
    Run an AC sweep for the given component values and extract a feature
    vector of bench-measurable electrical quantities.
    """
    resp = series_rlc_response(R, L, C)
    I_mag = np.abs(resp["I"])
    Z_mag = np.abs(resp["Z"])
    freqs = resp["freqs"]

    # --- Resonance / peak-current point (series RLC minimises |Z| there) ---
    peak_idx = np.argmax(I_mag)
    f0_measured = freqs[peak_idx]
    I_peak = I_mag[peak_idx]
    Z_at_f0 = Z_mag[peak_idx]
    phase_at_f0_deg = np.degrees(np.angle(resp["Z"][peak_idx]))

    V_R_at_f0 = np.abs(resp["V_R"][peak_idx])
    V_L_at_f0 = np.abs(resp["V_L"][peak_idx])
    V_C_at_f0 = np.abs(resp["V_C"][peak_idx])

    # --- -3 dB bandwidth around resonance -> quality factor ---
    half_power = I_peak / np.sqrt(2)
    above = np.where(I_mag >= half_power)[0]
    if len(above) >= 2:
        f_low = freqs[above[0]]
        f_high = freqs[above[-1]]
        bandwidth_hz = max(f_high - f_low, 1e-6)
    else:
        bandwidth_hz = freqs[-1] - freqs[0]
    quality_factor = f0_measured / bandwidth_hz

    # --- Damping ratio proxy (theoretical, from lumped values, but we only
    #     ever *use* the measured/derived quantities above as ML features -
    #     damping_ratio itself is a legitimate derived diagnostic quantity
    #     an engineer computes from Q, so we keep it as a feature) ---
    damping_ratio = 1.0 / (2.0 * quality_factor) if quality_factor > 0 else np.nan

    # --- Fixed-frequency probe measurements (gain + phase at 1kHz/10kHz) ---
    probe_resp = series_rlc_response(R, L, C, freqs=np.array(PROBE_FREQS))
    gain_1k = np.abs(probe_resp["V_R"][0]) / V_SOURCE
    gain_10k = np.abs(probe_resp["V_R"][1]) / V_SOURCE
    phase_1k_deg = np.degrees(np.angle(probe_resp["Z"][0]))
    phase_10k_deg = np.degrees(np.angle(probe_resp["Z"][1]))
    current_1k = np.abs(probe_resp["I"][0])

    features = {
        "resonant_frequency_hz": f0_measured,
        "peak_current_a": I_peak,
        "impedance_at_resonance_ohm": Z_at_f0,
        "phase_at_resonance_deg": phase_at_f0_deg,
        "voltage_r_at_resonance_v": V_R_at_f0,
        "voltage_l_at_resonance_v": V_L_at_f0,
        "voltage_c_at_resonance_v": V_C_at_f0,
        "bandwidth_hz": bandwidth_hz,
        "quality_factor": quality_factor,
        "damping_ratio": damping_ratio,
        "gain_at_1khz": gain_1k,
        "gain_at_10khz": gain_10k,
        "phase_at_1khz_deg": phase_1k_deg,
        "phase_at_10khz_deg": phase_10k_deg,
        "current_at_1khz_a": current_1k,
    }

    # --- Emulate bench-instrument measurement noise (multimeter / scope) ---
    for key, val in features.items():
        noise = rng.normal(loc=0.0, scale=noise_std * abs(val) + 1e-9)
        features[key] = val + noise

    return features


# --------------------------------------------------------------------------
# Component sampling: NORMAL (in-tolerance) vs FAULTY (injected fault)
# --------------------------------------------------------------------------
FAULT_TYPES = [
    "resistor_short_drift",   # R degrades low (partial short / solder bridge)
    "resistor_open_drift",    # R degrades high (corrosion / cracked trace)
    "capacitor_dry_out",      # C decreases (electrolytic capacitor drying out)
    "capacitor_leakage",      # C increases (dielectric breakdown / leakage)
    "inductor_core_degrade",  # L decreases (core saturation / winding short)
]


def sample_normal_component_values():
    """+/-5% manufacturing tolerance on all three components."""
    R = R_NOM * rng.uniform(0.95, 1.05)
    L = L_NOM * rng.uniform(0.95, 1.05)
    C = C_NOM * rng.uniform(0.95, 1.05)
    return R, L, C, "none"


def sample_faulty_component_values():
    """Injects exactly one out-of-tolerance component fault per sample."""
    fault = rng.choice(FAULT_TYPES)

    # start from in-tolerance baseline, then corrupt one component
    R = R_NOM * rng.uniform(0.95, 1.05)
    L = L_NOM * rng.uniform(0.95, 1.05)
    C = C_NOM * rng.uniform(0.95, 1.05)

    if fault == "resistor_short_drift":
        R = R_NOM * rng.uniform(0.55, 0.78)     # 22-45% resistance loss
    elif fault == "resistor_open_drift":
        R = R_NOM * rng.uniform(1.22, 1.65)     # 22-65% resistance increase
    elif fault == "capacitor_dry_out":
        C = C_NOM * rng.uniform(0.60, 0.82)     # capacitance shrinks
    elif fault == "capacitor_leakage":
        C = C_NOM * rng.uniform(1.18, 1.48)     # capacitance grows
    elif fault == "inductor_core_degrade":
        L = L_NOM * rng.uniform(0.62, 0.84)     # inductance shrinks

    return R, L, C, fault


# --------------------------------------------------------------------------
# Build the dataset
# --------------------------------------------------------------------------
def build_dataset():
    rows = []

    for _ in range(N_PER_CLASS):
        R, L, C, fault = sample_normal_component_values()
        feats = extract_features(R, L, C)
        feats["fault_type"] = fault
        feats["target"] = 0
        rows.append(feats)

    for _ in range(N_PER_CLASS):
        R, L, C, fault = sample_faulty_component_values()
        feats = extract_features(R, L, C)
        feats["fault_type"] = fault
        feats["target"] = 1
        rows.append(feats)

    df = pd.DataFrame(rows)

    # Shuffle rows so classes aren't grouped together
    df = df.sample(frac=1.0, random_state=RNG_SEED).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build_dataset()

    out_path = "circuit_data.csv"
    df.to_csv(out_path, index=False)

    print(f"Generated {len(df)} samples -> {out_path}")
    print(f"Class balance:\n{df['target'].value_counts()}")
    print(f"\nFault-type breakdown (faulty rows only):")
    print(df.loc[df['target'] == 1, 'fault_type'].value_counts())
    print(f"\nFeature columns: {[c for c in df.columns if c not in ('target', 'fault_type')]}")
    print("\nSample rows:")
    print(df.head())
