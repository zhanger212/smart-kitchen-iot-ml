"""
Smart Kitchen telemetry simulator (reproducible).

Re-creates the telemetry stream of the ESP32 node from Project 1
(DHT22, MQ gas sensor, PIR, fridge reed switch + fan / light / buzzer) and labels
every 3-second sample with the kitchen situation.

Data origin: SIMULATION (not real measurements, not a public dataset).

Classes: normal, cooking (benign), gas_leak (hazard), fire (hazard)

Usage:  python simulate_kitchen_data.py --days 7 --seed 42 --out ../data
"""
import argparse, json, os
import numpy as np
import pandas as pd

CLASSES = ["normal", "cooking", "gas_leak", "fire"]
DT = 3  # seconds, telemetry heartbeat of the firmware (Section 5.1)


def build_schedule(rng, n_steps):
    """Random sequence of episodes covering the whole time line."""
    spec = {  # (probability, min_min, max_min)
        "normal": (0.50, 15, 70),
        "cooking": (0.30, 10, 45),
        "gas_leak": (0.12, 8, 25),
        "fire": (0.08, 6, 18),
    }
    names = list(spec)
    probs = np.array([spec[k][0] for k in names])
    eps, t, prev = [], 0, None
    while t < n_steps:
        k = rng.choice(names, p=probs)
        if k == prev and k != "normal":   # avoid back-to-back identical hazards
            continue
        dur = int(rng.uniform(spec[k][1], spec[k][2]) * 60 / DT)
        eps.append((k, t, min(t + dur, n_steps)))
        t += dur
        prev = k
    return eps


def simulate(days=7, seed=42):
    rng = np.random.default_rng(seed)
    n = int(days * 24 * 3600 / DT)
    t_idx = np.arange(n)
    hours = (t_idx * DT / 3600.0) % 24
    base_T = 23 + 2.0 * np.sin(2 * np.pi * (hours - 9) / 24)
    base_H = 46 + 5.0 * np.sin(2 * np.pi * (hours - 3) / 24)
    BASE_GAS = 320.0

    label = np.empty(n, dtype=object)
    ep_id = np.zeros(n, dtype=int)
    tgtT, tgtH, tgtG = base_T.copy(), base_H.copy(), np.full(n, BASE_GAS)
    p_motion = np.full(n, 0.25)

    for e, (k, a, b) in enumerate(build_schedule(rng, n)):
        label[a:b] = k
        ep_id[a:b] = e
        L = b - a
        prog = np.linspace(0, 1, L)
        if k == "cooking":
            dT, dH = rng.uniform(5, 14), rng.uniform(8, 25)
            g = rng.uniform(80, 520)
            if rng.random() < 0.2:           # burnt food / heavy smoke: hard negative
                g = rng.uniform(900, 1700)
            ramp = np.minimum(prog * 6, 1)
            tgtT[a:b] += dT * ramp; tgtH[a:b] += dH * ramp; tgtG[a:b] += g * ramp
            p_motion[a:b] = 0.9
        elif k == "gas_leak":
            peak = rng.uniform(1100, 4000)
            tgtG[a:b] += (peak - BASE_GAS) * prog ** rng.uniform(0.7, 1.5)
            tgtT[a:b] += rng.uniform(-0.5, 1.5) * prog
            p_motion[a:b] = 0.3
        elif k == "fire":
            dT = rng.uniform(15, 38)
            g = rng.uniform(600, 3000)
            ramp = prog ** rng.uniform(0.6, 1.3)
            tgtT[a:b] += dT * ramp; tgtH[a:b] -= rng.uniform(3, 14) * ramp
            tgtG[a:b] += g * ramp
            p_motion[a:b] = 0.2

    # fridge door events
    fridge = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        i += int(rng.exponential(2000 / DT * 3))           # ~ every 1.5-2 h on average
        d = max(1, int(rng.lognormal(np.log(10 / DT), 0.8)))  # median ~10 s, heavy tail
        fridge[i:i + d] = True
        i += d
    # motion (PIR) with hold time
    motion = np.zeros(n, dtype=bool)
    state, hold = False, 0
    for j in range(n):
        if hold > 0:
            hold -= 1
            motion[j] = True
        elif rng.random() < p_motion[j] * 0.08:
            hold = int(rng.integers(3, 15)); motion[j] = True

    # physical state with first-order lag + closed-loop edge controller
    T, H, G = base_T[0], base_H[0], BASE_GAS
    fan = False; light_hold = 0; fridge_run = 0
    out = {k: np.zeros(n) for k in ["T", "H", "G"]}
    act = {k: np.zeros(n, dtype=bool) for k in ["fan", "light", "buzzer"]}
    for j in range(n):
        aT, aH, aG = 0.012, 0.010, 0.03
        T += (tgtT[j] - T) * aT + rng.normal(0, 0.05)
        H += (tgtH[j] - H) * aH + rng.normal(0, 0.15)
        G += (tgtG[j] - G) * aG + rng.normal(0, 4)
        if fan:                              # ventilation pulls gas / heat down
            G -= (G - BASE_GAS) * 0.03
            T -= (T - base_T[j]) * 0.004
        T_m = T + rng.normal(0, 0.25)
        H_m = H + rng.normal(0, 0.9)
        drift = 8.0 * (j * DT / 86400.0)     # MQ sensor drift, ppm / day
        G_m = G + drift + rng.normal(0, 12 + 0.02 * G)
        out["T"][j], out["H"][j], out["G"][j] = T_m, H_m, G_m
        # edge logic (same thresholds as firmware: gas > 1500 ppm, fridge > 7 s)
        if G_m > 1500 or T_m > 45: fan = True
        elif G_m < 1200 and T_m < 42: fan = False
        light_hold = 10 if motion[j] else max(0, light_hold - 1)
        fridge_run = fridge_run + 1 if fridge[j] else 0
        act["fan"][j] = fan
        act["light"][j] = light_hold > 0
        act["buzzer"][j] = (G_m > 1500) or (T_m > 45) or (fridge_run * DT > 7)

    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-11-02", periods=n, freq=f"{DT}s"),
        "temperature": np.clip(out["T"], -10, 60).round(1),
        "humidity": np.clip(out["H"], 5, 99).round(1),
        "gas_ppm": np.clip(out["G"], 200, 5000).round(0),
        "motion": motion.astype(int),
        "fridge_open": fridge.astype(int),
        "fan_active": act["fan"].astype(int),
        "light_active": act["light"].astype(int),
        "buzzer_active": act["buzzer"].astype(int),
        "label": label,
        "episode_id": ep_id,
    })
    # sensor faults: DHT22 read errors (bursts of NaN) and ADC spikes
    for _ in range(int(0.0015 * n)):
        s = rng.integers(0, n - 5); df.loc[s:s + rng.integers(1, 4), ["temperature", "humidity"]] = np.nan
    spikes = rng.choice(n, int(0.001 * n), replace=False)
    df.loc[spikes, "gas_ppm"] = np.clip(df.loc[spikes, "gas_ppm"] * rng.uniform(2, 4, len(spikes)), 200, 5000).round(0)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="../data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = simulate(a.days, a.seed)
    df.to_csv(os.path.join(a.out, "kitchen_telemetry.csv"), index=False)
    # first messages in the exact MQTT JSON format of Section 5.3
    with open(os.path.join(a.out, "sample_mqtt_payloads.jsonl"), "w") as f:
        for r in df.head(20).itertuples():
            f.write(json.dumps({
                "device": "kitchen_esp32_node1", "ts": str(r.timestamp),
                "metrics": {"temperature": r.temperature, "humidity": r.humidity,
                            "gas_ppm": r.gas_ppm, "motion": bool(r.motion), "fridge_open": bool(r.fridge_open)},
                "actuators": {"fan_active": bool(r.fan_active), "light_active": bool(r.light_active),
                              "buzzer_active": bool(r.buzzer_active)}}) + "\n")
    print(df.shape); print(df.label.value_counts(normalize=True).round(3)); print(df.isna().sum())


if __name__ == "__main__":
    main()
