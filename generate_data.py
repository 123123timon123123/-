"""Generate a reproducible synthetic delivery-delay dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "delivery_data.csv"

def main():
    rng = np.random.default_rng(42)
    n = 1200
    distance = rng.uniform(1, 30, n)
    weather = rng.integers(0, 4, n)
    traffic = rng.integers(1, 6, n)
    load = rng.uniform(0.1, 1.0, n)
    weight = rng.uniform(0.1, 15, n)
    hour = rng.integers(8, 23, n)
    score = (0.055 * distance + 0.52 * weather + 0.34 * traffic
             + 1.10 * load + 0.035 * weight
             + 0.045 * np.maximum(0, 18 - hour)
             + rng.normal(0, 0.22, n))
    q1, q2 = np.quantile(score, [1/3, 2/3])
    target = np.where(score <= q1, 0, np.where(score <= q2, 1, 2))
    df = pd.DataFrame({
        "distance_km": distance.round(2),
        "weather": weather,
        "traffic_level": traffic,
        "courier_load": load.round(3),
        "package_weight_kg": weight.round(2),
        "hour": hour,
        "delay_risk": target
    })
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} rows to {OUT}")
    print(df["delay_risk"].value_counts().sort_index())

if __name__ == "__main__":
    main()
