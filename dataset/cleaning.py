import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "data" / "real"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(HERE.parent / "household_power_consumption.txt", sep=";",
                 usecols=["Global_active_power"], na_values="?")
h = df["Global_active_power"].dropna().to_numpy()
print("bars after removing missing values:", len(h))

np.savetxt(OUT / f"power_n{len(h)}.txt", h, fmt="%.3f")
for n in [10**3, 10**4, 10**5, 10**6]:
    np.savetxt(OUT / f"power_n{n}.txt", h[:n], fmt="%.3f")
print("done")