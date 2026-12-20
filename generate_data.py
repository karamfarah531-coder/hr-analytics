"""Generate a sample HR dataset for a 1,200-person company (data/employees.csv)."""
from pathlib import Path

import numpy as np
import pandas as pd

DEPTS = {  # department: (share of staff, base salary JOD/month)
    "Engineering": (.25, 1400), "Sales": (.2, 900), "Customer Support": (.18, 650),
    "Operations": (.15, 800), "Finance": (.08, 1100), "Marketing": (.08, 950), "HR": (.06, 850),
}
LEVELS = ["Junior", "Mid", "Senior", "Lead"]


def main(n: int = 1200, seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    dept = rng.choice(list(DEPTS), n, p=[v[0] for v in DEPTS.values()])
    level = rng.choice(LEVELS, n, p=[.35, .35, .2, .1])
    lvl_mult = pd.Series(level).map({"Junior": 0.8, "Mid": 1.0, "Senior": 1.35, "Lead": 1.7}).values
    tenure = np.round(rng.gamma(2, 1.6, n), 1)
    satisfaction = rng.integers(1, 6, n)
    overtime = rng.random(n) < np.where(np.isin(dept, ["Customer Support", "Sales"]), .4, .2)
    gender = rng.choice(["Female", "Male"], n, p=[.42, .58])
    salary = np.array([DEPTS[d][1] for d in dept]) * lvl_mult * rng.normal(1, .08, n) * (1 + tenure * .015)
    last_raise = rng.integers(0, 37, n)  # months since last raise

    # Leaving probability driven by realistic factors
    logit = (-3.0 + 1.4 * overtime - 0.8 * (satisfaction - 3) + 0.06 * last_raise
             - 0.25 * np.minimum(tenure, 6) + 0.6 * (level == "Junior"))
    left = rng.random(n) < 1 / (1 + np.exp(-logit))

    hire = pd.Timestamp("2025-12-31") - pd.to_timedelta((tenure * 365).astype(int), unit="D")
    df = pd.DataFrame({
        "employee_id": [f"E{i:04d}" for i in range(1, n + 1)],
        "department": dept, "level": level, "gender": gender,
        "age": np.clip((24 + tenure + rng.normal(6, 5, n)).astype(int), 21, 62),
        "hire_date": hire.date, "tenure_years": tenure,
        "monthly_salary": salary.round(0).astype(int),
        "months_since_raise": last_raise, "overtime": overtime,
        "satisfaction": satisfaction, "performance": rng.choice([1, 2, 3, 4, 5], n, p=[.05, .15, .45, .25, .1]),
        "left_company": left,
    })
    out = Path(__file__).parent / "data" / "employees.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {n} employees to {out} (attrition {left.mean():.1%})")


if __name__ == "__main__":
    main()
