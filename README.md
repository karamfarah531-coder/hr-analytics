# HR Analytics: Attrition & Pay Equity

People analytics on a 1,200-employee company. The project answers:

1. **Who is leaving, and why?** → attrition by department, satisfaction, overtime, raises
2. **Are we paying fairly?** → like-for-like gender pay comparison (same department and level)
3. **Who might leave next?** → a machine-learning attrition-risk model and a retention watchlist

## Key findings (sample data)

- Overall attrition is **17%**, highest in **Sales (24%)** and **Customer Support (21%)**.
- Employees working **overtime leave at more than twice the rate** (29% vs 12%).
- Attrition falls steadily with satisfaction: **34% at score 1 vs 4% at score 5**.
- Pay is balanced overall (median gap ≈ 0%), but **8 department/level groups** have a gap over 5% and should be reviewed.
- The risk model (Random Forest, **ROC AUC 0.74**) flags the 30 current employees most likely to leave → `data/retention_watchlist.csv`, so HR can act before they resign.

## Charts

![Attrition drivers](charts/attrition_drivers.png)
![Model feature importance](charts/attrition_model_importance.png)

## How to run

```bash
pip install -r requirements.txt
python generate_data.py   # creates data/employees.csv (not stored in the repo)
python hr_analysis.py     # prints the findings, trains the model, saves the charts
```

## Data fields

`employee_id, department, level, gender, age, hire_date, tenure_years, monthly_salary, months_since_raise, overtime, satisfaction (1-5), performance (1-5), left_company`

All data is synthetic; no real employee information is used.

## Tools

Python · pandas · scikit-learn · matplotlib
