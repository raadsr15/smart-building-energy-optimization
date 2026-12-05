# Technical notes

Detailed notes behind the main [README](../README.md): data, the virtual building, the 23 °C plan, the prediction models and the full results table.

## Project

ENEL 680 (Fall 2026), Topic 38 — Raad Sharif, University of Calgary.

**Question.** Does a more accurate supervised machine-learning model of a building give better
air-conditioning decisions (lower cost and emissions at the same comfort), and which optimization
method should use it?

**Answer (August 2025, closed-loop test).** Yes: with the search held fixed, prediction error and
regret are strongly rank-correlated (Spearman ρ = 0.88, p = 0.0008). The 4-neuron neural network
written as a mixed-integer linear program (Planner C) gave the lowest bill of the practical methods,
71.44 CAD, 15.7% below the 23 °C plan; the five metaheuristics with the same network differed little.

## How to run

**Google Colab (everything in one notebook):** open `notebooks/Applied_Optimization_Project_Code.ipynb` in Colab,
Runtime → Run all, and upload `data/hourly_inputs.xlsx` (or `data/hourly_inputs.csv`) when asked. Every line of code is in
the notebook's cells; nothing else is needed. About 80 minutes on the normal CPU runtime (`QUICK = True`: about 15 minutes).

**On your computer** (Python 3.10+, `pip install -r requirements.txt`):

```
python src/fetch_data.py         # download weather and prices (check-sums below)
python src/prepare_data.py       # line up the hours -> data/hourly_inputs.csv
python src/run_baseline.py       # the 23 °C plan, with and without daylight dimming
python src/training_data.py      # random-setting training data (June-July) and test data (August)
python src/prediction_models.py  # train and test the ten prediction models (E1)
python src/experiments.py        # every optimization method on August, then tables and figures (E2-E6)
                                 #   two terminals: --worker 1/2 and --worker 2/2, then --assemble
python src/visualize_building.py # floor plan, heat circuit, animations of 28 August
python src/precool_one_knob.py   # one knob vs Planner C on 28 August (slide 3)
python -m pytest tests           # physics checks and checks of every optimization method
```

## Folder layout

```
src/building.py            the virtual building (3R2C, exact hourly step, AC, lighting with dimming)
src/fetch_data.py          download weather (Open-Meteo, ERA5) and pool prices (AESO)
src/prepare_data.py        line up the hours
src/run_baseline.py        the 23 °C plan with and without daylight dimming
src/training_data.py       random-setting training data and the August test data
src/prediction_models.py   ten supervised models, 24-hour recursive test, ASHRAE Guideline 14
src/planning_common.py     what every planner shares: the State at midnight, the bill, model rollouts
src/exact_methods.py       exact mathematical programming: perfect-knowledge LP (and Pareto front),
                           Planner A (LP), A+ (QP + KKT check), Planner C (ReLU network as MILP)
src/metaheuristics.py      SA, GA (Planner B uses it with the Random Forest), PSO, GWO, DI-GWO
src/learning_methods.py    learning-assisted framework (I-HDBSCAN + DI-GWO + weighted k-NN), Q-learning
src/experiments.py         the closed-loop August test, experiments E2-E6, tables and figures
src/visualize_building.py  floor plan, heat circuit and animations
src/precool_one_knob.py    one knob vs 24 settings on 28 August
src/progress.py            progress bars
tests/                     physics checks (test_building.py) and method checks (test_methods.py)
notebooks/Applied_Optimization_Project_Code.ipynb   the whole project, end to end, in one Colab notebook
                           (build_end_to_end.py places the code of src/ and tests/ in its cells)
results/                   tables (summary.csv, fair_test.csv, model_accuracy_all.csv, pareto.csv, ...),
                           figures/ (e2-e6 = experiments), animations/, summary.md
references/                the 58 references of the report (README, IEEE list, BibTeX, link shortcuts)
papers/                    PDFs of the references that could be downloaded
presentation/              slides and speaker notes
report/                    the IEEE-format report (Word and PDF)
```

## Data (Calgary, 1 June – 31 August 2025, 2,208 hours)

| Data | Source | Notes |
|---|---|---|
| Outdoor temperature (2 m) and sunlight on flat ground | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis), point 51.05° N, 114.07° W | Local time (America/Edmonton). Sunlight is the average over the hour *before* each time stamp. |
| Hourly pool price (wholesale electricity) | [Alberta Electric System Operator (AESO) Historical Pool Price report](http://ets.aeso.ca/ets_web/ip/Market/Reports/HistoricalPoolPriceReportServlet?beginDate=06012025&endDate=09012025&contentType=html) | Canadian dollars per megawatt-hour, "hour ending" format (HE 01 = 00:00–01:00). |
| Grid emissions | [Government of Alberta](https://www.alberta.ca/albertas-greenhouse-gas-emissions-reduction-performance), from Environment and Climate Change Canada National Inventory Report 2026 | 335 g CO2e per kWh (2024). |

**Check-sums.** `fetch_data.py` prints these. If yours match, your data is
identical to the data used here.

| Check | Value |
|---|---|
| hours | 2208 |
| sum_temp_x10 | 356996 |
| sum_solar | 552447 |
| sum_price_x100 | 9431681 |
| weighted_temp_x10 | 405065458 |
| weighted_solar | 578788541 |
| weighted_price_x100 | 10805148994 |

**How the hours are lined up** (`prepare_data.py`): row 14:00 means the hour
14:00–15:00. It gets the temperature stamped 14:00, the sunlight stamped 15:00
(Open-Meteo stamps sunlight at the end of its hour) and the AESO price for
hour-ending 15.

## The virtual building

One typical floor of a tall office building: 25 m × 20 m (500 m²), 3 m
ceilings, treated as one open zone. The floors above and below are offices at
about the same temperature, so no heat flows through the floor or ceiling; heat
only enters through the outside walls, windows and air leaks. The floor has two
heat stores — the **air** (fast) and the **walls and floor slabs** (slow) —
drawn as a resistance–capacitance circuit (3R2C):

```
outdoor --R_window----------------------- air     (windows + air leaks)
outdoor --R_wall---- walls/slabs --R_inside-- air (heat soaks through the walls)

C_air  dT_air/dt  = (T_out − T_air)/R_window + (T_mass − T_air)/R_inside + g_air − Q_cool
C_mass dT_mass/dt = (T_out − T_mass)/R_wall  + (T_air − T_mass)/R_inside + g_mass
```

Each hour is solved exactly (matrix exponential), so the model stays linear:
`x[k+1] = Φ x[k] + Γ u[k]`.

| Setting | Value |
|---|---|
| Geometry | 90 m of outside wall, 30% glass (81 m² windows, 189 m² solid wall); no roof, no ground |
| Heat stores | air 2.5 + walls and floor slabs 20.4 = 22.9 kWh per °C (ISO 13790 "medium" building) |
| Heat loss | windows 0.154 + air leaks 0.100 + walls 0.047 = 0.30 kW per °C (U-values 1.9 and 0.25 W/m²K; 0.2 air changes per hour) |
| Resistances | windows + air leaks 3.93, walls 21.0, surfaces to air 0.2 °C per kW |
| Time constants | 78 h for the whole floor, 0.43 h for the air to settle toward the walls |
| Heat from people and computers | 8.75 kW in office hours (50 people, 10 W/m² computers), 1.5 kW otherwise |
| Lights | 3.5 kW in office hours (7 W/m²), off otherwise; heat goes into the room |
| Daylight dimming (optional) | half of the lights dim with sunlight, down to 10% at 250 W/m² |
| Heat split | indoor gains 50% to the air; sunshine 20% to the air, 80% to walls and floor |
| Sunlight let in | 13.0 m² × sunlight (81 m² glass × 0.4 × 0.4) |
| AC | removes up to 50 kW of heat; efficiency (COP) 3.0 at 35 °C to 5.0 at 15 °C outside |
| Office hours | workdays 07:00–18:00 (holidays: 1 July, 4 August) |
| Comfort zone | 21–25 °C in office hours |

## Baseline result: the 23 °C plan (whole summer)

| Measure | 23 °C plan | + daylight dimming |
|---|---|---|
| AC electricity | 2,620 kWh | 2,410 kWh |
| Lighting electricity | 2,426 kWh | 1,410 kWh |
| Total electricity | 5,046 kWh | 3,820 kWh |
| Energy cost at pool price | 204.40 CAD | 156.29 CAD |
| Emissions | 1,690 kg CO2e | 1,280 kg CO2e |
| Office hours outside 21–25 °C | 0 of 693 | 0 of 693 |

Full table: [`results/baseline_summary.md`](../results/baseline_summary.md).

![Baseline week](../results/figures/fig2_baseline_week.png)

**What the baseline shows:** the AC runs hardest in the afternoon, when
prices are higher, and is off all night, when prices are lowest and the air
outside is cool (so the AC is more efficient). The walls and floor stay warm
overnight and keep heating the air. The floor is heavy (about 78 hours to drift
most of the way to outdoor temperature), so cooling it early and letting it
coast is the main opportunity for the optimizer. Daylight dimming alone cuts
lighting electricity by 42% and AC electricity by 8% (less heat from the lights).

## Prediction models (E1)

Ten supervised models from six families predict the next hour's room temperature and AC electricity:
linear regression, k-nearest neighbours, support vector regression, Random Forest, Extra Trees,
gradient boosting, histogram gradient boosting, XGBoost, and neural networks with 10 and 4 hidden
neurons. Results: [`results/model_accuracy.md`](../results/model_accuracy.md); XGBoost was run in
Google Colab (`results/external/`) because it cannot be installed in the offline environment.

## Optimization methods and results (E2-E6)

All methods plan every August workday; the virtual building runs each plan. Bill = energy at pool
price + carbon at 95 CAD/t + comfort penalty. Regret = excess over the perfect-knowledge LP.

| Method | Family | Bill (CAD) | Regret (%) | Saving vs 23 °C (%) | Hours outside 21-25 °C | s/day |
|---|---|---|---|---|---|---|
| Perfect knowledge (LP) | reference plans | 67.05 | 0.0 | 20.9 | 0 | 0.01 |
| C: neural network (4) + MILP | exact mathematical programming | 71.44 | 6.6 | 15.7 | 2 | 30.00 |
| GA + neural network (10) | metaheuristics | 73.95 | 10.3 | 12.7 | 0 | 1.88 |
| GA + neural network (4) | metaheuristics | 74.20 | 10.7 | 12.4 | 1 | 1.84 |
| PSO + neural network (4) | metaheuristics | 74.39 | 10.9 | 12.2 | 0 | 1.82 |
| GWO + neural network (4) | metaheuristics | 76.36 | 13.9 | 9.9 | 0 | 1.81 |
| Q-learning, practised in the building | learning-based optimization | 77.16 | 15.1 | 8.9 | 2 | 0.05 |
| Learning-assisted: retrieval + short DI-GWO | learning-based optimization | 77.48 | 15.6 | 8.6 | 0 | 0.92 |
| DI-GWO + neural network (4) | metaheuristics | 77.78 | 16.0 | 8.2 | 0 | 1.92 |
| Q-learning, practised in the digital twin | learning-based optimization | 77.98 | 16.3 | 8.0 | 0 | 0.05 |
| Learning-assisted: retrieval only | learning-based optimization | 79.19 | 18.1 | 6.6 | 0 | 0.05 |
| SA + neural network (4) | metaheuristics | 79.74 | 18.9 | 5.9 | 0 | 1.87 |
| GA + XGBoost | metaheuristics | 83.08 | 23.9 | 2.0 | 5 | 6.52 | Colab run
| 23 °C plan + dimming | reference plans | 84.74 | 26.4 | 0.0 | 0 | 0.00 |
| GA + support vector regression | metaheuristics | 86.83 | 29.5 | -2.5 | 7 | 4.23 |
| GA + histogram gradient boosting | metaheuristics | 95.80 | 42.9 | -13.0 | 8 | 9.79 |
| A+: linear regression + QP | exact mathematical programming | 100.73 | 50.2 | -18.9 | 8 | 3.53 |
| 23 °C plan (no dimming) | reference plans | 110.42 | 64.7 | -30.3 | 0 | 0.00 |
| GA + gradient boosting | metaheuristics | 119.06 | 77.6 | -40.5 | 19 | 3.10 |
| GA + Extra Trees | metaheuristics | 123.32 | 83.9 | -45.5 | 18 | 17.92 |
| B: Random Forest + GA | metaheuristics | 174.11 | 159.7 | -105.5 | 26 | 17.13 |
| GA + k-nearest neighbours | metaheuristics | 497.24 | 641.6 | -486.8 | 93 | 2.43 |
| GA + linear regression | metaheuristics | 839.04 | 1,151.4 | -890.1 | 123 | 1.45 |
| A: linear regression + LP | exact mathematical programming | 1,963.55 | 2,828.6 | -2,217.0 | 176 | 1.72 |

Fair test (same GA, every model): Spearman ρ = 0.88 (p = 0.0008). Full report: [`results/summary.md`](../results/summary.md).

![Fair test](../results/figures/e3_fair_test.png)

## Limitations

- Perfect day-ahead forecast of weather and prices; one simulated floor; August 2025 as the test month.
- Cost uses the wholesale pool price only (no delivery or retail charges); one average emission factor.
- No heater: a few cool mornings start below 21 °C. One thermal zone; no mechanical ventilation.
- A simplified 3R2C building model instead of a whole-building simulator such as EnergyPlus. Running EnergyPlus together with the machine-learning models and many optimizers in one loop is hard: it is a separate program that must be coupled hour by hour (co-simulation, for example BOPTEST), the study needs a very large number of building runs (about 1.28 million practice days for Q-learning alone), and only a linear model gives the exact perfect-knowledge optimum that regret is measured against. The results compare the methods; they are not the exact savings of a real building.

## AI use

See [`AI_USE_LOG.md`](../AI_USE_LOG.md).
