# Sustainable Smart Building Energy Optimization Using Supervised Machine Learning

**Does a more accurate machine-learning model of a building make better air-conditioning decisions?**
A virtual Calgary office floor, ten supervised prediction models and three families of optimization, tested on
real 2025 Alberta electricity prices.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raadsr15/smart-building-energy-optimization/blob/main/notebooks/Applied_Optimization_Project_Code.ipynb)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![SciPy HiGHS](https://img.shields.io/badge/solver-SciPy%20HiGHS-informational)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

ENEL 680 (Applied Optimization), University of Calgary, Fall 2026 — Raad Sharif

<!-- FIGURE (hero): the 23 °C plan (left) and Planner C (right) on 28 August 2025.
     Current file: results/animations/compare_2025-08-28.gif (made by the notebook, Part 5). -->
<p align="center">
  <img src="results/animations/compare_2025-08-28.gif" width="820"
       alt="Animation: the usual 23 °C plan next to Planner C on 28 August 2025">
  <br><em>28 August 2025: the usual 23 °C plan (left) buys its cooling during the evening price spike;
  Planner C (right) cools the concrete at night and coasts. Day's bill: 12.15 CAD vs 7.59 CAD.</em>
</p>

<!-- PLACEHOLDER: links to add after grading -->
**Presentation video:** _add link_ · **Report (IEEE format):** _add link_ · **Slides:** _add link_

---

## Key results

| | |
|---|---|
| **Best practical method** | **Planner C**, a 4-neuron neural network solved exactly as a mixed-integer linear program: **71.44 CAD** for August vs 84.74 CAD for the usual 23 °C plan (**−15.7 %**), only 6.6 % above the perfect-knowledge lower bound (67.05 CAD), with 2 office hours outside 21–25 °C |
| **Question 1: does accuracy matter?** | **Yes.** With the optimizer held fixed, the model's 24-hour error and the decision's regret are strongly rank-correlated: Spearman **ρ = 0.88** (p = 0.0008) |
| **Question 2: which optimizer?** | **Fit the solver to the model:** linear models → LP/QP, a small ReLU network → MILP, tree ensembles → search only. With a good model, five metaheuristics end within a few dollars of each other |
| **Speed** | Learning-based methods (learning-assisted retrieval, Q-learning) plan a day in **under one second**, for a few percent more cost |
| **Where the savings come from** | Cooling moves into the cheap night: energy cost **−27 %**, emissions **−3 %** (one average grid emission factor) |
| **Warning** | A weak model can be worse than doing nothing: linear regression + LP broke comfort for 176 office hours |

## Contents

- [The problem](#the-problem) · [Research questions](#research-questions) · [Approach](#approach)
- [Virtual building](#the-virtual-building) · [Data](#data) · [Prediction models](#prediction-models)
- [Optimization methods](#optimization-methods) · [Results](#results) · [Quick start](#quick-start)
- [Repository structure](#repository-structure) · [Limitations](#limitations-and-future-work) · [Citation](#citation)

## The problem

Alberta's wholesale electricity price averaged about 43 CAD/MWh in summer 2025, but reached **790 CAD/MWh at 6 pm
on 28 August**, almost a hundred times more. A building's concrete stores "coolness" like a battery: cool it while
power is cheap, and the building coasts through the expensive afternoon. Most offices simply hold 23 °C all day.

<!-- FIGURE: pre-cooling with one knob (slide 3 of the presentation). PLACEHOLDER: add a screenshot of the slide as
     docs/figures/precool_slide.png and uncomment the line below. -->
<!-- <p align="center"><img src="docs/figures/precool_slide.png" width="760" alt="One-knob pre-cooling on 28 August"></p> -->

| Pre-cooling on 28 August (one knob) | 0 °C (23 °C plan) | 1 °C | 2 °C | 3 °C | Planner C (24 settings) |
|---|---|---|---|---|---|
| Day's bill (CAD) | 12.15 | 10.60 | 9.06 | 48.55 | **7.59** |
| AC electricity in the 4–6 pm spike (kWh) | 9.0 | 7.2 | 5.4 | 2.8 | 1.4 |
| Office hours outside 21–25 °C | 0 | 0 | 0 | 9 | 0 |

## Research questions

1. Does a more accurate supervised model of a building lead to better decisions: lower cost and emissions at the
   same comfort?
2. Which optimization method should use that model?

## Approach

<!-- FIGURE: framework diagram. Current file: docs/figures/framework.png (Fig. 1 of the report). -->
<p align="center"><img src="docs/figures/framework.png" width="560" alt="Framework: inputs, virtual building, training data, prediction models, optimization, closed-loop test, metrics"></p>

1. **Virtual building** — a physics model of one office floor, driven by real hourly weather and prices.
2. **Training data** — June and July with random thermostat settings; August is kept for testing.
3. **Ten prediction models** learn the next hour's room temperature and AC electricity.
4. **Optimization** — every method chooses tomorrow's 24 hourly settings at midnight.
5. **Closed-loop test** — the virtual building runs each plan on every August workday; the next day starts where
   the building actually ended up, so mistakes carry over.

**Objective (per day):** AC electricity × (pool price + carbon price) + a squared comfort penalty for office hours
outside 21–25 °C. Carbon: 95 CAD/t CO₂e (Alberta TIER, 2026) × 0.335 kg CO₂e/kWh = 31.8 CAD/MWh.
**Regret** = how much a method's bill exceeds the perfect-knowledge bill.

## The virtual building

One 500 m² middle floor of a Calgary office (25 m × 20 m), modelled as a **3R2C thermal network** (three thermal
resistances, two capacitances): the room air and furniture (2.5 kWh/°C, reacts in minutes) and the concrete slabs
and walls (20.4 kWh/°C, time constant about 78 hours). Each hour is solved exactly with the matrix exponential, and
six physics checks (energy balance, hand-worked example, exact versus tiny time steps, …) pass.

<!-- FIGURES: floor plan and heat circuit. Current files: results/figures/fig0a_floor_plan.png and fig0b_heat_circuit.png -->
<p align="center">
  <img src="results/figures/fig0a_floor_plan.png" width="47%" alt="Floor plan of the virtual office floor">
  <img src="results/figures/fig0b_heat_circuit.png" width="47%" alt="3R2C heat circuit">
</p>

| Setting | Value |
|---|---|
| Air conditioning (AC) | removes up to 50 kW of heat; coefficient of performance 3.0 (35 °C outside) to 5.0 (15 °C) |
| Lighting | 3.5 kW in office hours, with daylight dimming |
| Office hours / comfort band | workdays 07:00–18:00 / 21–25 °C |
| Plan to beat | 23 °C in office hours, AC off otherwise, daylight dimming on |

More detail: [docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md).

## Data

Calgary, 1 June – 31 August 2025, hourly (2,208 hours) — [`data/hourly_inputs.xlsx`](data/hourly_inputs.xlsx)
(same as [`data/hourly_inputs.csv`](data/hourly_inputs.csv)).

| Data | Source |
|---|---|
| Outdoor temperature and sunlight | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis), 51.05° N, 114.07° W |
| Hourly pool price (CAD/MWh) | [Alberta Electric System Operator (AESO)](https://www.aeso.ca), historical pool price report |
| Grid emission factor | 0.335 kg CO₂e/kWh (Government of Alberta / National Inventory Report) |

<!-- FIGURE: the inputs. Current file: results/figures/fig1_inputs.png -->
<p align="center"><img src="results/figures/fig1_inputs.png" width="820" alt="Hourly outdoor temperature, sunlight and pool price, summer 2025"></p>

## Prediction models

Ten supervised regression models from six families: linear regression, k-nearest neighbours, support vector
regression, Random Forest, Extra Trees, gradient boosting, histogram gradient boosting, XGBoost, and neural networks
with 10 and 4 hidden neurons. They are compared in a **24-hour recursive test** (each model feeds its own predictions
back in, exactly as a planner uses it) against ASHRAE Guideline 14.

<!-- FIGURE: 24-hour test accuracy. Current file: results/figures/fig4b_model_accuracy.png -->
<p align="center"><img src="results/figures/fig4b_model_accuracy.png" width="760" alt="24-hour error of the ten prediction models"></p>

Best: the 4-neuron network (mean absolute error 0.13 °C over a day); worst: linear regression (1.05 °C).
All pass Guideline 14, but they differ by about eight times.

## Optimization methods

| Family (course lectures) | Methods | Prediction model inside |
|---|---|---|
| **Exact mathematical programming** | Perfect-knowledge linear program (lower bound, and the Pareto front by the ε-constraint method); **Planner A**: linear regression + LP; **Planner A+**: quadratic program with a Karush–Kuhn–Tucker (KKT) check; **Planner C**: ReLU network written as a mixed-integer linear program (MILP), branch and bound in HiGHS | true physics; linear regression; 4-neuron network |
| **Metaheuristics** | Simulated annealing, genetic algorithm (**Planner B** with the Random Forest), particle swarm optimization, grey wolf optimizer, double-iterative grey wolf optimizer — same budget of about 1,200 predicted plans per day | any model |
| **Learning-based optimization** | Learning-assisted framework (iterative HDBSCAN clustering + DI-GWO + weighted k-nearest-neighbours retrieval); tabular Q-learning, practised in the building or in a digital twin | 4-neuron network |

**Planner C in one line:** each ReLU neuron *h = max(0, z)* becomes four linear constraints with one binary
variable δ — *h ≥ 0, h ≥ z, h ≤ z − L(1 − δ), h ≤ Uδ* — so the whole network, and the best plan for it, can be
found exactly by branch and bound.

## Results

August 2025, 20 workdays, closed loop. Full table: [`results/summary.md`](results/summary.md).

<!-- FIGURE (E2): the August bill of every method. Current file: results/figures/e2_method_comparison.png -->
<p align="center"><img src="results/figures/e2_method_comparison.png" width="860" alt="August bill of every method"></p>

| Method | Family | Bill (CAD) | Regret | Saving vs 23 °C plan | Office hours outside 21–25 °C | Planning time per day |
|---|---|---:|---:|---:|---:|---:|
| Perfect knowledge (LP) — lower bound | reference | 67.05 | 0.0 % | 20.9 % | 0 | 0.01 s |
| **C: neural network (4) + MILP** | exact | **71.44** | **6.6 %** | **15.7 %** | 2 | 30 s |
| GA + neural network (10) | metaheuristic | 73.95 | 10.3 % | 12.7 % | 0 | 1.9 s |
| GA + neural network (4) | metaheuristic | 74.20 | 10.7 % | 12.4 % | 1 | 1.8 s |
| PSO + neural network (4) | metaheuristic | 74.39 | 10.9 % | 12.2 % | 0 | 1.8 s |
| GWO + neural network (4) | metaheuristic | 76.36 | 13.9 % | 9.9 % | 0 | 1.8 s |
| Q-learning (practised in the building) | learning-based | 77.16 | 15.1 % | 8.9 % | 2 | 0.05 s |
| Learning-assisted: retrieval + short DI-GWO | learning-based | 77.48 | 15.6 % | 8.6 % | 0 | 0.9 s |
| DI-GWO + neural network (4) | metaheuristic | 77.78 | 16.0 % | 8.2 % | 0 | 1.9 s |
| SA + neural network (4) | metaheuristic | 79.74 | 18.9 % | 5.9 % | 0 | 1.9 s |
| 23 °C plan + daylight dimming | reference | 84.74 | 26.4 % | 0.0 % | 0 | — |
| A+: linear regression + QP | exact | 100.73 | 50.2 % | −18.9 % | 8 | 3.5 s |
| B: Random Forest + GA | metaheuristic | 174.11 | 159.7 % | −105.5 % | 26 | 17 s |
| A: linear regression + LP | exact | 1,963.55 | 2,828.6 % | −2,217 % | 176 | 1.7 s |

### The fair test (E3): same genetic algorithm, only the model changes

<!-- FIGURE (E3): accuracy vs regret. Current file: results/figures/e3_fair_test.png -->
<p align="center"><img src="results/figures/e3_fair_test.png" width="760" alt="24-hour error against regret for every prediction model"></p>

Spearman ρ = 0.88 (p = 0.0008). Accuracy is not everything: tree ensembles with similar errors can give very
different regrets, because their step-shaped predictions can mislead the search.

### Convergence (E4), the cost–comfort Pareto front (E5) and where the savings come from (E6)

<!-- FIGURES (E4, E5, E6). Current files: results/figures/e4_metaheuristics.png, e5_pareto_front.png, e6_workday_profile.png -->
<p align="center">
  <img src="results/figures/e4_metaheuristics.png" width="49%" alt="Convergence of the five metaheuristics">
  <img src="results/figures/e5_pareto_front.png" width="49%" alt="Pareto front of cost against comfort">
</p>
<p align="center"><img src="results/figures/e6_workday_profile.png" width="820" alt="Average August workday: price and AC use by method"></p>

More charts in [`results/figures/`](results/figures): the Q-learning learning curve (`e4_qlearning.png`), the
learning-assisted clusters (`e2_learning_assisted.png`), one day in detail (`e6_example_day.png`) and the floor at
3 pm (`fig0d_compare_at_3pm.png`).

## Quick start

### Google Colab (recommended — one notebook, one input file)

1. Click **Open in Colab** above (or upload [`notebooks/Applied_Optimization_Project_Code.ipynb`](notebooks/Applied_Optimization_Project_Code.ipynb)).
2. **Runtime → Run all**, and choose [`data/hourly_inputs.xlsx`](data/hourly_inputs.xlsx) when asked.
3. Set `QUICK = True` in the first code cell for a 15-minute check (first 5 August workdays); the full month takes
   about 80 minutes on the free CPU runtime. Everything is downloaded as `topic38_outputs.zip` at the end.

Every line of code is in the notebook's cells (Parts 1–5: building, prediction models, optimization methods,
August experiments, animations), with explanations between them.

### On your own computer

```bash
git clone https://github.com/raadsr15/smart-building-energy-optimization.git
cd smart-building-energy-optimization
pip install -r requirements.txt

python src/run_baseline.py        # the 23 °C plan, with and without daylight dimming
python src/training_data.py       # June–July training data with random settings
python src/prediction_models.py   # train and test the ten prediction models (E1)
python src/experiments.py         # every method on August, tables and charts (E2–E6); add --quick for 5 days
python src/visualize_building.py  # floor plan, heat circuit, animations of 28 August
python src/precool_one_knob.py    # the one-knob example
python -m pytest tests            # physics checks and checks of every method (15 tests)
```

`src/fetch_data.py` and `src/prepare_data.py` rebuild `data/hourly_inputs.csv` from the original sources
(check-sums in [docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md)).

## Repository structure

```
├── notebooks/
│   ├── Applied_Optimization_Project_Code.ipynb   the whole project, end to end, for Google Colab
│   └── build_end_to_end.py                       builds the notebook from src/ and tests/
├── src/
│   ├── building.py            virtual building: 3R2C model, exact hourly step, AC, lighting with dimming
│   ├── run_baseline.py        the 23 °C plan
│   ├── training_data.py       random-setting training data (June–July) and test data (August)
│   ├── prediction_models.py   ten supervised models, 24-hour test, ASHRAE Guideline 14
│   ├── planning_common.py     what every planner shares (state at midnight, the bill, model roll-outs)
│   ├── exact_methods.py       perfect-knowledge LP, Pareto front, Planner A (LP), A+ (QP + KKT), C (MILP)
│   ├── metaheuristics.py      SA, GA, PSO, GWO, DI-GWO
│   ├── learning_methods.py    learning-assisted framework (I-HDBSCAN + DI-GWO + weighted k-NN), Q-learning
│   ├── experiments.py         closed-loop August test, experiments E2–E6, tables and charts
│   ├── visualize_building.py  floor plan, heat circuit, animations
│   ├── precool_one_knob.py    one knob vs 24 settings on 28 August
│   ├── fetch_data.py, prepare_data.py, progress.py
├── tests/                     physics checks and method checks (pytest)
├── data/                      hourly_inputs.xlsx / .csv (the only input), raw downloads
├── results/                   tables (summary, fair test, model accuracy, Pareto), figures/, animations/
├── references/                references of the report (IEEE list, BibTeX)
└── docs/                      technical notes, figures for this README
```

## Limitations and future work

- Perfect day-ahead forecasts of weather and prices; one simulated floor; one test month (August 2025); one average
  grid emission factor; wholesale pool price only.
- A simplified 3R2C building model instead of a whole-building simulator such as EnergyPlus. Running EnergyPlus
  inside the machine-learning and optimizer loop is hard: it must be coupled hour by hour (co-simulation, for example
  [BOPTEST](https://boptest.net)), the study needs a very large number of building runs (about 1.28 million practice
  days for Q-learning alone), and only a linear model gives the exact optimum that regret is measured against.
  The results compare the methods; they are not the exact savings of a real building.
- **Future work:** forecast errors, hourly marginal emission factors, winter heat-pump operation, decision-focused
  training, and coupling the same pipeline to EnergyPlus through co-simulation.

## Citation

If this project is useful to you, please cite it (GitHub also shows **Cite this repository**, from
[`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{sharif2026smartbuilding,
  author       = {Raad Sharif},
  title        = {Sustainable Smart Building Energy Optimization Using Supervised Machine Learning},
  year         = {2026},
  howpublished = {\url{https://github.com/raadsr15/smart-building-energy-optimization}},
  note         = {ENEL 680 course project, University of Calgary}
}
```

## Acknowledgements

- Dr. Rafee Al Ahsan, instructor of ENEL 680 (Applied Optimization), University of Calgary, for the course and the
  project topic.
- Weather data: [Open-Meteo.com](https://open-meteo.com) (Zippenfenig, 2023, doi:10.5281/zenodo.7970649), licensed
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); derived from ERA5 (Copernicus Climate Change
  Service). Prices: Alberta Electric System Operator.
- AI assistance (Claude, Anthropic) was used during the project; every use is logged in [`AI_USE_LOG.md`](AI_USE_LOG.md).

## License

Code: [MIT License](LICENSE). Weather data in `data/` remain under CC BY 4.0 (Open-Meteo); pool prices are AESO data.

<!-- PLACEHOLDER: contact -->
**Contact:** Raad Sharif — _add email or LinkedIn_
