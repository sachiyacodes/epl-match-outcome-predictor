<div align="center">

# Touchline

[![CI](https://github.com/sachiyacodes/epl-match-outcome-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/sachiyacodes/epl-match-outcome-predictor/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements-lock.txt)
[![Next.js 16](https://img.shields.io/badge/Next.js-16-111111?logo=nextdotjs)](frontend/package.json)
[![License: MIT](https://img.shields.io/badge/Code-MIT-176B50)](LICENSE)

</div>

Touchline estimates the chance of a home win, a draw or an away win for a Premier League match, and shows the result in a dashboard on your own computer. It is for people who want a football prediction project they can check: the match data, the tests and the failed experiment are all in the repository.

[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Limits](#limits) · [Technical guide](docs/REPRODUCIBILITY.md)

![Touchline desktop dashboard showing Arsenal–Chelsea home, draw, and away probabilities](docs/images/dashboard-desktop.png)

*Real output for a made-up fixture: Arsenal–Chelsea on August 1, 2026. The data ends May 24, 2026, so this is not a live forecast. More screenshots: [evaluation page](docs/images/evaluation.png), [mobile](docs/images/dashboard-mobile.png).*

## Quick start

You need **Git**, **Python 3.12** and **Node.js 24 LTS**. No account, paid API or database is needed.

**1. Start the prediction server**

Windows (PowerShell):

```powershell
git clone https://github.com/sachiyacodes/epl-match-outcome-predictor.git
cd epl-match-outcome-predictor
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
$env:PYTHONPATH = 'backend'
.\.venv\Scripts\python.exe -m epl.audit
.\.venv\Scripts\python.exe -m epl.restore_model
.\.venv\Scripts\python.exe -m uvicorn epl.api:app --host 127.0.0.1 --port 8000
```

Mac and Linux:

```bash
git clone https://github.com/sachiyacodes/epl-match-outcome-predictor.git
cd epl-match-outcome-predictor
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
export PYTHONPATH=backend
.venv/bin/python -m epl.audit
.venv/bin/python -m epl.restore_model
.venv/bin/python -m uvicorn epl.api:app --host 127.0.0.1 --port 8000
```

`epl.audit` checks the match files against their checksums. `epl.restore_model` rebuilds the model from the saved experiment; it does not repeat the model search.

**2. Start the dashboard** in a second terminal, from the project folder (all systems):

```bash
cd frontend
npm ci
npm run dev
```

Open the [dashboard](http://127.0.0.1:3000) or the [API docs](http://127.0.0.1:8000/docs). Press `Ctrl+C` in each terminal to stop.

**If something looks wrong**

- Windows: if `py` opens the Microsoft Store, use the full path of your Python 3.12 program instead.
- Mac and Linux: after `epl.restore_model`, Git lists two changed files, `baseline-metrics.json` and `selected-metrics.json`. Only their line endings differ. To undo it, run `git restore artifacts/research-v2/baseline-metrics.json artifacts/research-v2/selected-metrics.json`.

## Results

The models were tested on the 380 matches of the 2025/26 season, which were not used to choose them.

| 2025/26 season, 380 matches | Correct | Accuracy ↑ | Log loss ↓ | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: |
| Always pick the home team | 162 | 42.63% | – | – |
| **Baseline (in use)** | 181 | **47.63%** | 1.048861 | 0.631972 |
| Challenger (rejected) | 179 | 47.11% | **1.030215** | **0.619025** |

The baseline got 19 more matches right than always picking the home team, a gain of 5 percentage points.

**Why was the challenger rejected?** Its log loss was better, meaning its probabilities were closer to what happened. But the rules, written before the test, also said it had to pick more correct results than the baseline, by a margin unlikely to be luck. It picked two fewer: 179 against 181. The difference is −0.53 percentage points, with an approximate 95% range of −4.44 to +3.58. So it failed the accuracy rule, and the baseline stayed. The rules were not changed afterwards.

**Weak spot:** neither model ever picked a draw as the most likely result, so both missed all 104 draws.

In a separate small study on 130 matches from 2018, adding shot-quality data gave two more correct predictions (43.85% to 45.38%). That is too few to prove anything. [Full model report](MODEL_REPORT.md) · [Shot-quality study](artifacts/shot-quality/README.md)

## How it works

```mermaid
flowchart LR
    A[Match results] --> B[Checksum and fixture checks]
    B --> C[Features from earlier dates only]
    C --> D[Test in date order]
    D --> E[Promotion rules]
    E --> F[FastAPI server]
    F --> G[Next.js dashboard]
```

Each prediction uses only matches from earlier dates. During testing, the models were refitted at the start of every month. The model in use is multinomial logistic regression. The search also tried Elo and form features, boosting, Poisson and Dixon–Coles models; the challenger is a Poisson model.

| Part | Where |
| --- | --- |
| Data checks, features, models, API | [`backend/epl/`](backend/epl/) |
| Dashboard | [`frontend/app/`](frontend/app/) |
| Match data and corrections | [`data/audited/`](data/audited/) |
| Saved rules, predictions and scores | [`artifacts/research-v2/`](artifacts/research-v2/) |

To ask the API directly, send `POST /predict` a home team, an away team and a date. [API details](docs/REPRODUCIBILITY.md#api-and-checks).

## Data

- **6,080 real matches**, 2010/11 to 2025/26, from OpenFootball. The source files are fixed by checksum.
- **66 wrong dates** in the source were corrected, each with evidence. The original files are kept unchanged.
- **380 matches** (2017/18) were also checked against Wyscout, with no conflicts. The other 5,700 passed structure checks only.
- Synthetic matches appear only in tests.

[Data sources and licences](DATA_SOURCES.md) · [Independent check](data/verification/README.md)

## Limits

- This is a research and portfolio project. It does not promise accuracy or betting profit.
- It has no live fixtures, injuries, line-ups or odds, and it does not update itself.
- It runs on your computer only; there is no public website.
- The 2025/26 test season has now been seen. A fair new test needs later matches.

## Run the checks

Windows, from the project folder:

```powershell
$env:PYTHONPATH = 'backend'
.\.venv\Scripts\python.exe -m pytest -q
```

Mac and Linux:

```bash
PYTHONPATH=backend .venv/bin/python -m pytest -q
```

Dashboard, all systems: `cd frontend`, then `npm test`, `npm run typecheck` and `npm run build`. There are 98 backend tests and 4 dashboard tests; [CI](https://github.com/sachiyacodes/epl-match-outcome-predictor/actions) runs the backend on Windows and Linux.

## License

Code: [MIT](LICENSE). The data has its own terms: OpenFootball is CC0 and Wyscout is CC BY 4.0; see [DATA_SOURCES.md](DATA_SOURCES.md). This project is not affiliated with the Premier League or its data providers.
