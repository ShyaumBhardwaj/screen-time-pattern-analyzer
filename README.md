# Screen Time Pattern Analyzer

[![CI](https://github.com/ShyaumBhardwaj/screen-time-pattern-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/ShyaumBhardwaj/screen-time-pattern-analyzer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Ingests exported device-usage data (Android, iOS/macOS Screen Time, ActivityWatch), engineers
behavioural features, and forecasts **low-focus periods before they start**, then turns the
forecast into a small number of well-timed nudges with a plain-language reason attached.

**Python · Pandas · scikit-learn · time-series modelling · scheduled ETL · feature store · Streamlit**

![Forecast timeline](docs/img/forecast.png)

<sub>Risk that a low-focus stretch starts within the next hour (blue), scored every 15 minutes.
Red bands are windows that turned out low-focus; diamonds are the nudges that would have been
sent. Data shown is synthetic (see [Honest metrics](#honest-metrics)).</sub>

---

## What it does

| | |
|---|---|
| **Ingestion** | Adapters for Android `UsageStatsManager` event exports, the iOS/macOS `knowledgeC.db` Screen Time database, and ActivityWatch bucket exports (AFK-aware). Everything normalises to one canonical event schema. A realistic synthetic generator lets the whole project run without any personal data. |
| **Scheduled ETL** | Idempotent (SHA-256 file manifest), deduplicating, partitioned Parquet warehouse. `screentime schedule --every 15m` polls an inbox with a lock file, stale-lock recovery and a run log; `screentime run` is the cron/systemd entry point. |
| **Behavioural features** | Session length, app-switch rate, pickups, short-session share, category mix, 1h/3h trends, time-of-day, minutes since the last low-focus stretch, and deviation from the person's own 7-day baseline. |
| **Feature store** | Two versioned feature views, computed once and served to both training (point-in-time correct offline store) and scoring (SQLite online store). Incremental materialisation with watermarks and a late-data margin; refuses to mix rows from changed feature code. |
| **Model** | Forecasts the *onset* of a low-focus window within 60 minutes. Walk-forward validation with an embargo, compared against a per-person time-of-day baseline, with a precision-constrained alert threshold, cool-down nudges and permutation-importance precursors. |
| **Dashboard** | Streamlit: live risk and "what's driving it", usage trends, a day-by-day forecast timeline, model quality vs. baselines and calibration, and pipeline health. |

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Raw exports"]
        A["Android<br/>UsageEvents CSV"]
        I["iOS / macOS<br/>knowledgeC.db"]
        W["ActivityWatch<br/>JSON export"]
        S["Synthetic<br/>generator"]
    end

    subgraph ETL["Scheduled ETL  (screentime schedule / run)"]
        D["detect format<br/>+ adapter"] --> N["normalise to<br/>canonical events"]
        N --> M["SHA-256 manifest<br/>dedupe + upsert"]
    end

    WH[("Parquet warehouse<br/>user_id / date")]

    subgraph FS["Feature store"]
        V1["window_stats v1<br/>per 15-min window"] --> V2["rolling_context v1<br/>1h/3h trends, baseline,<br/>time of day"]
        OFF[("Offline store<br/>Parquet, full history")]
        ON[("Online store<br/>SQLite, latest row")]
        V1 & V2 --> OFF
        V1 & V2 --> ON
    end

    subgraph ML["Model"]
        L["onset labels"] --> J["point-in-time<br/>join"]
        J --> T["walk-forward CV<br/>+ holdout"]
        T --> R[("model + model card")]
    end

    A & I & W & S --> D
    M --> WH --> V1
    OFF --> J
    OFF --> L
    R --> SC["scorer"]
    ON --> SC
    OFF --> SC
    SC --> P[("predictions<br/>+ nudges")]
    P --> UI["Streamlit<br/>dashboard"]
    OFF --> UI
    R --> UI
```

Every arrow into the model, scorer and dashboard goes through the feature store, so training
and scoring cannot compute a feature two different ways.

## Quickstart

```bash
git clone https://github.com/ShyaumBhardwaj/screen-time-pattern-analyzer.git
cd screen-time-pattern-analyzer
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dashboard]"

screentime demo        # synthetic data for 4 people x 45 days -> ETL -> features -> train -> score (~15s)
screentime dashboard   # http://localhost:8501
```

`screentime demo` writes each synthetic person in a different real export format (Android CSV,
ActivityWatch JSON, iOS `knowledgeC.db`, canonical CSV) so every adapter is exercised. Output:

```
model run 20261210T225635Z: logistic_regression (threshold 0.391)
data: 10,664 labelled windows, 4 users, positive rate 31.0%
NOTE: All metrics were measured on synthetic data from screentime.ingest.synthetic. ...

holdout                     ROC-AUC   PR-AUC   Brier   Prec  Recall
time_of_day_baseline          0.688    0.446   0.193   0.38    0.97
logistic_regression           0.777    0.625   0.166   0.60    0.50
hist_gradient_boosting        0.782    0.631   0.165   0.69    0.46

episodes caught in the hour before they began: 182/201 (91%), median lead 15 min,
7.8 nudges per user-day (61% followed by a low-focus window)
```

### Using your own data

| Source | How to get the file | Drop into `data/inbox/` as |
|---|---|---|
| **Android** | Any `UsageStatsManager.queryEvents` dump (e.g. an `adb`/usage-export tool) with `timestamp` (epoch ms), `package_name`, `event_type` (`1`/`ACTIVITY_RESUMED`, `2`/`ACTIVITY_PAUSED`, `16`/`SCREEN_NON_INTERACTIVE`, …) | `*.csv` |
| **macOS / iOS** | Copy `~/Library/Application Support/Knowledge/knowledgeC.db` (macOS, needs Full Disk Access) or extract it from an iOS backup. Rows in the `/app/usage` and `/app/inFocus` streams are read. | `*.db` |
| **ActivityWatch** | Web UI → Settings → Export all buckets as JSON, or `GET /api/0/export` | `*.json` |
| **Anything else** | A CSV/Parquet with `user_id, app, start, end` (ISO-8601) and optional `category` | `*.csv` / `*.parquet` |

```bash
screentime run         # ingest new files, update features, score
screentime train       # retrain once you have a few weeks of data
screentime score       # current risk per person, with reasons
```

Small sample files are in [`examples/synthetic/`](examples/synthetic). Files inside any folder
named `synthetic/` are tagged as synthetic in the warehouse, so model cards and the dashboard
never present them as real usage.

### Running on a schedule

```bash
screentime schedule --every 15m           # long-running loop (lock file + run log)
# or from cron, every 15 minutes:
*/15 * * * * cd /path/to/repo && .venv/bin/screentime run >> data/logs/cron.log 2>&1
```

Each run is incremental: already-seen files are skipped by hash, only windows after each
feature view's watermark are computed (plus a 2-hour late-data margin for sessions that were
still open at the previous export), and only those windows are re-scored. The nightly CI job
runs the pipeline twice to check this.

## How it works

### 1. Canonical events and sessions
Every adapter emits `user_id, app, category, start, end, source`. Android events are paired
resume→pause, with the open app closed when another app resumes, the launcher opens or the
screen turns off. ActivityWatch window events are clipped to "not-afk" periods and title
changes inside the same app are merged. Sessions then merge same-app fragments < 5 s apart; a
gap ≥ 2 min starts a new **pickup**; a change of app inside a pickup is a **switch**.

### 2. Feature views (`src/screentime/features/`)
| View | Key | Examples |
|---|---|---|
| `window_stats` v1 | `(user_id, window_end)`, 15-min windows on a dense grid (idle windows kept) | `active_min`, `mean/median_session_s`, `short_session_frac`, `switch_rate`, `n_pickups`, `share_<category>`, `distracting_share`, `low_focus` |
| `rolling_context` v1 | same | `switch_rate_1h/3h`, `pickups_1h`, `share_communication_1h`, `switch_rate_trend`, `comm_checks_trend`, `minutes_since_low_focus`, `screen_min_today`, `switch_rate_vs_baseline` (vs. own 7-day mean, excluding the last 3 h), `hour_sin/cos`, `is_weekend` |

Time spent in a session that crosses a window boundary is split between windows. Tests check
that rolling features never look ahead and that incremental materialisation reproduces a
full recompute exactly.

### 3. The feature store (`features/store.py`)
- **Offline store**: Parquet per view/version/user, used to build training sets, backfill
  scores and power the dashboard.
- **Online store**: SQLite, the latest row per user per view, written in the same step as
  the offline rows, used by `screentime score` and the dashboard's "Right now" tab.
- **Point-in-time join**: `get_historical_features(entity_df, refs)` is an as-of join with a
  one-window staleness tolerance: a label at time *T* only sees windows that ended by *T*.
- **Registry**: view versions, feature lists, watermarks and a hash of each view's
  transformation code. Changing the code without bumping the version raises
  `FeatureDefinitionChanged`.
- The trained model stores its `feature_refs`; scoring requests exactly those refs.

### 4. Labels: forecasting *onset*
A window is **low-focus** when there were ≥ 5 active minutes and either ≥ 1.5 app switches per
active minute or ≥ 50 % of the time went to social/video/games/news. At the end of each window
*T* the model answers: *will a low-focus window start within the next 60 minutes?* Only rows
where the current window is **not** low-focus and the person used a device in the last 3 hours
are used, so the model can't score points by saying "still distracted" or "still asleep".

### 5. Training and evaluation (`model/train.py`)
- Last 20 % of the timeline is a held-out test period; the rest is split into 4 expanding
  walk-forward folds. Every split has a 60-minute embargo, because labels look 60 minutes ahead.
- Candidates: per-person **time-of-day baseline**, **logistic regression**,
  **HistGradientBoosting**. The best learned model by mean walk-forward PR-AUC is selected.
- **Alert threshold**: the most sensitive threshold whose walk-forward precision is ≥ 0.6,
  because too many false alarms teach people to ignore nudges.
- **Nudges**: fire when risk crosses the threshold, then stay quiet for 60 minutes. Episode
  metrics count nudges, not every high-risk window.
- **Precursors**: permutation importance (drop in PR-AUC) on the holdout.
- Output: `model.joblib`, `model_card.json` (task, features, metrics, threshold, data
  provenance, library versions), holdout predictions and feature importances.

### 6. Making the output actionable
Scores alone don't change behaviour. For each person the dashboard and `screentime score` show:
- the current risk and whether a nudge would fire,
- the top precursors that are unusual **for that person** right now (robust z-score of the
  current value against their own 7-day median, among the model's most important features),
- a concrete suggestion tied to each driver ("Batch messages: mute chat notifications for the
  next 45 minutes").

## Honest metrics

**Every number in this README was measured on synthetic data.** No real person's usage data
is in this repository.

- **Where they come from:** `screentime demo` with its defaults (4 synthetic people, 45 days,
  seed 7). The table is the model card's `holdout` section: the last 20 % of the timeline
  (from 2026-10-06), never seen during training or model selection. Running the same command
  reproduces it.
- **What the synthetic data is:** `ingest/synthetic.py` simulates people moving between hidden
  *focused → drifting → distracted → away* states, with time-of-day, weekday and per-person
  effects. "Drifting" (short sessions, frequent message checks) leads into "distracted" most of
  the time. That precursor was **planted on purpose**, so the model recovering it shows the
  pipeline works end to end; it does **not** show this model would predict a real person's focus.
- **What is still informative:** the gap over the time-of-day baseline on identical data
  (PR-AUC 0.625 vs. 0.446, positive rate 31 %), the calibration, and the episode metrics,
  which describe how the alerting policy behaves.
- The model card records `event_sources` and `synthetic_share` for every run, and the dashboard
  shows a banner whenever any training data was synthetic.

| Holdout (synthetic) | ROC-AUC | PR-AUC | Brier ↓ | Precision | Recall |
|---|---|---|---|---|---|
| Time-of-day baseline | 0.688 | 0.446 | 0.193 | 0.38 | 0.97 |
| Logistic regression (selected) | 0.777 | 0.625 | 0.166 | 0.60 | 0.50 |
| HistGradientBoosting | 0.782 | 0.631 | 0.165 | 0.69 | 0.46 |

<sub>Precision/recall are at each model's own alert threshold. The baseline can't reach 0.6
precision with useful recall, so it falls back to its best-F1 threshold. Logistic regression was selected on
walk-forward PR-AUC, before the holdout was scored; HistGradientBoosting is 0.006 PR-AUC
higher on the holdout, smaller than the spread between walk-forward folds.</sub>

## Dashboard

**Right now:** current risk, whether a nudge fires, and what's driving it.

![Right now](docs/img/now.png)

**Trends:** screen time by category, low-focus time, session length, and when low-focus stretches happen.

![Trends](docs/img/trends.png)

**Model:** holdout metrics vs. baselines, episode metrics, top precursors and calibration. A
**Pipeline** tab (not shown) lists scheduled runs, ingested files and feature-store watermarks.

![Model](docs/img/model.png)

## Project layout

```
src/screentime/
  ingest/            android.py, ios.py, activitywatch.py, synthetic.py, detect.py
  etl.py             manifest, dedupe, partitioned Parquet warehouse
  sessions.py        sessions, pickups, switches
  features/          definitions.py (pure feature code), store.py (feature store), views.py
  labels.py          onset labels
  model/             dataset.py, baselines.py, train.py, metrics.py, predict.py
  insights.py        drivers + suggestions
  pipeline.py        one end-to-end run
  scheduler.py       interval loop, lock file, run log
  cli.py             `screentime ...`
dashboard/app.py     Streamlit app
tests/               32 tests: adapters, ETL idempotency, feature correctness,
                     point-in-time joins, online/offline parity, pipeline, scheduler
```

## Development

```bash
make test     # pytest
make lint     # ruff
```

CI runs lint and tests on Python 3.11 and 3.12, then a full pipeline run (demo, two scheduled
runs, live scoring) and uploads the model card. It also runs nightly.

## Limitations and next steps
- Real-world performance is unmeasured. The next step is a few weeks of a real person's
  exports, with the low-focus definition checked against how they say they felt.
- The low-focus label is a behavioural proxy (fragmentation or distracting-app share), not a
  measure of attention.
- One timezone per data directory (`SCREENTIME_TZ`); events are stored in UTC.
- The file-based feature store fits one machine; the same interfaces map onto Feast or a
  warehouse-backed store.

## License
MIT
