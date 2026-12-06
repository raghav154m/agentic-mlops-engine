# Agentic MLOps Engine

[![tests](https://github.com/raghav154m/agentic-mlops-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/raghav154m/agentic-mlops-engine/actions/workflows/tests.yml)

A LangGraph workflow that takes a CSV and a target column, plans a machine-learning pipeline with an LLM, writes the scikit-learn code, compares several models against a baseline with nested cross-validation, and repairs the code itself when it crashes.

**[Try the live demo](https://raghav154m-agentic-mlops-engine-app-oxkpix.streamlit.app/)** · **[Project page](https://raghav154m.github.io/agentic-mlops-engine/)**

The demo runs on the sample datasets with your own free [Groq API key](https://console.groq.com/keys), which is used only for that run and never stored.

## How it works

```mermaid
flowchart TD
    A[CSV + target column] --> B[Profiler<br/>pandas statistics, no LLM]
    B --> C[Strategy agent<br/>LLM returns a validated plan:<br/>preprocessing + 2-3 candidate models]
    C --> R{Review<br/>optional}
    R -- rejected, with feedback --> C
    R -- approved --> D[Coder agent<br/>LLM writes pipeline.py]
    D --> E[Sandbox runner<br/>Docker container: fixed harness<br/>compares candidates, nested CV, baseline]
    E -- failed, retries left --> F[Debugger agent<br/>LLM fixes code from the traceback<br/>and earlier failed attempts]
    F --> E
    E -- succeeded --> G[Exporter<br/>PDF report]
    E -- failed 3 retries --> H[Stop and show the error]
```

| Step | File | What it does |
|---|---|---|
| Profiler | `profiler/dataset_profiler.py` | Column types, missing values, numeric ranges and skew, likely ID columns. Decides classification vs. regression in code from the target column |
| Strategy agent | `agents/strategy_agent.py`, `agents/schemas.py` | Returns a `Strategy` (Pydantic): columns to drop, text-to-number columns, imputation, scaling, encoding, row-wise features and 2–3 candidate models. It is checked against the dataset; if it's invalid the LLM gets one retry with the problems listed, then the run stops with a clear error |
| Review (optional) | `workflow/graph.py` | With `--review`, the run pauses (LangGraph `interrupt` + checkpointer) so you can approve the strategy or reject it with feedback for a new one |
| Coder agent | `agents/code_generator.py` | Writes `pipeline.py` with one function, `load_data(dataset_path)`: the cleaning and features from the strategy. The harness passes the path, so the LLM never writes one |
| Sandbox runner | `runner/sandbox.py`, `runner/harness.py` | Runs a fixed evaluation harness on `pipeline.py` inside a locked-down Docker container. The harness builds each candidate model, compares them, picks the best and saves it |
| Debugger agent | `agents/debugger_agent.py` | Rewrites `pipeline.py` from the error, the strategy and the list of fixes that already failed; up to 3 retries |
| Exporter | `exporter/report_generator.py` | PDF with the honest metrics vs. the baseline, the candidate comparison and the strategy |
| Workflow | `workflow/graph.py` | The LangGraph state machine connecting the steps |
| Web app | `app.py` | Streamlit app: live progress of each step, plan review, model comparison, what the debugger changed, downloads |

### Why a fixed harness?

The LLM writes code only where judgment is needed: cleaning the data and computing features in `load_data`. Everything that follows mechanically from the strategy is built by `runner/harness.py`, which the LLM cannot change: the preprocessor (imputation, scaling and encoding as the strategy chose), the candidate models (fixed settings, `class_weight="balanced"` where supported), the cross-validation, the scoring and the saving. An earlier version had the LLM write the preprocessing code too; in the benchmark it sometimes got the scikit-learn plumbing wrong in ways the debugger couldn't fix, though the decisions were already made. That keeps every run's numbers comparable and free of leakage, and it means a run only counts as successful if a model was actually trained and saved.

### The sandbox

LLM-written code is untrusted, so it runs in a fresh Docker container for every attempt (`runner/sandbox.py`, image defined in `docker/sandbox.Dockerfile`):

| Restriction | How |
|---|---|
| No internet or local network | `--network none` |
| No API keys or other host environment variables | nothing is passed with `-e`; the image has no LLM libraries |
| Can't read your files | only the run folder and the dataset are mounted |
| Can't change the dataset or the system | dataset mounted read-only, container filesystem `--read-only` |
| Can't hog the machine | memory, CPU and process limits, plus a timeout that removes the container |
| No privilege escalation | `--cap-drop ALL`, `no-new-privileges`, runs as a normal user |

Each of these is checked by a test in `tests/test_docker_sandbox.py` that runs deliberately hostile code in the container.

Set `SANDBOX` to choose where code runs: `auto` (default: Docker if it is running, otherwise a plain process with a warning), `docker` (refuse to run without Docker) or `process` (no isolation; for development).

### Choosing between models without fooling yourself

Picking the best of several models and then reporting that model's cross-validation score is optimistic: on pure noise, one of three candidates usually looks better than chance by luck. So the harness reports **nested cross-validation** scores: in each of 5 outer folds, the best candidate is chosen with an inner 3-fold CV on that fold's training rows only, then scored on rows it never saw. The final model is then chosen and fitted on all rows.

### Baselines

Each run is also compared with a baseline that ignores the features (most frequent class, or the mean for regression). Classification is judged on **balanced accuracy**, because plain accuracy can look good on imbalanced data while the model misses the minority class entirely. A model counts as beating the baseline only if its average gain across the outer folds is larger than the fold-to-fold spread of that gain (and at least 0.01). Otherwise it is flagged in the output, the app and the PDF.

On 20 datasets whose only feature was random noise, the simpler "best of three, same folds, 0.01 margin" check called about half of them a win; with nested CV and the spread rule, 3 of 20 were.

The LLM runs on [Groq](https://groq.com/): `openai/gpt-oss-20b`, falling back to `openai/gpt-oss-120b` if a call fails. Set `GROQ_MODELS` in `.env` to change the list.

## Results

On 16 datasets (11 classification, 5 regression; 150 to 3,000 rows), in one full benchmark run:

| | |
|---|---|
| Working pipeline on the first try, no debugging needed | **16/16** |
| Beats the dummy baseline (nested CV, gain larger than its fold-to-fold spread) | **16/16** |
| Compared with a no-LLM RandomForest pipeline, within ±0.01 counted as a tie | better on 6, tied on 8, worse on 2 |
| Dropped Titanic's leaky `boat` and `body` columns on its own | yes |

![Benchmark chart](benchmark/results/20261206-204814/chart.png)

The agent's clearest gains are on messy or imbalanced data: diabetes progression (R² +0.05), the churn sample (+0.06 balanced accuracy), bank marketing (+0.03). It is behind on house prices (R² −0.03). Full table: [`benchmark/results/20261206-204814/summary.md`](benchmark/results/20261206-204814/summary.md).

### What the benchmark changed

The first runs exposed problems the unit tests had not, and fixing them moved the numbers more than anything else:

| Run | Design | Working on first try | Working in the end |
|---|---|---|---|
| 1 | LLM writes data loading, preprocessing and the file path | 8/16 | 14/16 (debugger fixed 6) |
| 2 | Path passed in by the harness; faster evaluation | 6/16 | 12/16 (debugger fixed 6) |
| 3 | LLM writes only `load_data`; preprocessing built from the strategy | **16/16** | **16/16** |

- Run 1: the LLM invented a file path on one dataset, and evaluation was too slow on another.
- Run 2: two runs stopped because my validator rejected valid chained features, and LLM-written preprocessing broke in ways the debugger could not fix.
- Run 3: the LLM writes code only where judgment is needed. **Giving it less code to write did more for reliability than the self-healing loop.**

Caveats: this is one run per dataset, and LLM output varies between runs. Tables over 3,000 rows were subsampled, models use fixed hyperparameters, and the reference is a simple pipeline, not a tuned one.

## Quick start

Requires Python 3.10+, a free Groq API key and [Docker Desktop](https://www.docker.com/products/docker-desktop/) (running). The first run builds the sandbox image, which takes about a minute.

```bash
git clone https://github.com/raghav154m/agentic-mlops-engine.git
cd agentic-mlops-engine
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then put your GROQ_API_KEY in .env
```

Run on the bundled sample dataset (400 customers, target `churn`):

```bash
python -m workflow.graph
```

A regression example (300 houses, target `price_lakhs`):

```bash
python -m workflow.graph --data data/sample_regression.csv --target price_lakhs
```

Approve the plan before any code is written:

```bash
python -m workflow.graph --review
```

Or use your own data:

```bash
python -m workflow.graph --data path/to/file.csv --target column_name
```

Or use the web app:

```bash
streamlit run app.py
```

The app shows each step as it happens. You can approve or reject the plan before any code is written, compare the candidate models, see exactly what the debugger changed on each retry (as a diff), and download every output.

Each run writes to its own folder, `runs/<date>-<time>-<id>/`:

| File | Contents |
|---|---|
| `pipeline.py` | The generated (and possibly debugged) data loading and model pipeline |
| `candidates.json` | The models the strategy chose to compare |
| `evaluate.py` | The harness that evaluated it; `python evaluate.py --problem-type classification` reproduces the run |
| `metrics.json` | Nested-CV metrics for the model and the baseline, plus every candidate's score |
| `model.joblib` | The model fitted on all rows |
| `summary_report.pdf` | One-page report |

## Deploying the app

The [live demo](https://raghav154m-agentic-mlops-engine-app-oxkpix.streamlit.app/) runs on [Streamlit Community Cloud](https://streamlit.io/cloud) (free). To deploy your own copy:

1. Sign in at share.streamlit.io with GitHub and choose **Create app**.
2. Pick this repository, branch `main`, main file `app.py`, and Python 3.11 under **Advanced settings**.
3. Don't add a `GROQ_API_KEY` secret: visitors enter their own free key, so nobody uses up yours.

How the hosted app stays safe:

- **API keys** are passed to each run through its LangGraph config. They are never put in `os.environ`, the graph state or the checkpointer, so one visitor's key can't reach another visitor's run or the generated code.
- **No Docker on Streamlit Cloud**, so generated code would run without container isolation. The app therefore allows only the bundled sample datasets when Docker isn't available. Uploaded data steers what the LLM writes, so uploads are allowed only where the code runs in a container. Set `ALLOW_UNSANDBOXED_UPLOADS=1` to override this on a machine you control.

## Sample data

Both datasets are synthetic, generated by `scripts/make_sample_data.py`, and messy on purpose so the agents have something to handle:

- `data/sample_dataset.csv`: 400 customers, target `churn` (classification, 31% churners). Missing values, percentage strings (`"15%"`) and an ID column.
- `data/sample_regression.csv`: 300 houses, target `price_lakhs` (regression). Areas written as `"2,144"`, skewed prices and an ID column.

## Benchmark

`benchmark/` measures the engine on 16 datasets: 4 bundled with scikit-learn, 10 classic OpenML tables (Titanic, credit-g, adult, bank marketing, house prices…) and the two samples. List them with `python -m benchmark.run_benchmark --list`.

For each dataset it records whether the agent produced a working pipeline (first try or after the debugger) and compares three nested-CV scores from the same harness:

- **Agent**: the full workflow
- **Reference**: a fixed pipeline with no LLM (drop IDs, impute, scale, one-hot) and a RandomForest. On Titanic it also drops `boat` and `body`, which give the answer away, and the benchmark checks whether the agent dropped them too
- **Baseline**: most frequent class, or the mean

```bash
pip install -r requirements-dev.txt
python -m benchmark.run_benchmark                    # all 16 datasets, about 30-60 minutes
python -m benchmark.run_benchmark --only iris,titanic
```

Each evaluation may take up to 10 minutes in the benchmark (`SANDBOX_TIMEOUT`). Results are written as they go to `benchmark/results/<timestamp>/`: `summary.md`, `results.csv`, `chart.png` and a log per dataset. The run pauses 20 seconds between datasets for free-tier LLM rate limits (`--pause` to change). If it stops or hits a rate limit, continue where it left off with `--resume benchmark/results/<timestamp>` (add `--retry-errors` to rerun datasets that failed for rate-limit or network reasons; those are excluded from the scores). Tables over 3,000 rows are subsampled (`--max-rows`).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests need no API key. The sandbox isolation tests run only when Docker is running (the first time, they build the sandbox image); the rest run anywhere. The web app is tested with Streamlit's `AppTest`, including the plan-review flow. GitHub Actions runs everything, including the Docker tests, on every push and pull request. The workflow tests replace the LLM agents with fakes and run the whole graph on the sample data, including a self-healing retry and the give-up-after-3-retries path.

## Known limitations

- Without Docker (`SANDBOX=process`, or `auto` with Docker stopped), generated code runs with the same file and network access as you.
- Generated pipelines can only use pandas, NumPy and scikit-learn, the libraries in the sandbox image. Candidate models are limited to the eight in `agents/schemas.py` (logistic/ridge regression, random forest, extra trees, histogram gradient boosting), with fixed hyperparameters (no tuning yet).
- Nested CV costs about three times as much compute as plain CV. That's fine for small and medium tables but slow for very large ones.

## What's next

- **Hyperparameter tuning** inside the nested CV. Models currently use fixed settings, which is probably why house prices trails the reference.
- **Target transforms** for skewed regression targets (e.g. log prices).
- **Repeated benchmark runs** to report a range rather than a single result, since LLM output varies between runs.
- **Token and cost tracking** per run.

The project page (`docs/index.html`) is a single static file served by GitHub Pages.

## License

MIT, see [LICENSE](LICENSE).
