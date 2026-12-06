# Agentic MLOps Engine

A LangGraph workflow that takes a CSV and a target column, plans a machine-learning pipeline with an LLM, writes the scikit-learn code, evaluates it against a baseline, and repairs the code itself when it crashes.

> **Status:** under active development. See [Roadmap](#roadmap) for what's planned.

## How it works

```mermaid
flowchart TD
    A[CSV + target column] --> B[Profiler<br/>pandas statistics, no LLM]
    B --> C[Strategy agent<br/>LLM plans cleaning, features, model]
    C --> D[Coder agent<br/>LLM writes pipeline.py]
    D --> E[Sandbox runner<br/>Docker container: fixed harness<br/>runs CV, baseline, metrics]
    E -- failed, retries left --> F[Debugger agent<br/>LLM fixes code from the traceback<br/>and earlier failed attempts]
    F --> E
    E -- succeeded --> G[Exporter<br/>PDF report]
    E -- failed 3 retries --> H[Stop and show the error]
```

| Step | File | What it does |
|---|---|---|
| Profiler | `profiler/dataset_profiler.py` | Column types, missing values, numeric ranges and skew, likely ID columns. Decides classification vs. regression in code from the target column |
| Strategy agent | `agents/strategy_agent.py` | Returns a JSON plan: cleaning steps, feature engineering, model |
| Coder agent | `agents/code_generator.py` | Writes `pipeline.py` with two functions: `load_data()` and `build_pipeline()` |
| Sandbox runner | `runner/sandbox.py`, `runner/harness.py` | Checks the code, then runs a fixed evaluation harness on it inside a locked-down Docker container. The harness runs cross-validation, scores a baseline the same way, saves the model and writes `metrics.json` |
| Debugger agent | `agents/debugger_agent.py` | Rewrites `pipeline.py` from the error and the list of fixes that already failed; up to 3 retries |
| Exporter | `exporter/report_generator.py` | Writes a PDF summary with the metrics next to the baseline |
| Workflow | `workflow/graph.py` | The LangGraph state machine connecting the steps |
| UI | `app.py` | Streamlit app: upload a CSV, pick a target, view metrics and code, download results |

### Why a fixed harness?

The LLM never computes its own metrics. It only writes the data loading and the scikit-learn pipeline; `runner/harness.py`, which the LLM cannot change, does the cross-validation, the scoring and the saving. That keeps every run's numbers comparable and free of leakage, and it means a run only counts as successful if a model was actually trained and saved.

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

### Baselines

Each run is also compared with a baseline that ignores the features (most frequent class, or the mean for regression). Classification is judged on **balanced accuracy**, because plain accuracy can look good on imbalanced data while the model misses the minority class entirely. A model that does not beat the baseline is flagged in the output, the app and the PDF.

The LLM runs on [Groq](https://groq.com/): `openai/gpt-oss-20b`, falling back to `openai/gpt-oss-120b` if a call fails. Set `GROQ_MODELS` in `.env` to change the list.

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

Or on your own data:

```bash
python -m workflow.graph --data path/to/file.csv --target column_name
```

Or use the web app:

```bash
streamlit run app.py
```

Each run writes to its own folder, `runs/<date>-<time>-<id>/`:

| File | Contents |
|---|---|
| `pipeline.py` | The generated (and possibly debugged) data loading and model pipeline |
| `evaluate.py` | The harness that evaluated it; `python evaluate.py --problem-type classification` reproduces the run |
| `metrics.json` | Cross-validated metrics for the model and the baseline |
| `model.joblib` | The model fitted on all rows |
| `summary_report.pdf` | One-page report |

## Sample data

`data/sample_dataset.csv` is a synthetic customer-churn table generated by `scripts/make_sample_data.py`. It is messy on purpose: missing values, percentage strings (`"15%"`) and an ID column, so the agents have something to handle.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests need no API key. The sandbox isolation tests run only when Docker is running (the first time, they build the sandbox image); the rest run anywhere. The workflow tests replace the LLM agents with fakes and run the whole graph on the sample data, including a self-healing retry and the give-up-after-3-retries path.

## Known limitations

- Without Docker (`SANDBOX=process`, or `auto` with Docker stopped), generated code runs with the same file and network access as you.
- Generated pipelines can only use pandas, NumPy and scikit-learn, the libraries in the sandbox image.
- The strategy is parsed from the LLM's text and falls back to a default plan if parsing fails.

## Roadmap

1. ~~Make the repo runnable: dependencies, sample data, tests~~
2. ~~Correctness: fixed evaluation harness with baseline, verified outputs, per-run folders, debugger with attempt history~~
3. ~~Docker sandbox with no network access~~
4. Pydantic-validated strategy that drives the generated code
5. Benchmark across public datasets
6. Live Streamlit progress, CI, hosted demo
7. Project landing page

## License

MIT, see [LICENSE](LICENSE).
