"""Run the engine on many datasets and measure how well it does.

For every dataset this records:
- whether the agent produced a working pipeline, on the first try or after the debugger
- the agent's nested-CV score on the primary metric
- the same score for a fixed reference pipeline with no LLM (generic preprocessing +
  RandomForest) and for the dummy baseline, all evaluated by the same harness

Usage (from the repo root):
    python -m benchmark.run_benchmark                     # all datasets
    python -m benchmark.run_benchmark --only iris,titanic
    python -m benchmark.run_benchmark --resume benchmark/results/<folder>
Results go to benchmark/results/<timestamp>/: results.jsonl (one line per dataset,
written as it goes), results.csv, summary.md and chart.png.
"""
import argparse
import contextlib
import json
import os
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

# Benchmark tables are bigger than the samples: give each evaluation up to 10 minutes
# unless SANDBOX_TIMEOUT says otherwise. Must be set before runner.sandbox is imported.
os.environ.setdefault("SANDBOX_TIMEOUT", "600")

from benchmark.datasets import BY_NAME, DATASETS, DEFAULT_MAX_ROWS, DatasetSpec, prepare
from profiler.dataset_profiler import DatasetProfiler
from runner.sandbox import run_pipeline

RESULTS_DIR = Path("benchmark") / "results"
REFERENCE_MODELS = {"classification": "RandomForestClassifier", "regression": "RandomForestRegressor"}
TIE_MARGIN = 0.005

# Generic pipeline.py used as the no-LLM reference: drop IDs (and known leaky columns), impute, scale, one-hot.
REFERENCE_PIPELINE = '''
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "{target}"
DROP = {drop}


def load_data(dataset_path):
    df = pd.read_csv(dataset_path)
    X = df.drop(columns=[TARGET] + DROP)
    return X, df[TARGET]


def build_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
'''


def last_line(text: str) -> str:
    lines = [line for line in (text or "").strip().splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def is_infrastructure_error(message: str) -> bool:
    """Errors that say nothing about the agent: rate limits, network, downloads."""
    text = message.lower()
    return any(k in text for k in ("rate limit", "429", "connection", "timed out connecting", "download", "urlopen"))


def run_reference(csv_path: Path, target: str, problem_type: str, identifiers: list[str], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pipeline.py").write_text(REFERENCE_PIPELINE.format(target=target, drop=identifiers), encoding="utf-8")
    ok, _, stderr, metrics = run_pipeline(
        str(out_dir), problem_type, [REFERENCE_MODELS[problem_type]], dataset_path=str(csv_path.resolve())
    )
    if not ok:
        return {"reference_error": last_line(stderr)}
    return {"reference_score": metrics["model"][metrics["primary_metric"]]}


def run_agent(csv_path: Path, target: str, log_path: Path) -> dict:
    """Run the full LangGraph workflow, with its console output saved to a log file."""
    from workflow.graph import build_mlops_graph, initial_state

    with open(log_path, "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        try:
            final = build_mlops_graph().invoke(initial_state(str(csv_path), target))
        except Exception as e:  # noqa: BLE001 - record any failure and move on to the next dataset
            traceback.print_exc(file=log)
            message = f"{type(e).__name__}: {e}"
            status = "error" if is_infrastructure_error(message) else "agent_failed"
            return {"status": status, "error": last_line(message)}

    retries = final.get("retry_count", 0)
    result = {
        "retries": retries,
        "attempt_errors": [last_line(a.get("error", "")) for a in final.get("attempt_history", [])],
        "run_dir": final.get("run_dir"),
        "candidates": [c["algorithm"] for c in final.get("strategy", {}).get("candidate_models", [])],
        "dropped_columns": final.get("strategy", {}).get("columns_to_drop", []),
    }
    if not final.get("execution_status"):
        return {**result, "status": "pipeline_failed", "error": last_line(final.get("stderr", ""))}

    m = final["metrics"]
    primary = m["primary_metric"]
    return {
        **result,
        "status": "success",
        "first_try": retries == 0,
        "selected_model": m["estimator"],
        "agent_score": m["model"][primary],
        "baseline_score": m["baseline"][primary],
        "beats_baseline": m["beats_baseline"],
    }


def benchmark_one(spec: DatasetSpec, out_dir: Path, max_rows: int) -> dict:
    started = time.time()
    row = {"dataset": spec.name, "source": spec.source, "expected_task": spec.task}
    try:
        csv_path, target = prepare(spec, max_rows=max_rows)
    except Exception as e:  # noqa: BLE001
        return {**row, "status": "error", "error": f"Could not load dataset: {last_line(str(e))}"}

    profile = DatasetProfiler(str(csv_path)).generate_profile(target_column=target)
    problem_type = profile["target"]["problem_type"]
    identifiers = [c for c, info in profile["columns"].items() if info.get("is_identifier")]
    leaky = [c for c in spec.leaky_columns if c in profile["columns"]]
    row.update({
        "target": target,
        "task": problem_type,
        "primary_metric": "balanced_accuracy" if problem_type == "classification" else "r2",
        "rows": profile["dataset_shape"]["rows"],
        "columns": profile["dataset_shape"]["columns"] - 1,
    })

    row.update(run_reference(csv_path, target, problem_type, identifiers + leaky, out_dir / "reference" / spec.name))
    row.update(run_agent(csv_path, target, out_dir / "logs" / f"{spec.name}.log"))
    if leaky and row.get("status") == "success":
        row["leaky_columns_dropped"] = all(c in row.get("dropped_columns", []) for c in leaky)
    if row.get("agent_score") is not None and row.get("reference_score") is not None:
        row["agent_minus_reference"] = round(row["agent_score"] - row["reference_score"], 4)
    row["seconds"] = round(time.time() - started, 1)
    return row


# --- Reporting ---------------------------------------------------------------

def load_results(out_dir: Path) -> list[dict]:
    path = out_dir / "results.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if r.get("status") != "error"]  # infrastructure errors say nothing about the agent
    n = len(scored)
    success = [r for r in scored if r.get("status") == "success"]
    compared = [r for r in success if "agent_minus_reference" in r]
    return {
        "datasets": n,
        "skipped_errors": len(rows) - n,
        "success": len(success),
        "first_try": sum(1 for r in success if r.get("first_try")),
        "rescued_by_debugger": sum(1 for r in success if not r.get("first_try")),
        "beats_baseline": sum(1 for r in success if r.get("beats_baseline")),
        "vs_reference_wins": sum(1 for r in compared if r["agent_minus_reference"] > TIE_MARGIN),
        "vs_reference_ties": sum(1 for r in compared if abs(r["agent_minus_reference"]) <= TIE_MARGIN),
        "vs_reference_losses": sum(1 for r in compared if r["agent_minus_reference"] < -TIE_MARGIN),
        "compared": len(compared),
        "leak_checks": sum(1 for r in success if "leaky_columns_dropped" in r),
        "leaks_avoided": sum(1 for r in success if r.get("leaky_columns_dropped")),
    }


def pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "0/0"


def write_summary(rows: list[dict], out_dir: Path) -> str:
    s = summarize(rows)
    n = s["datasets"]
    lines = [
        f"# Benchmark results ({datetime.now():%Y-%m-%d})",
        "",
        f"{n} datasets"
        + (f" ({s['skipped_errors']} more skipped for rate-limit, network or download errors)" if s["skipped_errors"] else "")
        + ". Scores are nested cross-validation on the primary metric: balanced accuracy for classification, R² for regression.",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Working pipeline, first try | {pct(s['first_try'], n)} |",
        f"| Working pipeline after self-healing | {pct(s['success'], n)} |",
        f"| Fixed by the debugger | {s['rescued_by_debugger']} |",
        f"| Beats the dummy baseline | {pct(s['beats_baseline'], n)} |",
        f"| Better than the no-LLM RandomForest reference (by > {TIE_MARGIN}) | {pct(s['vs_reference_wins'], s['compared'])} |",
        f"| Tied with the reference | {pct(s['vs_reference_ties'], s['compared'])} |",
        f"| Worse than the reference | {pct(s['vs_reference_losses'], s['compared'])} |",
    ]
    if s["leak_checks"]:
        lines.append(f"| Dropped columns that leak the target (e.g. Titanic's `boat`, `body`) "
                     f"| {pct(s['leaks_avoided'], s['leak_checks'])} |")
    lines += [
        "",
        "| Dataset | Task | Rows | Status | Retries | Selected model | Agent | Reference | Baseline | Agent − ref |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "–"  # noqa: E731
        status = r.get("status", "")
        if status != "success" and r.get("error"):
            status += f": {r['error'][:60]}"
        lines.append(
            f"| {r['dataset']} | {r.get('task', '')} | {r.get('rows', '')} | {status} | {r.get('retries', '–')} "
            f"| {r.get('selected_model', '–')} | {fmt(r.get('agent_score'))} | {fmt(r.get('reference_score'))} "
            f"| {fmt(r.get('baseline_score'))} | {fmt(r.get('agent_minus_reference'))} |"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    return text


def write_csv(rows: list[dict], out_dir: Path) -> None:
    import pandas as pd

    pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False)


def write_chart(rows: list[dict], out_dir: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None

    panels = [(task, metric, [r for r in rows if r.get("task") == task and r.get("status") == "success"])
              for task, metric in (("classification", "Balanced accuracy"), ("regression", "R²"))]
    panels = [p for p in panels if p[2]]
    if not panels:
        return None

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.2 * len(panels)), squeeze=False)
    series = [("baseline_score", "Dummy baseline", "#c9ced6"),
              ("reference_score", "RandomForest reference (no LLM)", "#7d8fa8"),
              ("agent_score", "Agent", "#1f5fbf")]
    for ax, (task, metric, data) in zip(axes[:, 0], panels):
        x = np.arange(len(data))
        width = 0.27
        for i, (key, label, color) in enumerate(series):
            values = [r.get(key) if r.get(key) is not None else np.nan for r in data]
            ax.bar(x + (i - 1) * width, values, width, label=label, color=color)
        ax.set_xticks(x, [r["dataset"] for r in data], rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(metric)
        ax.set_title(f"{task.capitalize()} ({metric}, nested CV)", fontsize=11, loc="left")
        ax.set_ylim(min(0, np.nanmin([r.get("baseline_score", 0) or 0 for r in data])), 1.0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="#888", linewidth=0.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out_dir / "chart.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: Optional[list[str]] = None) -> Path:
    parser = argparse.ArgumentParser(description="Benchmark the agentic MLOps engine.")
    parser.add_argument("--only", help="Comma-separated dataset names (default: all)")
    parser.add_argument("--resume", help="Results folder of an earlier run: skip datasets already done there")
    parser.add_argument("--retry-errors", action="store_true",
                        help="With --resume, rerun datasets that hit rate-limit/network errors")
    parser.add_argument("--pause", type=float, default=20, help="Seconds to wait between datasets (LLM rate limits)")
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    parser.add_argument("--list", action="store_true", help="List the datasets and exit")
    args = parser.parse_args(argv)

    if args.list:
        for spec in DATASETS:
            print(f"{spec.name:<22} {spec.source:<8} {spec.task:<15} {spec.note}")
        return RESULTS_DIR

    specs = [BY_NAME[n.strip()] for n in args.only.split(",")] if args.only else DATASETS
    out_dir = Path(args.resume) if args.resume else RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}"
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    previous = {r["dataset"]: r for r in load_results(out_dir)}
    if args.retry_errors:
        previous = {k: v for k, v in previous.items() if v.get("status") != "error"}
        kept = list(previous.values())
        (out_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    todo = [s for s in specs if s.name not in previous]
    print(f"📊 Benchmark: {len(todo)} datasets to run, {len(previous)} already done. Results: {out_dir}")

    for i, spec in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {spec.name} ({spec.source}) ...", flush=True)
        row = benchmark_one(spec, out_dir, args.max_rows)
        with open(out_dir / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        score = f"agent={row.get('agent_score')} ref={row.get('reference_score')} base={row.get('baseline_score')}"
        print(f"    {row.get('status')}  retries={row.get('retries', '-')}  {score}  ({row.get('seconds', '-')}s)")
        if row.get("error"):
            print(f"    error: {row['error']}")
        if i < len(todo) and args.pause:
            time.sleep(args.pause)

    rows = load_results(out_dir)
    order = {spec.name: i for i, spec in enumerate(DATASETS)}
    rows.sort(key=lambda r: order.get(r["dataset"], 99))
    write_csv(rows, out_dir)
    write_chart(rows, out_dir)
    print("\n" + write_summary(rows, out_dir))
    print(f"Saved: {out_dir}/summary.md, results.csv, chart.png and logs/")
    return out_dir


if __name__ == "__main__":
    main()
