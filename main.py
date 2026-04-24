"""BIST100 Portfolio Optimization -- Main Orchestrator

Runs all (or a subset of) portfolio models through the walk-forward backtester,
computes performance metrics, and saves results to disk.

Usage
-----
    python main.py                         # run all 11 models
    python main.py --models EW IV HRP      # run specific models
    python main.py --skip-download         # skip data download, use cached data
    python main.py --models EW --skip-download
"""

import argparse
import json
import logging
import pickle
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from config.settings import RESULTS_DIR
from src.backtester import run_backtest
from src.data_pipeline import run_pipeline
from src.metrics import compute_metrics, generate_summary_table

# ---------------------------------------------------------------------------
# Model imports
# ---------------------------------------------------------------------------
from src.models.ew import EqualWeight
from src.models.iv import InverseVolatility
from src.models.min_variance import MinVariance
from src.models.max_sharpe import MaxSharpe
from src.models.mpt_lw import MinVarianceLW
from src.models.hrp import HRP
from src.models.hrp_mi import HRPMI
from src.models.hrp_lw import HRPLW
from src.models.hrp_rmt import HRPRMT
from src.models.xgb_hrp import XGBHRPModel
from src.models.hrp_regime import HRPRegime

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
ALL_MODELS = {
    "EW": EqualWeight,
    "IV": InverseVolatility,
    "MPT_MV": MinVariance,
    "MPT_SR": MaxSharpe,
    "MPT_LW": MinVarianceLW,
    "HRP_BASE": HRP,
    "HRP_MI": HRPMI,
    "HRP_LW": HRPLW,
    "HRP_RMT": HRPRMT,
    "HRP_XGB": XGBHRPModel,
    "HRP_REG": HRPRegime,
}

# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------
RETURNS_DIR = RESULTS_DIR / "returns"
WEIGHTS_DIR = RESULTS_DIR / "weights"
REPORTS_DIR = RESULTS_DIR / "reports"


def _ensure_output_dirs() -> None:
    """Create output directories if they do not exist."""
    for d in (RETURNS_DIR, WEIGHTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _save_model_results(
    name: str,
    backtest_result: dict,
    metrics_dict: dict,
) -> None:
    """Persist a single model's backtest outputs to disk.

    Saves three files:
    - results/returns/{name}_returns.csv   (daily portfolio returns)
    - results/weights/{name}_weights.pkl   (weight history DataFrame)
    - results/reports/{name}_metrics.json  (performance metrics)

    Parameters
    ----------
    name:
        Short model identifier used in file names.
    backtest_result:
        Output dict from ``run_backtest``.
    metrics_dict:
        Output dict from ``compute_metrics``.
    """
    # Daily returns
    returns_path = RETURNS_DIR / f"{name}_returns.csv"
    backtest_result["daily_returns"].to_csv(returns_path, header=True)
    logger.info("Saved returns -> %s", returns_path)

    # Weights history (pickle preserves full DataFrame fidelity)
    weights_path = WEIGHTS_DIR / f"{name}_weights.pkl"
    with open(weights_path, "wb") as f:
        pickle.dump(backtest_result["weights_history"], f)
    logger.info("Saved weights -> %s", weights_path)

    # Also save turnover history inside the pickle alongside weights
    turnover_path = WEIGHTS_DIR / f"{name}_turnover.pkl"
    with open(turnover_path, "wb") as f:
        pickle.dump(backtest_result["turnover_history"], f)

    # Metrics JSON
    metrics_path = REPORTS_DIR / f"{name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_dict, f, indent=2, default=str)
    logger.info("Saved metrics -> %s", metrics_path)


def _save_summary_table(summary_df: pd.DataFrame) -> None:
    """Save the combined summary table to CSV.

    Parameters
    ----------
    summary_df:
        DataFrame with models as columns and metrics as rows.
    """
    summary_path = REPORTS_DIR / "summary_table.csv"
    summary_df.to_csv(summary_path)
    logger.info("Saved summary table -> %s", summary_path)


def _format_time(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string.

    Parameters
    ----------
    seconds:
        Elapsed time in seconds.

    Returns
    -------
    str
        Formatted string, e.g. ``"2m 34.5s"`` or ``"12.3s"``.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.1f}s"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments with attributes ``models`` and ``skip_download``.
    """
    parser = argparse.ArgumentParser(
        description="BIST100 Portfolio Optimization -- run backtest for all models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Available models:\n  "
            + ", ".join(ALL_MODELS.keys())
            + "\n\nExamples:\n"
            "  python main.py                         # all models\n"
            "  python main.py --models EW IV HRP_BASE # subset\n"
            "  python main.py --skip-download          # use cached data\n"
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help=(
            "Model keys to run (default: all). "
            f"Choices: {', '.join(ALL_MODELS.keys())}"
        ),
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        default=False,
        help="Skip data download and use cached/processed data.",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point: parse args, load data, run models, save results."""
    # ------------------------------------------------------------------
    # 0. Setup
    # ------------------------------------------------------------------
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args = parse_args()
    _ensure_output_dirs()

    # Determine which models to run
    if args.models is not None:
        invalid = [m for m in args.models if m not in ALL_MODELS]
        if invalid:
            logger.error(
                "Unknown model key(s): %s. Available: %s",
                invalid,
                list(ALL_MODELS.keys()),
            )
            sys.exit(1)
        model_keys = args.models
    else:
        model_keys = list(ALL_MODELS.keys())

    logger.info(
        "Will run %d model(s): %s",
        len(model_keys),
        ", ".join(model_keys),
    )

    # ------------------------------------------------------------------
    # 1. Data pipeline
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1: Data Pipeline")
    logger.info("=" * 60)

    t0_data = time.time()
    try:
        _prices_df, returns_df = run_pipeline()
    except Exception as exc:
        logger.error("Data pipeline failed: %s", exc)
        logger.error(traceback.format_exc())
        sys.exit(1)
    dt_data = time.time() - t0_data

    logger.info(
        "Data loaded: %d trading days, %d tickers (%.1fs)",
        returns_df.shape[0],
        returns_df.shape[1],
        dt_data,
    )

    # ------------------------------------------------------------------
    # 2. Run each model
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2: Backtest Models")
    logger.info("=" * 60)

    all_backtest_results: dict[str, dict] = {}
    all_metrics: dict[str, dict] = {}
    timings: dict[str, float] = {}
    failures: dict[str, str] = {}

    # We will use EW as the benchmark for information ratio computation
    benchmark_returns = None

    for idx, key in enumerate(model_keys, start=1):
        model_cls = ALL_MODELS[key]
        logger.info("-" * 60)
        logger.info(
            "[%d/%d] Running model: %s (%s)",
            idx,
            len(model_keys),
            key,
            model_cls.__name__,
        )
        logger.info("-" * 60)

        t0_model = time.time()
        try:
            # Instantiate model
            model_instance = model_cls()

            # Run backtest
            bt_result = run_backtest(model_instance, returns_df)

            # If this is EW, store as benchmark
            if key == "EW":
                benchmark_returns = bt_result["daily_returns"]

            # Compute metrics (information ratio vs EW if available)
            metrics = compute_metrics(bt_result, benchmark_returns)

            # Store results
            all_backtest_results[key] = bt_result
            all_metrics[key] = metrics

            # Save individual model results
            _save_model_results(key, bt_result, metrics)

            dt_model = time.time() - t0_model
            timings[key] = dt_model

            # Log key metrics
            logger.info(
                "  %s completed in %s -- "
                "CAGR: %.2f%%, Vol: %.2f%%, Sharpe: %.3f, MaxDD: %.2f%%",
                key,
                _format_time(dt_model),
                metrics["cagr"] * 100,
                metrics["annual_volatility"] * 100,
                metrics["sharpe_ratio"],
                metrics["max_drawdown"] * 100,
            )

        except Exception as exc:
            dt_model = time.time() - t0_model
            timings[key] = dt_model
            failures[key] = str(exc)
            logger.error(
                "  %s FAILED after %s: %s",
                key,
                _format_time(dt_model),
                exc,
            )
            logger.error(traceback.format_exc())
            continue

    # ------------------------------------------------------------------
    # 3. Recompute metrics with EW benchmark for information ratio
    # ------------------------------------------------------------------
    if benchmark_returns is not None and len(all_backtest_results) > 1:
        logger.info("Recomputing metrics with EW benchmark for information ratio...")
        for key, bt_result in all_backtest_results.items():
            metrics = compute_metrics(bt_result, benchmark_returns)
            all_metrics[key] = metrics
            # Re-save the updated metrics
            metrics_path = REPORTS_DIR / f"{key}_metrics.json"
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2, default=str)

    # ------------------------------------------------------------------
    # 4. Summary table
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 3: Summary Table")
    logger.info("=" * 60)

    if all_backtest_results:
        summary_df = generate_summary_table(
            all_backtest_results,
            benchmark_returns=benchmark_returns,
        )
        _save_summary_table(summary_df)

        # Print summary to console
        logger.info("\n%s", summary_df.to_string())
    else:
        logger.warning("No successful model runs -- no summary table generated.")

    # ------------------------------------------------------------------
    # 5. Final report
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("EXECUTION SUMMARY")
    logger.info("=" * 60)

    total_time = sum(timings.values()) + dt_data
    logger.info("Data pipeline: %s", _format_time(dt_data))

    for key in model_keys:
        status = "OK" if key not in failures else "FAILED"
        t = timings.get(key, 0.0)
        logger.info("  %-10s : %s (%s)", key, status, _format_time(t))

    logger.info("Total wall time: %s", _format_time(total_time))
    logger.info(
        "Results: %d succeeded, %d failed out of %d",
        len(all_backtest_results),
        len(failures),
        len(model_keys),
    )

    if failures:
        logger.warning("Failed models: %s", list(failures.keys()))
        for key, err in failures.items():
            logger.warning("  %s: %s", key, err)

    logger.info("Output directory: %s", RESULTS_DIR)
    logger.info("Done.")


if __name__ == "__main__":
    main()
