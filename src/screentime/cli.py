"""Command-line entry point: ``screentime <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from screentime.config import Settings


def _settings(args) -> Settings:
    return Settings(data_dir=Path(args.data_dir)) if args.data_dir else Settings()


def cmd_generate(args) -> None:
    from screentime.ingest.synthetic import generate, write_demo_exports

    s = _settings(args)
    out = Path(args.out) if args.out else s.inbox_dir / "synthetic"
    events = generate(n_users=args.users, days=args.days, start=args.start, seed=args.seed)
    paths = write_demo_exports(events, out, fmt=args.format)
    print(f"wrote {len(events):,} synthetic events for {args.users} users to:")
    for p in paths:
        print(f"  {p}")


def cmd_ingest(args) -> None:
    from screentime.etl import Warehouse

    s = _settings(args)
    s.ensure_dirs()
    wh = Warehouse(s.warehouse_dir)
    report = wh.ingest_files([Path(p) for p in args.paths]) if args.paths else wh.ingest_dir(s.inbox_dir)
    print(json.dumps(report.as_dict(), indent=2))


def cmd_materialize(args) -> None:
    from screentime.pipeline import materialize_all

    print(json.dumps(materialize_all(_settings(args), force=args.force), indent=2))


def cmd_train(args) -> None:
    from screentime.etl import Warehouse
    from screentime.features.views import open_store
    from screentime.model.train import train

    s = _settings(args)
    s.ensure_dirs()
    result = train(open_store(s), s, Warehouse(s.warehouse_dir).sources())
    _print_card(result.card)


def _print_card(card: dict) -> None:
    print(f"\nmodel run {card['run_id']}: {card['model']} (threshold {card['threshold']:.3f})")
    print(f"data: {card['data']['rows']:,} labelled windows, {card['data']['users']} users, "
          f"positive rate {card['data']['positive_rate']:.1%}")
    print(f"NOTE: {card['data']['note']}\n")
    print(f"{'holdout':<26}{'ROC-AUC':>9}{'PR-AUC':>9}{'Brier':>8}{'Prec':>7}{'Recall':>8}")
    for name, m in card["holdout"].items():
        print(f"{name:<26}{m['roc_auc']:>9.3f}{m['pr_auc']:>9.3f}{m['brier']:>8.3f}"
              f"{m['precision']:>7.2f}{m['recall']:>8.2f}")
    ep = card["holdout_episodes"]
    print(f"\nepisodes caught in the hour before they began: {ep['episodes_caught']}/{ep['episodes']} "
          f"({ep['episode_recall']:.0%}), median lead {ep['median_lead_minutes']:.0f} min, "
          f"{ep['alerts_per_user_day']:.1f} nudges per user-day ({ep['nudge_precision']:.0%} followed "
          f"by a low-focus window)")
    print("top precursors: " + ", ".join(p["feature"] for p in card["top_precursors"][:5]))


def cmd_score(args) -> None:
    from screentime.features.views import open_store
    from screentime.model.predict import load_latest, score_online

    s = _settings(args)
    model, card = load_latest(s)
    now = score_online(open_store(s), model, card)
    for _, r in now.iterrows():
        flag = "ALERT" if r["alert"] else "ok"
        print(f"{r['user_id']:<20} {r['ts']:%Y-%m-%d %H:%M}  risk {r['risk']:.2f}  {flag}")
        for d in r["drivers"]:
            print(f"    - {d['label']} is {d['direction']} than usual -> {d['suggestion']}")


def cmd_run(args) -> None:
    from screentime.scheduler import run_once

    print(json.dumps(run_once(_settings(args), retrain=args.retrain), indent=2, default=str))


def cmd_schedule(args) -> None:
    from screentime.scheduler import parse_interval, run_forever

    run_forever(_settings(args), parse_interval(args.every), max_runs=args.max_runs,
                retrain=args.retrain)


def cmd_demo(args) -> None:
    from screentime.scheduler import run_once

    s = _settings(args)
    s.ensure_dirs()
    args.out = None
    cmd_generate(args)
    summary = run_once(s, retrain="always")
    from screentime.model.predict import load_latest

    _, card = load_latest(s)
    _print_card(card)
    print(f"\npipeline: {summary['ingest']['rows_new']:,} events ingested, "
          f"{summary['features_written']} feature rows, {summary['scored']:,} windows scored "
          f"in {summary['duration_s']}s")
    print("next: `screentime dashboard`")


def cmd_status(args) -> None:
    from screentime.etl import Warehouse
    from screentime.features.views import open_store

    s = _settings(args)
    wh = Warehouse(s.warehouse_dir)
    print(json.dumps({
        "files_ingested": len(wh.manifest()["files"]),
        "event_sources": wh.sources(),
        "feature_watermarks": open_store(s).watermarks(),
        "latest_model": json.loads((s.models_dir / "latest.json").read_text())
        if (s.models_dir / "latest.json").exists() else None,
    }, indent=2))


def cmd_dashboard(args) -> None:
    app = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
    env_args = ["--", "--data-dir", args.data_dir] if args.data_dir else []
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), *env_args]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="screentime", description=__doc__)
    p.add_argument("--data-dir", default=None, help="data directory (default: ./data or $SCREENTIME_DATA_DIR)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def gen_args(sp):
        sp.add_argument("--users", type=int, default=4)
        sp.add_argument("--days", type=int, default=45)
        sp.add_argument("--start", default="2026-09-01")
        sp.add_argument("--seed", type=int, default=7)
        sp.add_argument("--format", default="mixed",
                        choices=["mixed", "android", "activitywatch", "ios", "canonical"])

    sp = sub.add_parser("generate", help="write synthetic exports (default: into the inbox)")
    gen_args(sp)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("demo", help="generate synthetic data and run the full pipeline")
    gen_args(sp)
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("ingest", help="load export files (default: everything in the inbox)")
    sp.add_argument("paths", nargs="*")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("materialize", help="compute new feature rows into the feature store")
    sp.add_argument("--force", action="store_true", help="recompute from scratch")
    sp.set_defaults(func=cmd_materialize)

    sp = sub.add_parser("train", help="train + evaluate the precursor model")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("score", help="current risk per user from the online store")
    sp.set_defaults(func=cmd_score)

    for name, func, help_ in (("run", cmd_run, "one pipeline run (for cron)"),
                              ("schedule", cmd_schedule, "run the pipeline on an interval")):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--retrain", default="auto", choices=["auto", "always", "never"])
        if name == "schedule":
            sp.add_argument("--every", default="15m")
            sp.add_argument("--max-runs", type=int, default=None)
        sp.set_defaults(func=func)

    sub.add_parser("status", help="what has been ingested, materialised and trained").set_defaults(func=cmd_status)
    sub.add_parser("dashboard", help="launch the Streamlit dashboard").set_defaults(func=cmd_dashboard)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
