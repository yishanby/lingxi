"""CLI for deterministic, idempotent, non-destructive V2 -> V3 story migration.

Usage examples:
    python scripts/migrate_to_v3.py --all --dry-run
    python scripts/migrate_to_v3.py --session-id 9 --backup --report-json report.json
    python scripts/migrate_to_v3.py --all --backup
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sqlalchemy.ext.asyncio import create_async_engine

from app.config import settings
from app.services.db_migrations import migrate_database
from app.services.story_migrator import (
    DEFAULT_BRANCH,
    MigrationSummaryReport,
    StoryMigrator,
    create_sqlite_backup,
)


def _default_sqlite_path() -> Path:
    url = settings.database_url
    prefix = "sqlite+aiosqlite:///"
    if url.startswith(prefix):
        raw = url[len(prefix) :]
        return (REPO_ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw)
    return (REPO_ROOT / "data" / "sillytavern_feishu.db").resolve()


def _sqlite_url_for_path(db_path: Path) -> str:
    return f"sqlite+aiosqlite:///{db_path.resolve().as_posix()}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Migrate V2 Markdown story sessions into the V3 Canon SQLite tables.",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--all",
        action="store_true",
        help="Migrate all sessions discovered in SQLite and data/memory/.",
    )
    target.add_argument(
        "--session-id",
        type=int,
        action="append",
        dest="session_ids",
        metavar="ID",
        help="Migrate a specific session ID (may be passed multiple times).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and analyze all V2 files without writing to SQLite.",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create a consistent timestamped SQLite backup before modifying the DB.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write the structured JSON migration report to PATH.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Override SQLite database path (defaults to settings.database_url).",
    )
    parser.add_argument(
        "--memory-base",
        type=Path,
        default=REPO_ROOT / "data" / "memory",
        help="Override V2 memory directory (default: data/memory).",
    )
    parser.add_argument(
        "--branch",
        type=str,
        default=DEFAULT_BRANCH,
        help="Target V3 story branch name (default: main).",
    )
    return parser


def format_summary_report(report: MigrationSummaryReport) -> str:
    mode = "DRY-RUN" if report.dry_run else "APPLIED"
    lines: list[str] = [
        f"=== V2 -> V3 Story Migration Summary ({mode}) ===",
        f"Database    : {report.db_path}",
        f"Memory base : {report.memory_base}",
    ]
    if report.backup_path:
        lines.append(f"Backup      : {report.backup_path}")
    lines.extend(
        [
            f"Sessions    : total={report.sessions_total} | ok={report.sessions_succeeded} | skipped={report.sessions_skipped} | failed={report.sessions_failed}",
            "",
            "Totals:",
            f"  Chat records parsed : {report.totals.get('raw_chat_records', 0)}",
            f"  Turns migrated      : {report.totals.get('turns_migrated', 0)}",
            f"  Entities migrated   : {report.totals.get('entities_migrated', 0)} (deduplicated={report.totals.get('entities_deduplicated', 0)})",
            f"  Relationships       : {report.totals.get('relationships_migrated', 0)}",
            f"  Knowledge items     : {report.totals.get('knowledge_items_migrated', 0)}",
            f"  Plot arcs           : {report.totals.get('plot_arcs_migrated', 0)}",
            f"  Inventory items     : {report.totals.get('inventory_items_migrated', 0)}",
            f"  Episodes migrated   : {report.totals.get('episodes_migrated', 0)}",
            f"  Snapshots written   : {report.totals.get('snapshots_written', 0)}",
            f"  FTS rows indexed    : {report.totals.get('fts_rows_indexed', 0)}",
            "",
            "Per-session details:",
            "  SID | STATUS  | SOURCE      | TURNS | ENTITIES (DEDUP) | RELS | ARCS | INV | EPS | FTS",
            "  ----+---------+-------------+-------+------------------+------+------+-----+-----+-----",
        ]
    )

    for sess in report.sessions:
        lines.append(
            f"  {sess.session_id:>3} | {sess.status:<7} | {sess.source_chat:<11} | "
            f"{sess.turns_migrated:>5} | {sess.entities_migrated:>6} ({sess.entities_deduplicated:>4} dup) | "
            f"{sess.relationships_migrated:>4} | {sess.plot_arcs_migrated:>4} | "
            f"{sess.inventory_items_migrated:>3} | {sess.episodes_migrated:>3} | {sess.fts_rows_indexed:>4}"
        )
        if sess.refusal_files_skipped:
            lines.append(
                f"        refusal-skipped: {', '.join(sess.refusal_files_skipped)}"
            )
        for warn in sess.warnings:
            lines.append(f"        warning: {warn}")
        if sess.error:
            lines.append(f"        ERROR: {sess.error}")

    return "\n".join(lines)


async def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    db_path = (args.db_path or _default_sqlite_path()).resolve()
    memory_base = args.memory_base.resolve()

    backup_path_str = ""
    if args.backup and not args.dry_run:
        backup_path = create_sqlite_backup(db_path)
        backup_path_str = str(backup_path)
    elif args.backup and args.dry_run:
        print("Note: --backup ignored during --dry-run (no database changes made).")

    engine = create_async_engine(_sqlite_url_for_path(db_path), echo=False)
    try:
        if not args.dry_run:
            await migrate_database(engine)

        migrator = StoryMigrator(memory_base=memory_base, branch=args.branch)
        session_ids = None if args.all else list(dict.fromkeys(args.session_ids or []))

        report = await migrator.migrate_many(
            engine,
            session_ids=session_ids,
            dry_run=args.dry_run,
            db_path=str(db_path),
            backup_path=backup_path_str,
        )
    finally:
        await engine.dispose()

    print(format_summary_report(report))

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nJSON report written to: {args.report_json}")

    return 1 if report.sessions_failed > 0 else 0


def main() -> None:
    raise SystemExit(asyncio.run(run_cli()))


if __name__ == "__main__":
    main()