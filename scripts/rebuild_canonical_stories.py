"""CLI to rebuild all curated story sessions cleanly from canonical 3-document suites.

Usage examples:
    python scripts/rebuild_canonical_stories.py --all --dry-run
    python scripts/rebuild_canonical_stories.py --all --backup --sync-md --report-json data/canonical_rebuild_report.json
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

from app.config import settings
from app.services.canonical_rebuilder import (
    CanonicalRebuildReport,
    run_canonical_rebuild,
)


def _default_sqlite_path() -> Path:
    url = settings.database_url
    prefix = "sqlite+aiosqlite:///"
    if url.startswith(prefix):
        raw = url[len(prefix) :]
        return (REPO_ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw)
    return (REPO_ROOT / "data" / "sillytavern_feishu.db").resolve()


def format_report(report: CanonicalRebuildReport) -> str:
    mode = "DRY-RUN" if report.dry_run else "APPLIED"
    lines = [
        f"=== Canonical Storyline Rebuild Summary ({mode}) ===",
        f"Database : {report.db_path}",
        f"Docs dir : {report.docs_dir}",
    ]
    if report.backup_path:
        lines.append(f"Backup   : {report.backup_path}")
    lines.extend(
        [
            "",
            "  SID | STATUS  | TURNS (TRUNC/OOC/CLN) | ENT (MAJ) | RELS | INV | ARCS | KNOW | EPS | NOTES | PRES | FTS",
            "  ----+---------+-----------------------+-----------+------+-----+------+------+-----+-------+------+-----",
        ]
    )
    for s in report.sessions:
        lines.append(
            f"  {s.session_id:>3} | {s.status:<7} | "
            f"{s.turns_after:>4} (-{s.turns_truncated}/o{s.turns_marked_ooc}/c{s.recent_turns_cleaned:>2}) | "
            f"{s.entities_count:>3} ({s.entities_major:>3}) | {s.relationships_count:>4} | "
            f"{s.inventory_count:>3} | {s.arcs_count:>4} | {s.knowledge_count:>4} | "
            f"{s.episodes_count:>3} | {s.director_notes_count:>5} | {s.present_count:>4} | {s.fts_rows:>4}"
        )
        lines.append(f"        anchor: [{s.anchor_time}] @ {s.anchor_location}")
        if s.audit_violations:
            lines.append(f"        AUDIT VIOLATIONS: {s.audit_violations}")
        if s.error:
            lines.append(f"        ERROR: {s.error}")
    return "\n".join(lines)


async def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild V3 storylines from curated canonical docs.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Rebuild all sessions discovered in specs/docs.")
    group.add_argument("--session-id", type=int, action="append", dest="session_ids")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--sync-md", action="store_true", default=False)
    parser.add_argument("--docs-dir", type=Path, default=REPO_ROOT / "data" / "canonical_docs")
    parser.add_argument("--specs-json", type=Path, default=None)
    parser.add_argument("--memory-base", type=Path, default=REPO_ROOT / "data" / "memory")
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args(argv)

    db_path = (args.db_path or _default_sqlite_path()).resolve()
    report = await run_canonical_rebuild(
        db_path=db_path,
        docs_dir=args.docs_dir.resolve(),
        specs_path=args.specs_json.resolve() if args.specs_json else None,
        memory_base=args.memory_base.resolve(),
        session_ids=None if args.all else args.session_ids,
        dry_run=args.dry_run,
        backup=args.backup,
        sync_md=args.sync_md,
    )
    print(format_report(report))

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nJSON report written to: {args.report_json}")

    has_fail = any(s.status == "failed" or s.audit_violations for s in report.sessions)
    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_cli()))
