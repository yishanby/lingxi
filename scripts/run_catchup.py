"""One-off: drain the extraction backlog for a session."""
import asyncio
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

from app.config import settings
from app.services import memory_health
from app.services.md_store import MarkdownMemoryStore
from app.services.rag import MEMORY_BASE

SID = int(sys.argv[1]) if len(sys.argv) > 1 else 9
BATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 60


async def main():
    store = MarkdownMemoryStore(MEMORY_BASE)

    before = await memory_health.check(store, SID)
    print(f"[{time.strftime('%H:%M:%S')}] start: "
          f"{before.checkpoint}/{before.total} (lag {before.lag})",
          flush=True)
    if before.lag <= 0:
        print("nothing to do")
        return

    import sqlite3
    conn = sqlite3.connect("data/sillytavern_feishu.db")
    cur = conn.cursor()
    bid = settings.background_backend_id
    row = None
    if bid:
        cur.execute(
            "SELECT provider, model, base_url, params FROM backends WHERE id=?",
            (bid,),
        )
        row = cur.fetchone()
    if row is None:
        cur.execute("SELECT provider, model, base_url, params FROM backends LIMIT 1")
        row = cur.fetchone()
    conn.close()

    backend = {
        "provider": row[0],
        "api_key": settings.default_llm_api_key or "dummy",
        "model": row[1],
        "base_url": row[2] or "",
        "params": json.loads(row[3]) if row[3] else {},
    }
    print(f"backend: {backend['model']} @ {backend['base_url']}", flush=True)

    total_done = 0
    for round_no in range(1, 12):
        def _on_batch(index, count, last_record):
            print(f"[{time.strftime('%H:%M:%S')}]   batch {index}/{count} "
                  f"-> record {last_record}", flush=True)

        done, checkpoint, added = await memory_health.catchup(
            store, SID, backend, batch=BATCH, max_batches=3,
            progress=_on_batch,
        )
        total_done += done
        report = await memory_health.check(store, SID)
        print(f"[{time.strftime('%H:%M:%S')}] round {round_no}: "
              f"{done} batch(es) -> checkpoint {checkpoint} "
              f"(lag {report.lag})", flush=True)
        if added:
            print(f"    new characters: {', '.join(added)}", flush=True)
        if done == 0 or report.lag <= 0:
            break

    final = await memory_health.check(store, SID)
    print(f"\n[{time.strftime('%H:%M:%S')}] DONE: {total_done} batches, "
          f"checkpoint {final.checkpoint}/{final.total} (lag {final.lag}), "
          f"healthy={final.healthy}", flush=True)


asyncio.run(main())
