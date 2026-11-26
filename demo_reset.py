"""Reset data/agent.db before recording a demo, so the agent analyses an incident from scratch.

What the model sees from earlier work (memory.Memory.digest) and what the GUI shows on an incident card:
    - incidents.conclusion / status     -> "Conclusion so far: ..." on the card, and in the system prompt
    - decisions                         -> "Recent human/agent decisions" in the system prompt
    - sessions.summary                  -> "Previous session summary" in the system prompt
    - notes                             -> "Notes to remember" in the system prompt
This clears those four. Incidents, transitions, cached investigations, the HTTP cache and the cost log are kept,
so the demo still runs fast and the budget caps still count earlier spending.

Stop the GUI first: it writes a session summary when it shuts down, which would undo the reset.

Usage:
    python demo_reset.py                          # back up to data/agent.db.before-demo (once), then reset
    python demo_reset.py --incident I261007-151b58  # reset only this incident's conclusion (memory still cleared)
    python demo_reset.py --check                  # show what the model would still see, change nothing
    python demo_reset.py --restore                # put the backup back
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

from snapshot import DATA_DIR


def counts(db: sqlite3.Connection, incident: str | None) -> dict[str, int]:
    where = " AND id=?" if incident else ""
    args = (incident,) if incident else ()
    q = lambda sql, a=(): db.execute(sql, a).fetchone()[0]
    return {
        "incident conclusions": q(f"SELECT count(*) FROM incidents WHERE conclusion IS NOT NULL{where}", args),
        "incidents not open": q(f"SELECT count(*) FROM incidents WHERE status NOT IN ('open', 'dismissed'){where}",
                                args),
        "decisions": q("SELECT count(*) FROM decisions"),
        "session summaries": q("SELECT count(*) FROM sessions WHERE summary IS NOT NULL AND summary != ''"),
        "notes": q("SELECT count(*) FROM notes"),
    }


def show(title: str, c: dict[str, int]) -> None:
    print(title)
    for k, v in c.items():
        print(f"  {k:22} {v}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=DATA_DIR / "agent.db")
    p.add_argument("--incident", help="reset only this incident's status and conclusion (default: all incidents)")
    p.add_argument("--check", action="store_true", help="only report, change nothing")
    p.add_argument("--restore", action="store_true", help="replace the database with the backup")
    args = p.parse_args(argv)
    backup = args.db.with_name(args.db.name + ".before-demo")

    if args.restore:
        if not backup.exists():
            print(f"no backup at {backup}", file=sys.stderr)
            return 1
        shutil.move(backup, args.db)
        print(f"restored {args.db} from {backup}")
        return 0
    if not args.db.exists():
        print(f"no database at {args.db}", file=sys.stderr)
        return 1

    db = sqlite3.connect(args.db)
    if args.check:
        show(f"{args.db}:", counts(db, args.incident))
        return 0

    # keep the first backup: a second run must not overwrite the real data with an already-reset copy
    if backup.exists():
        print(f"backup already exists, keeping it: {backup}")
    else:
        db.close()
        shutil.copy2(args.db, backup)
        print(f"backup: {backup}")
        db = sqlite3.connect(args.db)

    show("before:", counts(db, args.incident))
    where = " WHERE id=?" if args.incident else " WHERE status != 'dismissed'"
    with db:
        db.execute(f"UPDATE incidents SET status='open', conclusion=NULL, conclusion_version=NULL{where}",
                   (args.incident,) if args.incident else ())
        db.execute("DELETE FROM decisions")
        db.execute("UPDATE sessions SET summary=NULL")
        db.execute("DELETE FROM notes")
    show("after:", counts(db, args.incident))
    print(f"restore later with: python {Path(__file__).name} --restore")
    return 0


if __name__ == "__main__":
    sys.exit(main())
