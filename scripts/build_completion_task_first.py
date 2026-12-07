"""Verify new public-question-inspired technical cases without using question text."""

import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

from src.completion import DATA
from src.pilot import write


def git_mirror():
    with tempfile.TemporaryDirectory(prefix="synapseir-remote-mirror-") as temporary:
        root = Path(temporary)

        def git(*args):
            return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                                  text=True, timeout=5).stdout.strip()

        version = git("--version")
        if version != "git version 2.45.0.windows.1":
            raise ValueError(f"Expected the pinned Git runtime, got {version}")
        for name in ("upstream", "primary", "backup"):
            git("init", "--bare", "-q", name)
        git("init", "-q", "-b", "main", "working")
        git("-C", "working", "-c", "user.name=SynapseIR", "-c", "user.email=fixture@example.invalid",
            "commit", "-qm", "local fixture", "--allow-empty")
        git("-C", "working", "remote", "add", "release", "../upstream")
        for remote in ("../primary", "../backup"):
            git("-C", "working", "remote", "set-url", "--add", "--push", "release", remote)
        assert git("-C", "working", "remote", "get-url", "release") == "../upstream"
        git("-C", "working", "push", "release", "main")
        git("-C", "working", "fetch", "--prune", "release")
        assert not git("-C", "working", "for-each-ref", "refs/remotes/release/main")
        assert not git("-C", "upstream", "for-each-ref", "refs/heads/main")
        for name in ("primary", "backup"):
            assert git("-C", name, "rev-parse", "main") == git("-C", "working", "rev-parse", "main")
    return version


def sqlite_deferred():
    if sqlite3.sqlite_version != "3.45.1":
        raise ValueError(f"Expected SQLite 3.45.1, got {sqlite3.sqlite_version}")
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE parent(id INTEGER PRIMARY KEY);
            CREATE TABLE deferred(parent_id INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED);
            CREATE TABLE immediate(parent_id INTEGER REFERENCES parent(id));
            BEGIN;
            INSERT INTO deferred VALUES(7);
        """)
        try:
            db.execute("INSERT INTO immediate VALUES(7)")
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("Immediate constraint accepted a missing parent")
        try:
            db.execute("COMMIT")
        except sqlite3.IntegrityError:
            assert db.in_transaction
        else:
            raise AssertionError("Deferred constraint allowed an orphan to commit")
        db.execute("INSERT INTO parent VALUES(7)")
        db.execute("COMMIT")
        assert db.execute("SELECT parent_id FROM deferred").fetchone() == (7,)
    return sqlite3.sqlite_version


def main():
    git_version = git_mirror()
    sqlite_version = sqlite_deferred()
    write(DATA / "task_first_non_python.json", {
        "status": "Source and execution checks. Outside every measured training and evaluation split pending review.",
        "cases": [
            {
                "id": "git-mirror-push-urls", "family": "git-remotes", "runtime": git_version,
                "inspiration": "https://stackoverflow.com/questions/849308/how-can-i-pull-push-from-multiple-remote-locations",
                "turns": ["Maya: Keep the integration repository as the sole default fetch source for our release remote.",
                          "Dev: Push one branch to both release replicas with the same command.",
                          "Jo: The integration repository must receive no push."],
                "candidates": [
                    {"url": "https://git-scm.com/docs/git-fetch/2.45.0#_named_remote_in_configuration_file",
                     "section": "Named remote in configuration file",
                     "observation": "Push URLs override the ordinary URL for pushing and can include both replicas. All three behaviors passed on local repositories."},
                    {"url": "https://git-scm.com/docs/git-config/2.45.0", "section": "remote.<name>.url and remote.<name>.pushurl",
                     "observation": "Defines the settings without the explicit destination rules present in the fetch reference."},
                    {"url": "https://git-scm.com/docs/git-remote/2.45.0", "section": "set-url",
                     "observation": "Explains the options and advises separate remote names when fetch and push repositories diverge. Separate names would change the requested workflow."},
                ],
            },
            {
                "id": "sqlite-load-before-parent", "family": "sqlite-foreign-keys", "runtime": sqlite_version,
                "inspiration": "https://stackoverflow.com/questions/67912070/modify-a-row-that-is-under-a-foreign-key-constraint",
                "turns": ["Dev: Our import may see a child record before its parent in the same explicit transaction.",
                          "Maya: When the transaction reaches commit, the database has to reject any remaining orphan.",
                          "Jo: Keep the normal immediate checks on other foreign keys."],
                "candidates": [
                    {"url": "https://www.sqlite.org/foreignkeys.html#fk_deferred", "section": "4.2 Deferred Foreign Key Constraints",
                     "observation": "Deferral can be declared per foreign key. Executed insert, rejected commit, and fixed commit."},
                    {"url": "https://www.sqlite.org/pragma.html#pragma_defer_foreign_keys", "section": "defer_foreign_keys",
                     "observation": "Enabling this transaction pragma defers all foreign keys, conflicting with the last requirement."},
                ],
            },
            {
                "id": "postgres-transaction-lock-budget", "family": "postgres-session-settings", "runtime": "PostgreSQL 16 documentation",
                "inspiration": "https://stackoverflow.com/questions/75016015/set-local-can-only-be-used-in-transaction-blocks-warning-in-postgresql",
                "turns": ["Jo: Abort our migration if it waits more than two seconds trying to acquire any lock.",
                          "Dev: Let work proceed longer once it has a lock.",
                          "Maya: Restore the ordinary setting before the pooled connection is reused."],
                "candidates": [
                    {"url": "https://www.postgresql.org/docs/16/sql-set.html", "section": "Description",
                     "observation": "Defines transaction-local scope and restoration, leaving the lock-only semantics to the setting reference."},
                    {"url": "https://www.postgresql.org/docs/16/runtime-config-client.html#GUC-LOCK-TIMEOUT", "section": "lock_timeout",
                     "observation": "Defines time per lock acquisition. The header and scope evidence lives in SQL SET, so the two distinct pages should be reviewed jointly before assigning a single-document positive."},
                ],
            },
        ],
    })


if __name__ == "__main__":
    main()
