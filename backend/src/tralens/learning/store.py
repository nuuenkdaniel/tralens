"""Owner consent, bounded review queue and versioned models in the reader database."""

import json
import os
import time

from ..devui.server import RequestError


# Charge BEFORE sending, including calls interrupted by a new translation.
# Daily limits and the opt-in survive both restarts and changes to the settings.
def daily_limit():
    value = os.environ.get("TRALENS_ASTRA_DAILY_PAGES", "12")
    return min(128, int(value)) if value.isascii() and value.isdecimal() and len(value) <= 3 else 0


def setup(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS learning_settings(
            id INTEGER PRIMARY KEY CHECK(id=1), mode TEXT DEFAULT 'off', epoch INTEGER DEFAULT 0,
            active TEXT DEFAULT '{}', previous TEXT, result TEXT DEFAULT '{}',
            revision INTEGER DEFAULT 0, trained INTEGER DEFAULT 0,
            day INTEGER DEFAULT 0, calls INTEGER DEFAULT 0);
        INSERT OR IGNORE INTO learning_settings(id) VALUES(1);
        CREATE TABLE IF NOT EXISTS visual_reviews(
            page TEXT PRIMARY KEY REFERENCES pages(id) ON DELETE CASCADE,
            epoch INTEGER, teacher INTEGER, job TEXT, state TEXT DEFAULT 'enrolled',
            evidence BLOB, fingerprint TEXT, series TEXT, examples TEXT, report TEXT, undo BLOB,
            updated INTEGER DEFAULT 0);
        CREATE INDEX IF NOT EXISTS review_state ON visual_reviews(state);
        CREATE INDEX IF NOT EXISTS review_fingerprint ON visual_reviews(fingerprint);
        CREATE TRIGGER IF NOT EXISTS review_expire AFTER UPDATE OF status ON pages
        WHEN new.status='queued' AND old.status NOT IN ('queued','waiting','running')
        BEGIN DELETE FROM visual_reviews WHERE page=new.id; END;
        CREATE TRIGGER IF NOT EXISTS review_recorded AFTER UPDATE OF examples ON visual_reviews
        WHEN new.examples IS NOT NULL
        BEGIN UPDATE learning_settings SET revision=revision+1; END;
        CREATE TRIGGER IF NOT EXISTS review_withdrawn AFTER DELETE ON visual_reviews
        WHEN old.examples IS NOT NULL
        BEGIN UPDATE learning_settings SET revision=revision+1; END;
    """)


def available(config):
    return bool(
        config.isolated_workers
        and config.reader_mode
        and config.reconstruction_config
        and config.device.startswith("gpu:")
        and os.environ.get("TRALENS_READER_LAMA_DEVICE", "cuda") == "cuda"
        and (os.environ.get("TRALENS_VISUAL_QUALITY") or "1") in ("1", "cuda")
    )


def enroll(db, chapter, account, settings, config):
    """Only fresh uploads, under the mode agreed to when the user added them."""
    if account != "owner" or not available(config):
        return
    mode, epoch = db.execute("SELECT mode,epoch FROM learning_settings").fetchone()
    options = json.loads(settings)
    if (
        mode not in ("local", "astra")
        or options["reconstruction_policy"] != "auto"
        or options["replacement_policy"] != "all"
        or options["visibility_policy"] != "always-show"
        or options["removal_policy"] != "aggressive"
    ):
        return
    from ..translation.luna import MODELS

    remote = (
        mode == "astra" and config.frontier_provider == "chatgpt" and options.get("translation_model") in MODELS
    )
    db.execute(
        """INSERT INTO visual_reviews(page,epoch,teacher)
                  SELECT p.id,?,? FROM pages p JOIN chapters c ON c.id=p.chapter
                  JOIN books b ON b.id=c.book WHERE p.chapter=? AND b.account='owner'""",
        (epoch, int(remote), chapter),
    )


def configure(db, action, config, connected):
    if action in ("local", "astra") and not available(config):
        raise RequestError("GPU background learning is unavailable.", 409)
    db.execute("BEGIN IMMEDIATE")
    if action in ("off", "local", "astra"):
        if action == "astra" and (not connected or config.frontier_provider != "chatgpt" or not daily_limit()):
            raise RequestError("Connect ChatGPT and enable a review budget first.", 409)
        if db.execute("SELECT mode FROM learning_settings").fetchone()[0] == action:
            return
        db.execute("UPDATE learning_settings SET mode=?,epoch=epoch+1", (action,))
        db.execute("DELETE FROM visual_reviews WHERE state IN ('enrolled','pending')")
    elif action == "rollback":
        if not db.execute("""UPDATE learning_settings SET active=previous,previous=NULL,result='{}',epoch=epoch+1
                             WHERE previous IS NOT NULL""").rowcount:
            raise RequestError("There is no model to roll back.", 409)
        db.execute(
            "UPDATE visual_reviews SET epoch=(SELECT epoch FROM learning_settings) WHERE state IN ('enrolled','pending')"
        )
    elif action == "forget":
        db.execute("DELETE FROM visual_reviews WHERE undo IS NULL")
        db.execute("UPDATE visual_reviews SET fingerprint=NULL,series=NULL,examples=NULL,report=NULL")
        db.execute("""UPDATE learning_settings SET mode='off',epoch=epoch+1,active='{}',previous=NULL,
                      result='{}',trained=revision""")
    else:
        raise RequestError("Unknown learning setting.")


def status(db):
    config = db.execute("SELECT * FROM learning_settings").fetchone()
    summary = db.execute("""SELECT COUNT(*) AS pages, COUNT(undo) AS improved,
        COALESCE(SUM(state='pending'),0) AS pending,
        COALESCE(SUM(state='failed'),0) AS failed,
        COALESCE(SUM(state='skipped'),0) AS skipped,
        COALESCE(SUM(json_extract(report,'$.method') IN ('unavailable','interrupted')),0) AS incomplete,
        COALESCE(SUM(json_array_length(examples)),0) AS examples FROM visual_reviews""").fetchone()
    day = int(time.time() // 86400)
    models = json.loads(config["active"])
    names = [f"{style} {kind}" for kind in models for style in models[kind]]
    return dict(
        summary,
        mode=config["mode"],
        active=names,
        rollback=config["previous"] is not None,
        training=json.loads(config["result"]),
        calls=config["calls"] if config["day"] == day else 0,
        budget=daily_limit() * 2,
    )


def can_review(db):
    """A budget hint only. The binding checks are atomic in reserve()."""
    day, calls = db.execute("SELECT day,calls FROM learning_settings").fetchone()
    today = int(time.time() // 86400)
    return day <= today and (calls if day == today else 0) + 2 <= daily_limit() * 2


def queue(db, page, job, evidence):
    if (
        evidence
        and db.execute(
            "SELECT coalesce(sum(length(evidence)),0) FROM visual_reviews WHERE state='pending'"
        ).fetchone()[0]
        + len(evidence)
        <= 64 * 1024**2
    ):
        db.execute(
            """UPDATE visual_reviews SET state='pending',job=?,evidence=?,updated=unixepoch()
                      WHERE page=? AND state='enrolled' AND epoch=(SELECT epoch FROM learning_settings)
                      AND EXISTS(SELECT 1 FROM pages WHERE id=? AND job=? AND status='ready' AND document IS NULL)""",
            (job, evidence, page, page, job),
        )
    db.execute("UPDATE visual_reviews SET state='skipped' WHERE page=? AND state='enrolled'", (page,))


def needs_training(db):
    return db.execute("SELECT 1 FROM learning_settings WHERE mode!='off' AND trained!=revision").fetchone()


# Rechecked at every external boundary and in the transaction publishing the
# result. A delete, retry, account change or consent change invalidates the work.
ELIGIBLE = """ FROM visual_reviews v JOIN pages p ON v.page=p.id
    JOIN chapters c ON c.id=p.chapter JOIN books b ON b.id=c.book
    JOIN learning_settings s ON s.epoch=v.epoch
    WHERE b.account='owner' AND s.mode IN ('local','astra') AND v.state='pending'
    AND p.status='ready' AND v.job=p.job AND p.document IS NULL """


class Ineligible(Exception):
    pass


def reserve(db, row, remaining):
    from ..translation.luna import MODELS

    with db:
        db.execute("BEGIN IMMEDIATE")
        valid = db.execute(
            "SELECT p.translated_with"
            + ELIGIBLE
            + " AND v.page=? AND v.job=? AND v.epoch=? AND v.teacher=? AND s.mode='astra'",
            (row["page"], row["job"], row["epoch"], 3 - remaining),
        ).fetchone()
        if not valid or json.loads(valid[0] or "{}").get("translation_model") not in MODELS:
            raise Ineligible
        today = int(time.time() // 86400)
        db.execute("UPDATE learning_settings SET calls=0,day=? WHERE day<?", (today, today))
        if not db.execute(
            "UPDATE learning_settings SET calls=calls+1 WHERE day=? AND calls+?<=?",
            (today, remaining, daily_limit() * 2),
        ).rowcount:
            raise Ineligible
        # A preempted request must never be blindly re-sent on restart.
        db.execute("UPDATE visual_reviews SET teacher=teacher+1 WHERE page=?", (row["page"],))
