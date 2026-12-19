import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterator

from app.schemas.hypothesis import AbilityHypothesis, HypothesisEvent
from app.schemas.profile import CardProposal


def hypothesis_id_for(card_id: str) -> str:
    return f"hyp-{sha256(card_id.encode('utf-8')).hexdigest()[:20]}"


def _normalized_title(title: str) -> str:
    return re.sub(r"[\s，。！？、,:：；;.!?]", "", title)


class HypothesisStore:
    """Persist unconfirmed abilities and an append-only log of every change."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS ability_hypotheses (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    hypothesis_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ability_hypothesis_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hypothesis_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    before_json TEXT,
                    after_json TEXT NOT NULL,
                    task_id TEXT,
                    session_id TEXT,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _load(row: sqlite3.Row) -> AbilityHypothesis:
        return AbilityHypothesis.model_validate(json.loads(row["hypothesis_json"]))

    @classmethod
    def _all(cls, connection: sqlite3.Connection) -> list[AbilityHypothesis]:
        rows = connection.execute(
            "SELECT hypothesis_json FROM ability_hypotheses ORDER BY created_at, id"
        ).fetchall()
        return [cls._load(row) for row in rows]

    @staticmethod
    def _write(
        connection: sqlite3.Connection,
        event: str,
        before: AbilityHypothesis | None,
        after: AbilityHypothesis,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        after_json = json.dumps(after.model_dump(mode="json"), ensure_ascii=False)
        connection.execute(
            """
            INSERT INTO ability_hypotheses (id, status, hypothesis_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status = excluded.status,
                hypothesis_json = excluded.hypothesis_json,
                updated_at = excluded.updated_at
            """,
            (
                after.id,
                after.status,
                after_json,
                after.created_at.isoformat(),
                after.updated_at.isoformat(),
            ),
        )
        connection.execute(
            """
            INSERT INTO ability_hypothesis_events (
                hypothesis_id, event, before_json, after_json,
                task_id, session_id, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                after.id,
                event,
                json.dumps(before.model_dump(mode="json"), ensure_ascii=False) if before else None,
                after_json,
                task_id,
                session_id,
                json.dumps(details or {}, ensure_ascii=False),
                after.updated_at.isoformat(),
            ),
        )

    def list_all(self, status: str | None = None) -> list[AbilityHypothesis]:
        with self._connection() as connection:
            items = self._all(connection)
        return [item for item in items if status is None or item.status == status]

    def get(self, hypothesis_id: str) -> AbilityHypothesis:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT hypothesis_json FROM ability_hypotheses WHERE id = ?", (hypothesis_id,)
            ).fetchone()
        if row is None:
            raise KeyError(hypothesis_id)
        return self._load(row)

    def events(self) -> list[HypothesisEvent]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM ability_hypothesis_events ORDER BY id"
            ).fetchall()
        return [
            HypothesisEvent(
                id=row["id"],
                hypothesis_id=row["hypothesis_id"],
                event=row["event"],
                before=json.loads(row["before_json"]) if row["before_json"] else None,
                after=json.loads(row["after_json"]),
                task_id=row["task_id"],
                session_id=row["session_id"],
                details=json.loads(row["details_json"]),
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    def save_unsure(
        self,
        cards: list[CardProposal],
        *,
        origin: str = "experience",
        session_id: str | None = None,
    ) -> None:
        """Keep cards the student marked as unsure. Re-saving never loses a running test."""
        now = datetime.now(timezone.utc)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for card in cards:
                current = self._all(connection)
                title = _normalized_title(card.title)
                before = next((h for h in current if h.id == hypothesis_id_for(card.id)), None) or next(
                    (
                        h for h in current
                        if h.status == "pending" and _normalized_title(h.proposal.title) == title
                    ),
                    None,
                )
                if before is None:
                    after = AbilityHypothesis(
                        id=hypothesis_id_for(card.id),
                        proposal=card,
                        origin=origin,  # type: ignore[arg-type]
                        last_decision="uncertain",
                        created_at=now,
                        updated_at=now,
                    )
                else:
                    history = list(before.proposal.evidence_history)
                    seen = {(item.experience_id, item.evidence_quote) for item in history}
                    history += [
                        item for item in card.evidence_history
                        if (item.experience_id, item.evidence_quote) not in seen
                    ]
                    proposal = card.model_copy(
                        update={"id": before.proposal.id, "evidence_history": history[-30:]}
                    )
                    if before.status == "pending" and proposal == before.proposal:
                        continue
                    after = before.model_copy(
                        update={
                            "proposal": proposal,
                            "status": "pending",
                            "last_decision": "uncertain",
                            "updated_at": now,
                        }
                    )
                self._write(connection, "saved_as_unsure", before, after, session_id=session_id)

    def update(
        self,
        hypothesis_id: str,
        event: str,
        changes: dict[str, Any],
        *,
        task_id: str | None = None,
        session_id: str | None = None,
        details: dict[str, Any] | None = None,
        expected_session_id: str | None = None,
    ) -> AbilityHypothesis:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT hypothesis_json FROM ability_hypotheses WHERE id = ?", (hypothesis_id,)
            ).fetchone()
            if row is None:
                raise KeyError(hypothesis_id)
            before = self._load(row)
            if before.status != "pending":
                raise ValueError("这个能力已经有结果了。")
            if expected_session_id is not None and before.session_id != expected_session_id:
                raise ValueError("这次任务的决定已经保存过，或任务已经更换。")
            after = before.model_copy(
                update={**changes, "updated_at": datetime.now(timezone.utc)}
            )
            self._write(
                connection, event, before, after,
                task_id=task_id, session_id=session_id, details=details,
            )
            return after

    def resolve_confirmed_directly(self, cards: list[CardProposal]) -> None:
        """Close unsure abilities that the student has since confirmed as ordinary cards."""
        ids = {hypothesis_id_for(card.id) for card in cards}
        titles = {_normalized_title(card.title) for card in cards}
        for item in self.list_all("pending"):
            if item.id in ids or _normalized_title(item.proposal.title) in titles:
                self.update(
                    item.id,
                    "confirmed_directly",
                    {
                        "status": "accepted",
                        "last_decision": "accept",
                        "task_id": None,
                        "session_id": None,
                        "awaiting_decision": False,
                    },
                    task_id=item.task_id,
                    session_id=item.session_id,
                )
