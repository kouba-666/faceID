"""成员 B 的最小化审计日志。

审计原则：记录“做了什么决定”，不记录原始人脸图像、embedding 或完整身份号。
正式系统应把 salt 放到安全配置/密钥管理系统中，而不是硬编码。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .verify import VerificationOutcome


@dataclass(frozen=True)
class AuditEvent:
    event_id: str
    created_at_utc: str
    subject_token: str
    purpose: str
    route: str
    granted: bool
    decision_code: str
    confidence_band: str
    uses_biometrics: bool
    required_steps: int
    score: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AuditLog:
    """内存审计日志：可导出 JSON，但不会保存原始 embedding。"""

    def __init__(self, *, salt: bytes | None = None) -> None:
        self._salt = salt if salt is not None else secrets.token_bytes(32)
        self._events: list[AuditEvent] = []

    def _subject_token(self, subject_id: str) -> str:
        return hashlib.sha256(self._salt + subject_id.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _confidence_band(outcome: "VerificationOutcome") -> str:
        band = getattr(outcome, "confidence_band", None)
        if band:
            return str(band)
        if outcome.score is None:
            return "not_scored"
        return "accepted" if outcome.granted else "rejected"

    def record_outcome(
        self,
        subject_id: str,
        outcome: "VerificationOutcome",
        *,
        event_id: str | None = None,
        created_at_utc: str | None = None,
    ) -> AuditEvent:
        """记录结果；只写 score，不写 query/template/原图。"""
        event = AuditEvent(
            event_id=event_id or secrets.token_hex(8),
            created_at_utc=created_at_utc
            or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            subject_token=self._subject_token(subject_id),
            purpose=str(getattr(outcome, "purpose", "door_access")),
            route=str(outcome.route),
            granted=bool(outcome.granted),
            decision_code=str(getattr(outcome, "decision_code", outcome.route)),
            confidence_band=self._confidence_band(outcome),
            uses_biometrics=bool(getattr(outcome, "uses_biometrics", True)),
            required_steps=int(getattr(outcome, "required_steps", 1)),
            score=None if outcome.score is None else round(float(outcome.score), 6),
            reason=str(outcome.reason),
        )
        self._events.append(event)
        return event

    def extend(self, events: list[AuditEvent]) -> None:
        self._events.extend(events)

    def last(self) -> AuditEvent | None:
        return self._events[-1] if self._events else None

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(self._events)

    def to_list(self) -> list[dict[str, Any]]:
        return [event.to_dict() for event in self._events]

    def summary(self) -> dict[str, Any]:
        routes: dict[str, int] = {}
        granted = 0
        biometrics = 0
        for event in self._events:
            routes[event.route] = routes.get(event.route, 0) + 1
            granted += int(event.granted)
            biometrics += int(event.uses_biometrics)
        total = len(self._events)
        return {
            "total_events": total,
            "granted_events": granted,
            "denied_events": total - granted,
            "biometric_events": biometrics,
            "non_biometric_events": total - biometrics,
            "route_counts": dict(sorted(routes.items())),
        }

    def export_json(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "warning": "审计日志只包含决策元数据，不包含原始人脸图像或 embedding。",
            "events": self.to_list(),
            "summary": self.summary(),
        }
        output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return output

