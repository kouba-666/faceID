"""Local JSON adapter for the existing faceID algorithms.

This module never re-implements recognition or cryptography.  It exposes the
project's synthetic demo pipeline to HTML/server.py without returning vectors,
raw photos, keys or any secret material to the browser.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys
import threading
from typing import Any

import numpy as np

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from faceid.baseline import BaselineMatcher
from faceid.config import (
    DEFAULT_THRESHOLD,
    DEMO_SEED,
    EMBEDDING_DIM,
    GRAY_ZONE_MARGIN,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    TEMPLATE_DIM,
)
from faceid.demo_data import build_demo_dataset
from faceid.member_a import CancelableTemplateEngine
from faceid.member_b import (
    AccessRequest,
    AuditLog,
    ConsentContext,
    DoorAccessWorkflow,
    GateVerifier,
)
from faceid.member_c import get_matcher, tenseal_available
from faceid.similarity import normalize


class RequestError(Exception):
    """An expected client error with a safe, user-facing Chinese message."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


CHECK_LABELS = {
    "template_is_not_raw": "模板不是原始特征",
    "verify_before_revoke_accepted": "撤销前核验通过",
    "revoke_succeeded": "密钥销毁成功",
    "verify_after_revoke_rejected": "撤销后核验拒绝",
    "archived_template_still_exists": "归档中仍有旧模板",
    "reissue_uses_new_key_version": "重签使用新密钥版本",
    "verify_after_reissue_accepted": "重签后核验通过",
    "cross_key_not_linkable": "跨密钥不可关联",
    "baseline_identifies_genuine": "基线识别本人",
    "scheme_b_accepts_genuine": "方案 B 接受本人",
    "scheme_b_denies_impostor": "方案 B 拒绝冒名",
    "gray_zone_not_auto_granted": "灰区不自动放行",
    "gray_zone_can_be_resolved": "灰区可复核",
    "refusal_keeps_equal_access": "拒刷脸仍有同等通道",
    "invalid_alternative_denied": "无效凭证被拒绝",
    "purpose_expansion_blocked": "目的外调用被阻断",
    "separate_consent_missing_blocked": "缺少单独同意被阻断",
    "notice_missing_blocked": "缺少告知确认被阻断",
    "governance_checks_passed": "治理检查通过",
    "real_ckks_backend": "真实 CKKS 后端",
    "client_has_secret_key": "终端持有私钥",
    "server_has_no_secret_key": "服务端无私钥",
    "server_cannot_decrypt_score": "服务端不能解密分数",
    "client_can_decrypt_score": "终端可解密分数",
    "server_holds_no_plaintext": "服务端不持明文",
    "ciphertext_larger_than_plaintext": "密文载荷大于明文",
    "decisions_match_plaintext": "决策与明文一致",
    "score_error_within_tolerance": "误差在容差内",
    "genuine_query_accepted": "本人查询通过",
    "impostor_query_denied": "冒名查询拒绝",
}

CONDITION_LABELS = {
    "normal": "正常质量",
    "low_quality": "低质量",
    "intruder": "未注册冒名样本",
    "gray_zone": "灰区样本",
}

CONDITION_SHORT = {
    "normal": "正常",
    "low_quality": "低质量",
    "intruder": "冒名",
    "gray_zone": "灰区",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite(value: Any, digits: int = 6) -> float | None:
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def _deep_safe(value: Any) -> Any:
    """Convert numpy scalars and reject non-finite result payloads."""
    if isinstance(value, dict):
        return {str(k): _deep_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_deep_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _bool_field(body: dict[str, Any], key: str, default: bool | None = None) -> bool:
    if key not in body or body[key] is None:
        if default is None:
            raise RequestError(f"缺少布尔字段：{key}")
        return default
    value = body[key]
    if type(value) is not bool:
        raise RequestError(f"字段 {key} 必须是布尔值 true/false")
    return value


def _str_field(body: dict[str, Any], key: str, *, max_length: int = 96) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise RequestError(f"字段 {key} 必须是有效的非空字符串")
    return value.strip()


class Dashboard:
    """Stateful in-memory facade over the existing project modules."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else PROJECT_ROOT
        self._lock = threading.RLock()
        self.dataset = build_demo_dataset(seed=DEMO_SEED)
        self.threshold = float(DEFAULT_THRESHOLD)
        self.matcher: Any = None
        self.photo_service: Any = None
        self._pending_reviews: dict[str, Any] = {}
        self._a_history: dict[str, list[dict[str, Any]]] = {}
        self._sample_meta: dict[str, dict[str, Any]] = {}
        self._intruder_ids: set[str] = set()
        self._gray_embeddings: dict[str, np.ndarray] = {}
        self._build_metadata()
        self._initialize_matchers()

    # ------------------------------------------------------------------ setup
    def _build_metadata(self) -> None:
        self._probe_lookup = {}
        for probe in self.dataset.probes:
            self._probe_lookup[probe.sample_id] = probe
            self._sample_meta[probe.sample_id] = {
                "id": probe.sample_id,
                "user": probe.user_id,
                "condition": probe.condition,
                "label": f"{probe.user_id} · {CONDITION_SHORT.get(probe.condition, probe.condition)}样本",
                "condition_label": CONDITION_LABELS.get(probe.condition, probe.condition),
                "is_intruder": False,
                "description": "同一注册身份的合成现场探测向量",
            }
        for probe in self.dataset.intruder_probes:
            self._probe_lookup[probe.sample_id] = probe
            self._intruder_ids.add(probe.user_id)
            self._sample_meta[probe.sample_id] = {
                "id": probe.sample_id,
                "user": probe.user_id,
                "condition": "intruder",
                "label": f"{probe.user_id} · 冒名样本 {probe.sample_id.rsplit('-', 1)[-1]}",
                "condition_label": CONDITION_LABELS["intruder"],
                "is_intruder": True,
                "description": "未注册身份，用于验证冒名拒绝能力",
            }
        gray_target = (
            self.threshold - 0.5 * GRAY_ZONE_MARGIN
            if GRAY_ZONE_MARGIN > 0.0
            else self.threshold - 0.01
        )
        for uid in self.dataset.identity_ids:
            template = normalize(self.dataset.gallery[uid])
            rng = np.random.default_rng(DEMO_SEED + 911)
            orthogonal = rng.normal(size=template.size)
            orthogonal = orthogonal - np.dot(orthogonal, template) * template
            orthogonal = normalize(orthogonal)
            target = float(np.clip(gray_target, -1.0, 1.0))
            other_weight = float(np.sqrt(max(0.0, 1.0 - target * target)))
            self._gray_embeddings[uid] = normalize(target * template + other_weight * orthogonal)
            sid = "gray"
            # Each registered user exposes the same sample id scoped by user_id.
            self._sample_meta[f"gray:{uid}"] = {
                "id": sid,
                "user": uid,
                "condition": "gray_zone",
                "label": f"{uid} · 灰区复核样本",
                "condition_label": CONDITION_LABELS["gray_zone"],
                "is_intruder": False,
                "description": "按方案 B 构造的临界分数样本，必须转人工复核",
            }

    def _initialize_matchers(self) -> None:
        self.baseline = BaselineMatcher(threshold=self.threshold)
        for uid, embedding in self.dataset.gallery.items():
            self.baseline.enroll(uid, embedding)
        self.engine = CancelableTemplateEngine(
            template_dim=TEMPLATE_DIM,
            threshold=self.threshold,
            deterministic_key_seed=b"exp5-faceid-web-demo-v1",
        )
        for uid, embedding in self.dataset.gallery.items():
            record = self.engine.enroll(uid, embedding)
            self._a_history[uid] = [{
                "version": int(record.key_version),
                "event": "初始签发",
                "created_at": _utc_now(),
            }]
        self.verifier = GateVerifier(
            templates=self.dataset.gallery,
            threshold=self.threshold,
            gray_zone_margin=GRAY_ZONE_MARGIN,
        )
        self.audit_log = AuditLog(salt=b"exp5-faceid-web-audit-v1")
        self.workflow = DoorAccessWorkflow(
            self.verifier,
            audit_log=self.audit_log,
            require_separate_consent=True,
        )

    # ---------------------------------------------------------------- helpers
    @property
    def _registered_ids(self) -> tuple[str, ...]:
        return self.dataset.identity_ids

    def _registered_uid(self, raw: Any) -> str:
        if not isinstance(raw, str) or not raw.strip():
            raise RequestError("请选择有效的声明身份")
        uid = raw.strip()
        if uid not in self.dataset.gallery:
            raise RequestError("声明身份未注册或不在演示数据中")
        return uid

    def _sample(self, uid: str, sid: Any, *, mode: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not isinstance(sid, str) or not sid.strip() or len(sid) > 96:
            raise RequestError("请选择有效的探测样本")
        sid = sid.strip()
        if sid == "gray":
            if mode != "face":
                raise RequestError("灰区复核样本仅用于方案 B 的人脸核验")
            if uid not in self.dataset.gallery:
                raise RequestError("灰区样本必须绑定已注册身份")
            meta = dict(self._sample_meta[f"gray:{uid}"])
            return self._gray_embeddings[uid], meta
        probe = self._probe_lookup.get(sid)
        if probe is None:
            raise RequestError("探测样本不存在")
        meta = dict(self._sample_meta[sid])
        if mode == "baseline":
            if probe.user_id != uid:
                raise RequestError("探测样本与所选身份不匹配")
        else:
            if uid not in self.dataset.gallery:
                raise RequestError("该身份未注册")
            if not probe.is_intruder and probe.user_id != uid:
                raise RequestError("探测样本与声明身份不匹配")
        return probe.embedding, meta

    def _load_json(self, relative: str) -> Any | None:
        path = (self.root / relative).resolve()
        try:
            path.relative_to(self.root.resolve())
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def _evaluation(self) -> dict[str, Any] | None:
        raw = self._load_json("results/evaluation.json")
        if not isinstance(raw, dict) or not isinstance(raw.get("schemes"), dict):
            return None
        return _deep_safe(raw)

    def _public_samples(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for probe in self.dataset.probes:
            result.append(dict(self._sample_meta[probe.sample_id]))
        for probe in self.dataset.intruder_probes:
            result.append(dict(self._sample_meta[probe.sample_id]))
        for uid in self.dataset.identity_ids:
            result.append(dict(self._sample_meta[f"gray:{uid}"]))
        return result

    # ------------------------------------------------------------------- GET
    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if path == "/api/health":
                return self.health()
            if path == "/api/overview":
                return self.overview()
            if path == "/api/evaluation":
                data = self._evaluation()
                if data is None:
                    raise RequestError("尚未找到 results/evaluation.json", 404)
                return {"available": True, "source": "results/evaluation.json", "data": data}
            if path == "/api/reports":
                return self.reports()
            if path == "/api/photo/status":
                return self._call_photo("status")
            if path == "/api/scheme-a/status":
                return self._scheme_a_status(params.get("user_id"), params.get("sample_id"))
            if path == "/api/scheme-b/status":
                return self._scheme_b_status()
            raise RequestError("接口不存在", 404)

    def post(self, path: str, body: Any) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, dict):
                raise RequestError("请求体必须是 JSON 对象")
            if path == "/api/baseline/identify":
                return self._baseline_identify(body)
            if path == "/api/scheme-a/revoke":
                return self._scheme_a_revoke(body)
            if path == "/api/scheme-a/reissue":
                return self._scheme_a_reissue(body)
            if path == "/api/scheme-b/verify":
                return self._scheme_b_verify(body)
            if path == "/api/scheme-b/review":
                return self._scheme_b_review(body)
            if path == "/api/scheme-c/compare":
                return self._scheme_c_compare(body)
            if path == "/api/photo/identify":
                return self._call_photo(
                    "identify",
                    consent=body.get("consent"),
                    image_data_url=body.get("image_data_url"),
                    liveness_session_id=body.get("liveness_session_id"),
                    threshold=body.get("threshold"),
                )
            if path == "/api/photo/enroll":
                return self._call_photo(
                    "enroll",
                    name=body.get("name"),
                    consent=body.get("consent"),
                    image_data_url=body.get("image_data_url"),
                    liveness_session_id=body.get("liveness_session_id"),
                )
            if path == "/api/photo/delete":
                return self._call_photo("delete_profile", body.get("profile_id"))
            if path == "/api/photo/liveness/start":
                return self._call_photo("start_liveness", consent=body.get("consent"))
            if path == "/api/photo/liveness/frames":
                return self._call_photo(
                    "process_liveness_frames", body.get("session_id"), body.get("frames")
                )
            raise RequestError("接口不存在", 404)

    def _call_photo(self, action: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Lazily load the real-photo module so synthetic-only use stays lightweight."""
        try:
            from photo_service import PhotoError, PhotoService
        except Exception as exc:
            raise RequestError(f"真实照片识别组件不可用：{exc}", 503) from exc
        if self.photo_service is None:
            self.photo_service = PhotoService(root=self.root)
        try:
            return getattr(self.photo_service, action)(*args, **kwargs)
        except PhotoError as exc:
            raise RequestError(exc.message, exc.status) from exc

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "service": "FaceID local API",
            "project": PROJECT_TITLE,
            "python_version": platform.python_version(),
            "tenseal_installed": bool(tenseal_available()),
            "onnxruntime_installed": importlib.util.find_spec("onnxruntime") is not None,
            "arcface_weights_present": (self.root / "models" / "w600k_r50.onnx").is_file(),
            "matcher_initialized": self.matcher is not None,
            "time": _utc_now(),
        }

    def overview(self) -> dict[str, Any]:
        samples = self._public_samples()
        condition_counts: dict[str, int] = {}
        for item in samples:
            condition = item["condition"]
            condition_counts[condition] = condition_counts.get(condition, 0) + 1
        health = self.health()
        return _deep_safe({
            "project": PROJECT_TITLE,
            "subtitle": PROJECT_SUBTITLE,
            "service_kind": "本地 Python API",
            "synthetic": True,
            "dataset": "synthetic-demo-embeddings",
            "dataset_label": "合成演示 Embedding",
            "warning": "合成演示数据仅用于验证框架和指标口径，不可作为正式实验结论。",
            "identities": list(self.dataset.identity_ids),
            "intruder_identities": sorted(self._intruder_ids),
            "samples": samples,
            "counts": {
                "identities": len(self.dataset.identity_ids),
                "genuine_probes": len(self.dataset.probes),
                "intruder_probes": len(self.dataset.intruder_probes),
                "gray_probes": len(self.dataset.identity_ids),
                "total_samples": len(samples),
                "by_condition": condition_counts,
            },
            "config": {
                "threshold": self.threshold,
                "gray_zone_margin": GRAY_ZONE_MARGIN,
                "gray_zone_lower_bound": self.verifier.gray_zone_lower_bound,
                "embedding_dim": EMBEDDING_DIM,
                "template_dim": TEMPLATE_DIM,
                "seed": DEMO_SEED,
            },
            "capabilities": {
                "tenseal_installed": health["tenseal_installed"],
                "real_ckks_available": health["tenseal_installed"],
                "arcface_weights_present": health["arcface_weights_present"],
                "note": "实时操作使用项目内置合成演示数据；历史 LFW 测量见实验报告。",
            },
            "evaluation": self._evaluation(),
            "source": {
                "evaluation": "results/evaluation.json",
                "samples": "faceid.demo_data.build_demo_dataset",
            },
        })

    # -------------------------------------------------------------- baseline
    def _baseline_identify(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = _str_field(body, "user_id")
        sid = _str_field(body, "sample_id")
        embedding, meta = self._sample(uid, sid, mode="baseline")
        result = self.baseline.identify(embedding)
        return _deep_safe({
            "user_id": uid,
            "sample_id": sid,
            "observed_identity": uid,
            "sample_condition": meta["condition"],
            "condition_label": meta["condition_label"],
            "is_intruder": meta["is_intruder"],
            "predicted_user_id": result.predicted_user_id,
            "top_score": _finite(result.top_score),
            "accepted": bool(result.accepted),
            "threshold": self.threshold,
            "comparisons": len(self.dataset.gallery),
            "ranking": [[uid, _finite(score)] for uid, score in result.ranking],
            "mode": "1:N 闭集识别",
            "scope_note": "在全部已注册身份中搜索最相似模板",
        })

    # -------------------------------------------------------------- scheme A
    def _scheme_a_payload(self, uid: str, sid: str) -> dict[str, Any]:
        embedding, meta = self._sample(uid, sid, mode="scheme")
        active = uid in self.engine.templates
        verification = self.engine.verify(uid, embedding)
        version = self.engine.vault.current_version(uid)
        archived = self.engine.archived_template_count(uid)
        template_bytes = (
            int(self.engine.templates[uid].vector.nbytes) if active else 0
        )
        history = deepcopy(self._a_history.get(uid, []))
        if active:
            message = "活动模板可用，密钥版本有效"
        elif archived:
            message = "密钥已销毁；归档中的旧模板向量仍在，但无法参与比对"
        else:
            message = "尚未签发模板"
        return _deep_safe({
            "user_id": uid,
            "sample_id": sid,
            "sample_condition": meta["condition"],
            "condition_label": meta["condition_label"],
            "is_intruder": meta["is_intruder"],
            "active": active,
            "version": int(version) if version is not None else None,
            "status": verification.status,
            "score": None if verification.score is None else _finite(verification.score),
            "accepted": bool(verification.accepted),
            "archived": archived,
            "history": history,
            "template_dim": TEMPLATE_DIM,
            "embedding_dim": EMBEDDING_DIM,
            "template_bytes": template_bytes,
            "raw_bytes": EMBEDDING_DIM * 8,
            "key_bytes": 32 if version is not None else 0,
            "threshold": self.threshold,
            "message": message,
            "scope_note": "撤销与重新签发仅作用于方案 A 的内存状态；重启服务后恢复初始模板。",
        })

    def _scheme_a_status(self, raw_uid: Any, raw_sid: Any) -> dict[str, Any]:
        uid = self._registered_uid(raw_uid)
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise RequestError("请选择要用于核验的探测样本")
        return self._scheme_a_payload(uid, raw_sid.strip())

    def _scheme_a_revoke(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        sid = _str_field(body, "sample_id")
        self._sample(uid, sid, mode="scheme")
        if not self.engine.revoke(uid):
            raise RequestError("该身份当前没有活动模板，不能重复撤销", 409)
        return self._scheme_a_payload(uid, sid)

    def _scheme_a_reissue(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        sid = _str_field(body, "sample_id")
        self._sample(uid, sid, mode="scheme")
        if uid in self.engine.templates:
            raise RequestError("该身份已有活动模板，请先撤销旧模板再重新签发", 409)
        record = self.engine.reissue(uid, self.dataset.gallery[uid])
        self._a_history.setdefault(uid, []).append({
            "version": int(record.key_version),
            "event": "重新签发",
            "created_at": _utc_now(),
        })
        return self._scheme_a_payload(uid, sid)

    # -------------------------------------------------------------- scheme B
    def _audit_events(self, limit: int = 12) -> list[dict[str, Any]]:
        events = self.audit_log.to_list()
        return _deep_safe(list(reversed(events[-limit:])))

    def _scheme_b_status(self) -> dict[str, Any]:
        return _deep_safe({
            "threshold": self.threshold,
            "gray_zone_margin": GRAY_ZONE_MARGIN,
            "gray_zone_lower_bound": self.verifier.gray_zone_lower_bound,
            "scope": self.verifier.scope_summary(),
            "audit_summary": self.audit_log.summary(),
            "events": self._audit_events(),
            "require_separate_consent": True,
            "pending_reviews": len(self._pending_reviews),
            "note": "每个请求只与声明身份本人的一个模板比较；替代通道不采集人脸。",
        })

    def _serialize_b_response(self, result: Any, uid: str) -> dict[str, Any]:
        outcome = result.outcome
        event_id = outcome.audit_event_id or result.audit_event_id
        if event_id is None and self.audit_log.last() is not None:
            event_id = self.audit_log.last().event_id
        payload = {
            "user_id": uid,
            "granted": bool(outcome.granted),
            "score": None if outcome.score is None else _finite(outcome.score),
            "route": outcome.route,
            "reason": outcome.reason,
            "purpose": outcome.purpose,
            "uses_biometrics": bool(outcome.uses_biometrics),
            "required_steps": int(outcome.required_steps),
            "decision_code": outcome.decision_code,
            "confidence_band": outcome.confidence_band,
            "next_action": outcome.next_action,
            "comparison_scope": outcome.comparison_scope,
            "candidate_count": int(outcome.candidate_count),
            "event_id": event_id,
            "scope": result.scope,
            "events": self._audit_events(),
            "audit_summary": self.audit_log.summary(),
            "threshold": self.threshold,
            "gray_zone_lower_bound": self.verifier.gray_zone_lower_bound,
            "can_review": outcome.route == "manual_review" and event_id in self._pending_reviews,
        }
        return _deep_safe(payload)

    def _scheme_b_verify(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        method = _str_field(body, "method")
        if method not in {"face", "card", "manual"}:
            raise RequestError("method 必须是 face、card 或 manual")
        if method == "face":
            sid = _str_field(body, "sample_id")
            embedding, _ = self._sample(uid, sid, mode="face")
            consent = _bool_field(body, "consent")
            notice = _bool_field(body, "notice")
            request = AccessRequest(
                claimed_user_id=uid,
                query_embedding=embedding,
                purpose="door_access",
                allow_face=True,
                consent=ConsentContext(
                    separate_consent=consent,
                    notice_acknowledged=notice,
                ),
            )
        else:
            valid = _bool_field(body, "valid")
            request = AccessRequest(
                claimed_user_id=uid,
                query_embedding=None,
                purpose="door_access",
                allow_face=False,
                alternative_method=method,
                credential_valid=valid,
            )
        result = self.workflow.process(request)
        if result.outcome.route == "manual_review":
            event_id = result.outcome.audit_event_id or result.audit_event_id
            if event_id:
                self._pending_reviews[event_id] = result
        return self._serialize_b_response(result, uid)

    def _scheme_b_review(self, body: dict[str, Any]) -> dict[str, Any]:
        event_id = _str_field(body, "event_id")
        valid = _bool_field(body, "valid")
        if event_id not in self._pending_reviews:
            raise RequestError("该灰区事件不存在、已复核或已过期，不能重复处理", 409)
        stored = self._pending_reviews[event_id]
        decision = self.workflow.resolve_gray_zone(
            stored, method="manual", credential_valid=valid
        )
        del self._pending_reviews[event_id]
        return self._serialize_b_response(decision, stored.outcome.claimed_user_id)

    # -------------------------------------------------------------- scheme C
    def _scheme_c_compare(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        sid = _str_field(body, "sample_id")
        embedding, meta = self._sample(uid, sid, mode="scheme")
        if self.matcher is None:
            self.matcher = get_matcher()
        artifact = self.matcher.compare(self.dataset.gallery[uid], embedding)
        secure = bool(artifact.is_secure)
        payload: dict[str, Any] = {
            "user_id": uid,
            "sample_id": sid,
            "sample_condition": meta["condition"],
            "condition_label": meta["condition_label"],
            "is_intruder": meta["is_intruder"],
            "backend": str(artifact.backend),
            "is_secure": secure,
            "score": _finite(artifact.score),
            "accepted": float(artifact.score) >= self.threshold,
            "threshold": self.threshold,
            "server_ms": _finite(artifact.server_ms),
            "total_ms": _finite(artifact.total_ms),
            "note": str(artifact.note),
            "mode": "CKKS 密态相似度" if secure else "本地明文模拟",
        }
        if secure:
            boundary_ok = (
                artifact.server_has_secret_key is False
                and artifact.server_can_decrypt is False
            )
            payload.update({
                "artifact_bytes": int(artifact.artifact_bytes),
                "template_ciphertext_bytes": int(artifact.template_ciphertext_bytes),
                "query_ciphertext_bytes": int(artifact.query_ciphertext_bytes),
                "score_ciphertext_bytes": int(artifact.score_ciphertext_bytes),
                "encrypt_ms": _finite(artifact.encrypt_ms),
                "decrypt_ms": _finite(artifact.decrypt_ms),
                "server_has_secret_key": artifact.server_has_secret_key,
                "server_can_decrypt": artifact.server_can_decrypt,
                "template_reused": bool(artifact.template_reused),
                "boundary_verified": boundary_ok,
                "preview_hex": artifact.preview_bytes.hex(),
            })
        return _deep_safe(payload)

    # --------------------------------------------------------------- reports
    @staticmethod
    def _checks(raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, dict):
            return []
        return [
            {
                "key": str(key),
                "label": CHECK_LABELS.get(str(key), str(key)),
                "passed": bool(value),
            }
            for key, value in raw.items()
            if isinstance(value, bool)
        ]

    def _unavailable_report(self, member: str, key: str, title: str, source: str) -> dict[str, Any]:
        return {
            "id": key,
            "member": member,
            "title": title,
            "available": False,
            "source": source,
            "note": "未找到对应证据文件或文件格式无效。",
        }

    def _report_a(self) -> dict[str, Any]:
        source = "faceid/member_a/evidence/demo_results.json"
        raw = self._load_json(source)
        if not isinstance(raw, dict):
            return self._unavailable_report("A", "a", "可撤销模板 + 密钥销毁", source)
        meta = raw.get("metadata", {}) or {}
        evaluation = raw.get("evaluation", {}) or {}
        results = evaluation.get("test_results", {}) or {}
        scheme = results.get("scheme_a", {}) or {}
        baseline = results.get("baseline", {}) or {}
        revocation = scheme.get("revocation", {}) or {}
        unlinkability = scheme.get("unlinkability", {}) or {}
        embedder = meta.get("embedder", {}) or {}
        data = meta.get("data", {}) or {}
        split = data.get("split", {}) or {}
        metrics = [
            {"label": "测试集 AUC", "value": scheme.get("auc"), "format": "decimal"},
            {"label": "平衡准确率", "value": scheme.get("balanced_accuracy"), "format": "percent"},
            {"label": "FAR", "value": scheme.get("far"), "format": "percent"},
            {"label": "FRR", "value": scheme.get("frr"), "format": "percent"},
            {"label": "冻结阈值", "value": scheme.get("threshold"), "format": "decimal"},
            {"label": "平均延迟", "value": scheme.get("avg_latency_ms"), "format": "ms"},
        ]
        sections = [
            {
                "title": "与明文基线同口径对比",
                "caption": "同一 LFW 测试集；阈值在验证集选定后冻结",
                "rows": [
                    {"label": "基线 AUC", "value": baseline.get("auc"), "format": "decimal"},
                    {"label": "可撤销模板 AUC", "value": scheme.get("auc"), "format": "decimal"},
                    {"label": "基线 FAR", "value": baseline.get("far"), "format": "percent"},
                    {"label": "可撤销模板 FAR", "value": scheme.get("far"), "format": "percent"},
                    {"label": "基线 FRR", "value": baseline.get("frr"), "format": "percent"},
                    {"label": "可撤销模板 FRR", "value": scheme.get("frr"), "format": "percent"},
                ],
            },
            {
                "title": "撤销、归档与重新签发",
                "caption": "旧模板留档但失去可比对能力；重签生成新密钥版本",
                "rows": [
                    {"label": "撤销前核验通过", "value": revocation.get("before_revoke_accepted"), "format": "boolean"},
                    {"label": "撤销前相似度", "value": revocation.get("before_revoke_score"), "format": "decimal"},
                    {"label": "撤销后核验通过", "value": revocation.get("after_revoke_accepted"), "format": "boolean"},
                    {"label": "归档旧模板数量", "value": revocation.get("archived_templates"), "format": "integer"},
                    {"label": "重新签发密钥版本", "value": revocation.get("reissued_key_version"), "format": "version"},
                    {"label": "重签后核验通过", "value": revocation.get("after_reissue_accepted"), "format": "boolean"},
                ],
            },
            {
                "title": "不可关联性与模板代价",
                "caption": "跨密钥余弦绝对值越接近 0，越难关联新旧模板",
                "rows": [
                    {"label": "跨密钥相似度绝对值", "value": unlinkability.get("cross_key_similarity_abs"), "format": "decimal"},
                    {"label": "旧/新模板相似度绝对值", "value": unlinkability.get("old_vs_new_template_similarity_abs"), "format": "decimal"},
                    {"label": "原始特征维度", "value": embedder.get("output_dim"), "format": "integer"},
                    {"label": "可撤销模板维度", "value": meta.get("template_dim"), "format": "integer"},
                    {"label": "模板载荷", "value": scheme.get("template_bytes"), "format": "bytes"},
                    {"label": "测试身份数", "value": split.get("test_enrolled_identities"), "format": "integer"},
                ],
            },
        ]
        return _deep_safe({
            "id": "a",
            "member": "A",
            "title": "可撤销模板 + 密钥销毁",
            "subtitle": "数据层 · 独立方案 A",
            "available": True,
            "dataset": meta.get("dataset", "LFW-deepfunneled"),
            "dataset_badge": "LFW 公开照片 · ArcFace",
            "is_synthetic": bool(meta.get("is_synthetic", False)),
            "warning": str(meta.get("warning", "历史实测摘要")),
            "tag": "历史实测证据",
            "metrics": metrics,
            "sections": sections,
            "checks": self._checks(raw.get("checks")),
            "all_passed": bool(raw.get("all_passed", False)),
            "source": source,
            "note": "页面仅展示脱敏摘要，不包含人脸照片、原始 embedding 或模板向量。",
        })

    def _report_b(self) -> dict[str, Any]:
        source = "faceid/member_b/evidence/demo_results.json"
        raw = self._load_json(source)
        if not isinstance(raw, dict):
            return self._unavailable_report("B", "b", "声明式 1:1 核验 + 替代通道", source)
        meta = raw.get("metadata", {}) or {}
        fairness = raw.get("fairness_report", {}) or {}
        overall = fairness.get("overall", {}) or {}
        scope = raw.get("scope", {}) or {}
        audit = raw.get("audit", {}) or {}
        summary = audit.get("summary", {}) or {}
        route_counts = summary.get("route_counts", {}) or {}
        routes = [
            {"label": f"路线 {route}", "value": count, "format": "integer"}
            for route, count in sorted(route_counts.items())
        ]
        metrics = [
            {"label": "任务成功率", "value": overall.get("task_success_rate"), "format": "percent"},
            {"label": "平衡准确率", "value": overall.get("balanced_accuracy"), "format": "percent"},
            {"label": "FAR", "value": overall.get("far"), "format": "percent"},
            {"label": "FRR", "value": overall.get("frr"), "format": "percent"},
            {"label": "条件间 FRR 差", "value": fairness.get("max_group_frr_gap"), "format": "percent"},
            {"label": "统一阈值", "value": meta.get("threshold"), "format": "decimal"},
        ]
        sections = [
            {
                "title": "识别范围缩减",
                "caption": "先由校园卡/二维码声明身份，只核验该身份本人模板",
                "rows": [
                    {"label": "注册身份数", "value": scope.get("registered_count"), "format": "integer"},
                    {"label": "1:N 需要比较次数", "value": scope.get("comparisons_in_1n"), "format": "integer"},
                    {"label": "方案 B 比较次数", "value": scope.get("comparisons_in_1to1"), "format": "integer"},
                    {"label": "比较次数减少", "value": scope.get("comparison_reduction_count"), "format": "integer"},
                    {"label": "比较次数降幅", "value": scope.get("comparison_reduction_ratio"), "format": "percent"},
                ],
            },
            {
                "title": "最小化审计记录",
                "caption": "只记录决策元数据，不保存原始人脸图像或 embedding",
                "rows": [
                    {"label": "审计事件总数", "value": summary.get("total_events"), "format": "integer"},
                    {"label": "放行事件", "value": summary.get("granted_events"), "format": "integer"},
                    {"label": "拒绝事件", "value": summary.get("denied_events"), "format": "integer"},
                    {"label": "涉及人脸比对", "value": summary.get("biometric_events"), "format": "integer"},
                    {"label": "替代通道事件", "value": summary.get("non_biometric_events"), "format": "integer"},
                    *routes,
                ],
            },
        ]
        return _deep_safe({
            "id": "b",
            "member": "B",
            "title": "声明式 1:1 核验 + 同等替代通道",
            "subtitle": "流程与合规层 · 独立方案 B",
            "available": True,
            "dataset": meta.get("dataset", "synthetic-demo-embeddings"),
            "dataset_badge": "合成演示 · 流程验证",
            "is_synthetic": bool(meta.get("is_synthetic", True)),
            "warning": str(meta.get("warning", "合成演示摘要")),
            "tag": "合成流程证据",
            "metrics": metrics,
            "sections": sections,
            "checks": self._checks(raw.get("checks")),
            "all_passed": bool(raw.get("all_passed", False)),
            "source": source,
            "note": "该报告验证 1:1 流程与治理控制，不能代替正式人群公平性实验。",
        })

    @staticmethod
    def _mean(stats: Any) -> Any:
        return stats.get("mean") if isinstance(stats, dict) else None

    def _report_c(self) -> dict[str, Any]:
        # 优先使用真实 LFW 实测证据；缺失或损坏时回退到合成数据证据。
        # 两份文件字段同构，区别只在 metadata.is_synthetic 与阈值来源。
        lfw_source = "faceid/member_c/evidence/demo_results_lfw.json"
        synthetic_source = "faceid/member_c/evidence/demo_results.json"
        source = lfw_source
        raw = self._load_json(lfw_source)
        if not isinstance(raw, dict) or not isinstance(raw.get("aggregate_metrics"), dict):
            source = synthetic_source
            raw = self._load_json(source)
        if not isinstance(raw, dict):
            return self._unavailable_report("C", "c", "CKKS 密态相似度", source)
        meta = raw.get("metadata", {}) or {}
        aggregate = raw.get("aggregate_metrics", {}) or {}
        scenarios = raw.get("scenario_results", {}) or {}
        genuine = scenarios.get("genuine_query", {}) or {}
        impostor = scenarios.get("impostor_query", {}) or {}
        perf = raw.get("performance_steady_state", {}) or {}
        ckks = meta.get("ckks", {}) or {}
        is_synthetic = bool(meta.get("is_synthetic", True))
        selection = meta.get("threshold_selection", {}) or {}
        summary = meta.get("dataset_summary", {}) or {}
        caliber = raw.get("caliber_comparison", {}) or {}
        metrics = [
            {"label": "任务成功率", "value": aggregate.get("task_success_rate"), "format": "percent"},
            {"label": "FAR", "value": aggregate.get("far"), "format": "percent"},
            {"label": "FRR", "value": aggregate.get("frr"), "format": "percent"},
            {"label": "最大分数误差", "value": aggregate.get("max_score_error_vs_plaintext"), "format": "sci"},
            {"label": "服务端密态内积", "value": aggregate.get("mean_server_ms"), "format": "ms"},
            {"label": "端到端平均耗时", "value": aggregate.get("mean_total_ms"), "format": "ms"},
        ]
        sections = [
            {
                "title": "密态场景（本人 / 冒名各一次）",
                "caption": (
                    "真实 LFW 测试集上的一次本人查询与一次冒名查询"
                    if not is_synthetic
                    else "合成数据上的一次本人查询与一次冒名查询；仅作归档，不代表当前浏览器请求的后端"
                ),
                "rows": [
                    {"label": "后端", "value": meta.get("backend"), "format": "text"},
                    {"label": "本人样本明文分数", "value": genuine.get("plaintext_score"), "format": "decimal"},
                    {"label": "本人样本密文分数", "value": genuine.get("ciphertext_score"), "format": "decimal"},
                    {"label": "本人查询决策", "value": genuine.get("decision"), "format": "decision"},
                    {"label": "本人查询服务端耗时", "value": genuine.get("server_ms"), "format": "ms"},
                    {"label": "冒名样本明文分数", "value": impostor.get("plaintext_score"), "format": "decimal"},
                    {"label": "冒名样本密文分数", "value": impostor.get("ciphertext_score"), "format": "decimal"},
                    {"label": "冒名查询决策", "value": impostor.get("decision"), "format": "decision"},
                ],
            },
            {
                "title": "CKKS 参数与稳态性能",
                "caption": "模板密文注册一次后复用，统计后续查询的加密、密态内积与解密",
                "rows": [
                    {"label": "多项式阶数", "value": ckks.get("poly_modulus_degree"), "format": "integer"},
                    {"label": "全局缩放位数", "value": ckks.get("global_scale_bits"), "format": "integer"},
                    {"label": "稳态重复次数", "value": perf.get("repeat_runs"), "format": "integer"},
                    {"label": "查询加密均值", "value": self._mean(perf.get("query_encrypt_ms")), "format": "ms"},
                    {"label": "密态内积均值", "value": self._mean(perf.get("server_encrypted_dot_ms")), "format": "ms"},
                    {"label": "终端解密均值", "value": self._mean(perf.get("client_decrypt_ms")), "format": "ms"},
                    {"label": "模板密文载荷", "value": aggregate.get("template_ciphertext_bytes"), "format": "bytes"},
                ],
            },
        ]

        if not is_synthetic and selection:
            sections.append({
                "title": "阈值来源与测试集规模",
                "caption": "阈值只在验证集上选定，选定后冻结再用于测试集；冒名得分按 1:1 口径",
                "rows": [
                    {"label": "冻结阈值", "value": selection.get("selected_threshold"), "format": "decimal"},
                    {"label": "选阈值准则", "value": selection.get("criterion"), "format": "text"},
                    {"label": "验证集 FAR", "value": selection.get("val_far"), "format": "percent"},
                    {"label": "验证集 FRR", "value": selection.get("val_frr"), "format": "percent"},
                    {"label": "验证集 AUC", "value": selection.get("val_auc"), "format": "decimal"},
                    {"label": "测试集身份数", "value": summary.get("n_identities"), "format": "integer"},
                    {"label": "测试集本人探针", "value": summary.get("n_genuine_probes"), "format": "integer"},
                    {"label": "测试集冒名探针", "value": summary.get("n_intruder_probes"), "format": "integer"},
                    {"label": "特征维度", "value": summary.get("embedding_dim"), "format": "integer"},
                ],
            })

        c_caliber = caliber.get("c_1to1_genuine", {}) or {}
        a_caliber = caliber.get("a_baseline_1toN_top1_genuine", {}) or {}
        if c_caliber and a_caliber:
            sections.append({
                "title": "1:1 与 1:N 口径对照",
                "caption": (
                    "C 是 1:1 核验（只与声明身份的密文模板比一次）；成员 A 报告里的原方案真人分数取 "
                    "1:N 检索的 top-1。1:N 取最大会系统性抬高真人分数，因此选出更高阈值、得到更低 FAR。"
                    "两者是口径差异，不是实现差异。"
                ),
                "rows": [
                    {"label": "C（1:1）阈值", "value": c_caliber.get("threshold"), "format": "decimal"},
                    {"label": "C（1:1）测试集 FAR", "value": c_caliber.get("test_far"), "format": "percent"},
                    {"label": "C（1:1）测试集 FRR", "value": c_caliber.get("test_frr"), "format": "percent"},
                    {"label": "原方案（1:N top-1）阈值", "value": a_caliber.get("threshold"), "format": "decimal"},
                    {"label": "原方案（1:N top-1）测试集 FAR", "value": a_caliber.get("test_far"), "format": "percent"},
                    {"label": "原方案（1:N top-1）测试集 FRR", "value": a_caliber.get("test_frr"), "format": "percent"},
                ],
            })

        return _deep_safe({
            "id": "c",
            "member": "C",
            "title": "CKKS 密态相似度比对",
            "subtitle": "密码计算层 · 独立方案 C",
            "available": True,
            "dataset": meta.get("dataset", "synthetic-demo-embeddings"),
            "dataset_badge": (
                "合成向量 · TenSEAL-CKKS" if is_synthetic else "LFW 公开照片 · ArcFace · TenSEAL-CKKS"
            ),
            "is_synthetic": is_synthetic,
            "warning": str(meta.get("warning", "合成演示摘要")),
            "tag": "合成流程证据" if is_synthetic else "真实 CKKS 实测证据",
            "metrics": metrics,
            "sections": sections,
            "checks": self._checks(raw.get("checks")),
            "all_passed": bool(raw.get("all_passed", False)),
            "source": source,
            "note": "当前网页的实时密态比对使用合成演示向量，会单独声明实际后端；若 TenSEAL 不可用将明确标注为未加密模拟。",
        })

    def reports(self) -> dict[str, Any]:
        reports = [self._report_a(), self._report_b(), self._report_c()]
        return _deep_safe({
            "available": any(item.get("available") for item in reports),
            "generated_at": _utc_now(),
            "reports": reports,
            "note": "以下为项目已有离线证据的脱敏摘要，不是由浏览器临时训练或重跑的结果。",
        })
