"""Local JSON adapter for the existing faceID algorithms.

This module never re-implements recognition or cryptography.  It exposes the
project's synthetic demo pipeline to HTML/server.py without returning vectors,
raw photos, keys or any secret material to the browser.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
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

REAL_PROFILE_FILE = "HTML/.local/real_profiles.json"
REAL_UID_PREFIX = "real:"
REAL_THRESHOLDS = {
    "baseline": 0.28,
    "scheme_a": 0.23,
    "scheme_b": 0.22,
    "scheme_c": 0.22,
}
REAL_THRESHOLD = REAL_THRESHOLDS["scheme_b"]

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
    VerificationOutcome,
    evaluate_request_policy,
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
        self._real_signature: Any = None
        self._real_profiles: dict[str, dict[str, Any]] = {}
        self._real_a_engine: Any = None
        self._real_a_history: dict[str, list[dict[str, Any]]] = {}
        self._real_verifier: Any = None
        self._real_audit_log: Any = None
        self._real_workflow: Any = None
        self._real_pending_reviews: dict[str, Any] = {}
        self._real_gray_embeddings: dict[str, np.ndarray] = {}
        self._combined_states: dict[str, dict[str, Any]] = {}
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

    # ------------------------------------------------------- real photo library
    def _read_real_profiles(self) -> dict[str, dict[str, Any]]:
        raw = self._load_json(REAL_PROFILE_FILE)
        if not isinstance(raw, dict) or not isinstance(raw.get("profiles"), list):
            return {}
        profiles: dict[str, dict[str, Any]] = {}
        for item in raw["profiles"]:
            if not isinstance(item, dict):
                continue
            profile_id = str(item.get("id") or "").strip()
            name = str(item.get("name") or "未命名").strip() or "未命名"
            values = item.get("embedding")
            if not profile_id or not isinstance(values, list):
                continue
            try:
                embedding = normalize(np.asarray(values, dtype=np.float64))
            except (TypeError, ValueError):
                continue
            if embedding.size != EMBEDDING_DIM:
                continue
            uid = REAL_UID_PREFIX + profile_id
            profiles[uid] = {
                "uid": uid,
                "profile_id": profile_id,
                "name": name,
                "embedding": embedding,
                "samples": int(item.get("samples", 1) or 1),
                "liveness_level": str(item.get("liveness_level", "upload") or "upload"),
                "created_at": str(item.get("created_at", "") or ""),
                "updated_at": str(item.get("updated_at", "") or ""),
            }
        return profiles

    def _ensure_real_state(self) -> dict[str, dict[str, Any]]:
        profiles = self._read_real_profiles()
        signature = tuple(
            sorted(
                (
                    uid,
                    p["name"],
                    p["samples"],
                    p["liveness_level"],
                    p["updated_at"],
                    tuple(round(float(x), 6) for x in p["embedding"]),
                )
                for uid, p in profiles.items()
            )
        )
        if signature == self._real_signature and self._real_a_engine is not None:
            return profiles
        self._real_signature = signature
        self._real_profiles = profiles
        self._real_a_engine = CancelableTemplateEngine(
            template_dim=TEMPLATE_DIM,
            threshold=REAL_THRESHOLDS["scheme_a"],
            deterministic_key_seed=b"exp5-faceid-web-real-demo-v1",
        )
        self._real_a_history = {}
        for uid in sorted(profiles):
            record = self._real_a_engine.enroll(uid, profiles[uid]["embedding"])
            self._real_a_history[uid] = [{
                "version": int(record.key_version),
                "event": "真实照片库初始签发",
                "created_at": _utc_now(),
            }]
        gallery = {uid: p["embedding"] for uid, p in profiles.items()}
        self._real_verifier = GateVerifier(
            gallery,
            threshold=REAL_THRESHOLDS["scheme_b"],
            gray_zone_margin=GRAY_ZONE_MARGIN,
        )
        self._real_audit_log = AuditLog(salt=b"exp5-faceid-web-real-audit-v1")
        self._real_workflow = DoorAccessWorkflow(
            self._real_verifier,
            audit_log=self._real_audit_log,
            require_separate_consent=True,
        )
        self._real_pending_reviews = {}
        self._real_gray_embeddings = {}
        target = float(
            np.clip(REAL_THRESHOLDS["scheme_b"] - 0.5 * GRAY_ZONE_MARGIN, -1.0, 1.0)
        )
        for uid, p in profiles.items():
            template = normalize(p["embedding"])
            digest = hashlib.sha256(uid.encode("utf-8")).digest()
            rng = np.random.default_rng(DEMO_SEED + int.from_bytes(digest[:4], "little"))
            orthogonal = rng.normal(size=template.size)
            orthogonal = orthogonal - np.dot(orthogonal, template) * template
            orthogonal = normalize(orthogonal)
            other_weight = float(np.sqrt(max(0.0, 1.0 - target * target)))
            self._real_gray_embeddings[uid] = normalize(
                target * template + other_weight * orthogonal
            )
        return profiles

    def _is_real_uid(self, uid: str) -> bool:
        return isinstance(uid, str) and uid.startswith(REAL_UID_PREFIX)

    def _gallery_embedding(self, uid: str) -> np.ndarray:
        if self._is_real_uid(uid):
            profiles = self._ensure_real_state()
            if uid not in profiles:
                raise RequestError("真实照片库中不存在该身份，可能已被删除", 404)
            return profiles[uid]["embedding"]
        if uid not in self.dataset.gallery:
            raise RequestError("声明身份未注册或不在演示数据中", 404)
        return self.dataset.gallery[uid]

    def _real_profile_public(self) -> list[dict[str, Any]]:
        profiles = self._ensure_real_state()
        return [
            {
                "uid": uid,
                "profile_id": p["profile_id"],
                "name": p["name"],
                "label": f"{p['name']} · 真实照片库",
                "samples": int(p["samples"]),
                "liveness_level": p["liveness_level"],
            }
            for uid, p in sorted(profiles.items(), key=lambda kv: (kv[1]["name"], kv[0]))
        ]

    def _real_samples(self) -> list[dict[str, Any]]:
        profiles = self._ensure_real_state()
        ordered = sorted(profiles.items(), key=lambda kv: (kv[1]["name"], kv[0]))
        rows: list[dict[str, Any]] = []
        for uid, p in ordered:
            pid = p["profile_id"]
            name = p["name"]
            rows.append({
                "id": f"real-self:{pid}",
                "user": uid,
                "for_user": uid,
                "condition": "real_registered",
                "label": f"{name} · 已注册真实特征",
                "condition_label": "真实注册特征（模板回放）",
                "is_intruder": False,
                "description": "来自真实照片识别库的已注册 ArcFace 特征；用于演示模板生命周期，不是独立新照片验证",
                "data_source": "real_photo_library",
            })
            for source_uid, src in ordered:
                if source_uid == uid:
                    continue
                rows.append({
                    "id": f"real-cross:{pid}:{src['profile_id']}",
                    "user": uid,
                    "for_user": uid,
                    "condition": "cross_real",
                    "label": f"{src['name']} · 其他真实身份",
                    "condition_label": "其他真实身份（跨身份核验）",
                    "is_intruder": True,
                    "description": "来源为真实照片库中另一份已注册特征，用于验证 1:1 核验拒绝其他身份",
                    "data_source": "real_photo_library",
                })
            rows.append({
                "id": "gray",
                "user": uid,
                "for_user": uid,
                "condition": "gray_zone",
                "label": f"{name} · 灰区复核样本",
                "condition_label": CONDITION_LABELS["gray_zone"],
                "is_intruder": False,
                "description": "按真实特征校验阈值构造的灰区样本，必须转人工复核",
                "data_source": "real_photo_library",
            })
        return rows

    # ---------------------------------------------------------------- helpers
    @property
    def _registered_ids(self) -> tuple[str, ...]:
        return self.dataset.identity_ids

    def _registered_uid(self, raw: Any) -> str:
        if not isinstance(raw, str) or not raw.strip():
            raise RequestError("请选择有效的声明身份")
        uid = raw.strip()
        if self._is_real_uid(uid):
            profiles = self._ensure_real_state()
            if uid not in profiles:
                raise RequestError("该真实照片库身份不存在或已被删除")
            return uid
        if uid not in self.dataset.gallery:
            raise RequestError("声明身份未注册或不在演示数据中")
        return uid

    def _sample(self, uid: str, sid: Any, *, mode: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not isinstance(sid, str) or not sid.strip() or len(sid) > 96:
            raise RequestError("请选择有效的探测样本")
        sid = sid.strip()
        if self._is_real_uid(uid):
            profiles = self._ensure_real_state()
            if uid not in profiles:
                raise RequestError("该真实照片库身份不存在或已被删除")
            profile = profiles[uid]
            if sid == "gray":
                if mode != "face":
                    raise RequestError("灰区复核样本仅用于方案 B 的人脸核验")
                meta = next(
                    (dict(row) for row in self._real_samples() if row["user"] == uid and row["id"] == "gray"),
                    None,
                )
                if meta is None or uid not in self._real_gray_embeddings:
                    raise RequestError("真实照片库灰区样本不可用")
                return self._real_gray_embeddings[uid], meta
            if sid.startswith("real-self:"):
                profile_id = sid.split(":", 1)[1]
                if profile_id != profile["profile_id"]:
                    raise RequestError("真实样本与所选身份不匹配")
                meta = next(
                    (dict(row) for row in self._real_samples() if row["user"] == uid and row["id"] == sid),
                    None,
                )
                if meta is None:
                    raise RequestError("真实照片库样本不存在")
                return profile["embedding"], meta
            if sid.startswith("real-cross:"):
                parts = sid.split(":", 2)
                if len(parts) != 3:
                    raise RequestError("真实跨身份样本格式无效")
                _, claimed_pid, source_pid = parts
                if claimed_pid != profile["profile_id"] or source_pid == claimed_pid:
                    raise RequestError("真实跨身份样本与所选身份不匹配")
                source = next(
                    (item for item in profiles.values() if item["profile_id"] == source_pid),
                    None,
                )
                if source is None:
                    raise RequestError("真实跨身份样本来源不存在或已被删除")
                meta = next(
                    (dict(row) for row in self._real_samples() if row["user"] == uid and row["id"] == sid),
                    None,
                )
                if meta is None:
                    raise RequestError("真实跨身份样本不存在")
                return source["embedding"], meta
            raise RequestError("真实照片库身份只能选择对应真实特征样本")
        if sid == "gray":
            if mode != "face":
                raise RequestError("灰区复核样本仅用于方案 B 的人脸核验")
            if uid not in self.dataset.gallery:
                raise RequestError("灰区样本必须绑定已注册身份")
            meta = dict(self._sample_meta[f"gray:{uid}"])
            return self._gray_embeddings[uid], meta
        if sid.startswith("real-"):
            raise RequestError("真实照片库样本必须搭配真实照片库身份")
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

    def _evaluation_payload(self) -> tuple[str, dict[str, Any]] | None:
        """优先读取真实 LFW 统一评测；旧合成快照仅作回退。"""
        for relative in ("results/lfw_evaluation.json", "results/evaluation.json"):
            raw = self._load_json(relative)
            if isinstance(raw, dict) and isinstance(raw.get("schemes"), dict):
                return relative, _deep_safe(raw)
        return None

    def _evaluation(self) -> dict[str, Any] | None:
        payload = self._evaluation_payload()
        return payload[1] if payload is not None else None

    def _public_samples(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for probe in self.dataset.probes:
            result.append(dict(self._sample_meta[probe.sample_id]))
        for probe in self.dataset.intruder_probes:
            result.append(dict(self._sample_meta[probe.sample_id]))
        for uid in self.dataset.identity_ids:
            result.append(dict(self._sample_meta[f"gray:{uid}"]))
        result.extend(self._real_samples())
        return result

    # ------------------------------------------------------------------- GET
    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if path == "/api/health":
                return self.health()
            if path == "/api/overview":
                return self.overview()
            if path == "/api/evaluation":
                payload = self._evaluation_payload()
                if payload is None:
                    raise RequestError("尚未找到 results/lfw_evaluation.json 或 results/evaluation.json", 404)
                source, data = payload
                return {"available": True, "source": source, "data": data}
            if path == "/api/reports":
                return self.reports()
            if path == "/api/combined/status":
                return self._combined_status(params.get("user_id"))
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
            if path == "/api/combined/verify":
                return self._combined_verify(body)
            if path == "/api/combined/revoke":
                return self._combined_revoke(body)
            if path == "/api/combined/reissue":
                return self._combined_reissue(body)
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
        real_profiles = self._real_profile_public()
        real_count = len(real_profiles)
        synthetic_count = len(self.dataset.identity_ids)
        real_cross_count = real_count * max(0, real_count - 1)
        evaluation_payload = self._evaluation_payload()
        return _deep_safe({
            "project": PROJECT_TITLE,
            "subtitle": PROJECT_SUBTITLE,
            "service_kind": "本地 Python API",
            "synthetic": True,
            "dataset": "synthetic-demo-embeddings + HTML/.local/real_profiles.json",
            "dataset_label": "合成演示 + 真实照片库" if real_count else "合成演示 Embedding",
            "warning": (
                "实时交互同时包含合成演示身份与真实照片识别库已注册特征；综合评测页与实验报告使用 LFW 真实测量结果。"
                if real_count
                else "合成演示数据仅用于验证框架和指标口径，不可作为正式实验结论。"
            ),
            "identities": list(self.dataset.identity_ids),
            "intruder_identities": sorted(self._intruder_ids),
            "real_profiles": real_profiles,
            "real_library": {
                "available": bool(real_count),
                "count": real_count,
                "source": REAL_PROFILE_FILE,
                "note": "来自“真实照片识别”页面已注册的 ArcFace 特征；仅返回昵称与身份 ID，不返回原图或向量。",
            },
            "samples": samples,
            "counts": {
                "identities": synthetic_count + real_count,
                "synthetic_identities": synthetic_count,
                "real_profiles": real_count,
                "genuine_probes": len(self.dataset.probes) + real_count,
                "intruder_probes": len(self.dataset.intruder_probes) + real_cross_count,
                "gray_probes": synthetic_count + real_count,
                "total_samples": len(samples),
                "by_condition": condition_counts,
            },
            "config": {
                "threshold": self.threshold,
                "real_thresholds": dict(REAL_THRESHOLDS),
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
                "note": "实时交互支持合成演示身份与真实照片识别库身份（A/B/C 均可用真实库）；综合评测页优先读取 LFW 真实测量（results/lfw_evaluation.json），历史 LFW 成员证据见实验报告。",
            },
            "evaluation": evaluation_payload[1] if evaluation_payload is not None else None,
            "source": {
                "evaluation": evaluation_payload[0] if evaluation_payload is not None else "results/lfw_evaluation.json",
                "samples": "faceid.demo_data.build_demo_dataset + HTML/.local/real_profiles.json",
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

    # ----------------------------------------------------------- combined mode
    def _combined_state_for_uid(self, uid: str) -> tuple[str, dict[str, Any]]:
        source = "real" if self._is_real_uid(uid) else "synthetic"
        return source, self._ensure_combined_state(source)

    def _ensure_combined_state(self, source: str) -> dict[str, Any]:
        if source == "real":
            profiles = self._ensure_real_state()
            signature = self._real_signature
            gallery = {uid: p["embedding"] for uid, p in profiles.items()}
            threshold = REAL_THRESHOLDS["scheme_a"]
            key_seed = b"exp5-faceid-web-combo-real-v1"
            audit_salt = b"exp5-faceid-web-combo-real-audit-v1"
        else:
            signature = ("synthetic", tuple(self.dataset.identity_ids))
            gallery = {uid: self.dataset.gallery[uid] for uid in self.dataset.identity_ids}
            threshold = self.threshold
            key_seed = b"exp5-faceid-web-combo-synth-v1"
            audit_salt = b"exp5-faceid-web-combo-synth-audit-v1"
        state = self._combined_states.get(source)
        if state is not None and state["signature"] == signature and state["threshold"] == threshold:
            return state
        engine = CancelableTemplateEngine(
            template_dim=TEMPLATE_DIM,
            threshold=threshold,
            deterministic_key_seed=key_seed,
        )
        history: dict[str, list[dict[str, Any]]] = {}
        for uid in sorted(gallery):
            record = engine.enroll(uid, gallery[uid])
            history[uid] = [{
                "version": int(record.key_version),
                "event": "组合方案初始签发",
                "created_at": _utc_now(),
            }]
        state = {
            "source": source,
            "signature": signature,
            "gallery": gallery,
            "threshold": float(threshold),
            "gray_zone_margin": GRAY_ZONE_MARGIN,
            "engine": engine,
            "history": history,
            "audit_log": AuditLog(salt=audit_salt),
        }
        self._combined_states[source] = state
        return state

    def _combined_gray_query(self, uid: str, state: dict[str, Any]) -> np.ndarray:
        cache = state.setdefault("gray_embeddings", {})
        if uid in cache:
            return cache[uid]
        engine = state["engine"]
        record = engine.templates[uid]
        key = engine.vault.get(uid, record.key_version)
        raw_gallery = state["gallery"][uid]
        matrix = engine._projection(uid, record.key_version, key, raw_gallery.size)
        target = float(np.clip(
            state["threshold"] - 0.5 * state["gray_zone_margin"], -1.0, 1.0
        ))
        unit = normalize(record.vector)
        digest = hashlib.sha256(uid.encode("utf-8")).digest()
        rng = np.random.default_rng(DEMO_SEED + int.from_bytes(digest[:4], "little"))
        orthogonal = rng.normal(size=unit.size)
        orthogonal = orthogonal - np.dot(orthogonal, unit) * unit
        orthogonal = normalize(orthogonal)
        other_weight = float(np.sqrt(max(0.0, 1.0 - target * target)))
        target_projected = normalize(target * unit + other_weight * orthogonal)
        raw_query = normalize(np.linalg.pinv(matrix) @ target_projected)
        cache[uid] = raw_query
        return raw_query

    def _combined_audit_payload(self, state: dict[str, Any]) -> dict[str, Any]:
        events = state["audit_log"].to_list()
        return {
            "events": _deep_safe(list(reversed(events[-10:]))),
            "audit_summary": state["audit_log"].summary(),
        }

    def _combined_status_payload(self, uid: str, source: str, state: dict[str, Any]) -> dict[str, Any]:
        engine = state["engine"]
        active = uid in engine.templates
        version = engine.vault.current_version(uid)
        archived = engine.archived_template_count(uid)
        record = engine.templates.get(uid)
        template_bytes = int(record.vector.nbytes) if record is not None else 0
        matcher_info: dict[str, Any] = {"initialized": self.matcher is not None}
        if self.matcher is not None:
            matcher_info.update({
                "backend": str(getattr(self.matcher, "name", "unknown")),
                "is_secure": bool(getattr(self.matcher, "is_secure", False)),
            })
        return _deep_safe({
            "user_id": uid,
            "data_source": "real_photo_library" if source == "real" else "synthetic_demo",
            "source_label": "真实照片库（ArcFace 特征）" if source == "real" else "合成演示身份",
            "active": active,
            "version": int(version) if version is not None else None,
            "archived": archived,
            "history": deepcopy(state["history"].get(uid, [])),
            "threshold": float(state["threshold"]),
            "gray_zone_margin": float(state["gray_zone_margin"]),
            "gray_zone_lower_bound": float(state["threshold"] - state["gray_zone_margin"]),
            "a": {
                "active": active,
                "version": int(version) if version is not None else None,
                "template_dim": TEMPLATE_DIM,
                "template_bytes": template_bytes,
                "key_bytes": 32 if version is not None else 0,
            },
            "b": {
                "declared_identity": uid,
                "comparison_scope": "1:1",
                "candidate_count": 1,
                "alternative_channels": ["card", "manual"],
            },
            "c": matcher_info,
            "history_note": (
                "组合方案：B 声明身份与 1:1 约束 → A 可撤销 256 维模板 → C CKKS 密态比对；A 撤销/重签会联动阻断或恢复 B/C。"
            ),
            "message": (
                "组合链路就绪：B 1:1 → A 256 维模板 → C 密态比对"
                if active
                else "方案 A 密钥已销毁；组合模式联动阻断 B/C 的人脸核验，可重新签发或走替代通道"
            ),
            **self._combined_audit_payload(state),
        })

    def _combined_status(self, raw_uid: Any) -> dict[str, Any]:
        uid = self._registered_uid(raw_uid)
        source, state = self._combined_state_for_uid(uid)
        if uid not in state["gallery"]:
            raise RequestError("组合方案中不存在该身份", 404)
        return self._combined_status_payload(uid, source, state)

    def _combined_verify(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        method = _str_field(body, "method")
        if method not in {"face", "card", "manual"}:
            raise RequestError("method 必须是 face、card 或 manual")
        source, state = self._combined_state_for_uid(uid)
        engine = state["engine"]
        sample_id: str | None = None
        sample_meta: dict[str, Any] | None = None
        query_embedding: np.ndarray | None = None
        if method == "face":
            sample_id = _str_field(body, "sample_id")
            query_embedding, sample_meta = self._sample(uid, sample_id, mode="face")
            if sample_id == "gray" and uid in engine.templates:
                query_embedding = self._combined_gray_query(uid, state)
            consent = _bool_field(body, "consent")
            notice = _bool_field(body, "notice")
            request = AccessRequest(
                claimed_user_id=uid,
                query_embedding=query_embedding,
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
        policy = evaluate_request_policy(request, require_separate_consent=True)
        artifact = None
        if policy.route == "face":
            if uid not in engine.templates:
                outcome = VerificationOutcome(
                    claimed_user_id=uid,
                    score=None,
                    granted=False,
                    route="identity_revoked",
                    reason="方案 A 的密钥已销毁；组合方案联动阻断 B/C 的人脸核验。",
                    purpose=policy.purpose,
                    uses_biometrics=False,
                    required_steps=1,
                    decision_code="IDENTITY_REVOKED",
                    confidence_band="not_scored",
                    next_action="reissue_template_or_use_alternative",
                    comparison_scope="1:1",
                    candidate_count=0,
                )
            else:
                record = engine.templates[uid]
                key = engine.vault.get(uid, record.key_version)
                projected_query = engine.transform(
                    query_embedding, uid, key, record.key_version
                )
                if self.matcher is None:
                    self.matcher = get_matcher()
                artifact = self.matcher.compare(record.vector, projected_query)
                score = float(artifact.score)
                threshold = float(state["threshold"])
                lower = threshold - float(state["gray_zone_margin"])
                if score >= threshold:
                    route = "face"
                    granted = True
                    reason = "组合核验通过：B 声明 1:1 → A 256 维模板 → C 密态比对"
                    decision_code = "COMBO_FACE_ACCEPTED"
                    confidence = "high"
                    next_action = "open_gate"
                elif score >= lower:
                    route = "manual_review"
                    granted = False
                    reason = "组合核验分数落在灰区：不自动放行，转人工/替代通道复核"
                    decision_code = "COMBO_GRAY_ZONE_REVIEW"
                    confidence = "gray"
                    next_action = "use_alternative_or_manual_review"
                else:
                    route = "face_denied"
                    granted = False
                    reason = "组合核验相似度不足，拒绝通行"
                    decision_code = "COMBO_FACE_REJECTED"
                    confidence = "low"
                    next_action = "try_alternative_or_contact_staff"
                outcome = VerificationOutcome(
                    claimed_user_id=uid,
                    score=score,
                    granted=granted,
                    route=route,
                    reason=reason,
                    purpose=policy.purpose,
                    uses_biometrics=True,
                    required_steps=1,
                    decision_code=decision_code,
                    confidence_band=confidence,
                    next_action=next_action,
                    comparison_scope="1:1",
                    candidate_count=1,
                )
        else:
            next_action = (
                "open_gate"
                if policy.route == "card_or_manual"
                else "contact_staff_or_correct_request"
            )
            outcome = VerificationOutcome(
                claimed_user_id=uid,
                score=None,
                granted=bool(policy.allowed),
                route=policy.route,
                reason=policy.reason,
                purpose=policy.purpose,
                uses_biometrics=bool(policy.uses_biometrics),
                required_steps=int(policy.required_steps),
                decision_code=policy.decision_code,
                confidence_band="not_scored",
                next_action=next_action,
                comparison_scope="1:1",
                candidate_count=0,
            )
        event = state["audit_log"].record_outcome(uid, outcome)
        status = self._combined_status_payload(uid, source, state)
        c_payload: dict[str, Any] | None = None
        if artifact is not None:
            secure = bool(artifact.is_secure)
            c_payload = {
                "used": True,
                "backend": str(artifact.backend),
                "is_secure": secure,
                "score": _finite(artifact.score),
                "server_ms": _finite(artifact.server_ms),
                "total_ms": _finite(artifact.total_ms),
                "encrypt_ms": _finite(artifact.encrypt_ms),
                "decrypt_ms": _finite(artifact.decrypt_ms),
                "template_ciphertext_bytes": int(artifact.template_ciphertext_bytes),
                "query_ciphertext_bytes": int(artifact.query_ciphertext_bytes),
                "score_ciphertext_bytes": int(artifact.score_ciphertext_bytes),
                "server_has_secret_key": artifact.server_has_secret_key,
                "server_can_decrypt": artifact.server_can_decrypt,
                "template_reused": bool(artifact.template_reused),
                "boundary_verified": (
                    artifact.server_has_secret_key is False
                    and artifact.server_can_decrypt is False
                    if secure
                    else None
                ),
                "preview_hex": artifact.preview_bytes.hex() if secure else None,
                "note": str(artifact.note),
            }
        status.update({
            "sample_id": sample_id,
            "method": method,
            "sample_condition": None if sample_meta is None else sample_meta["condition"],
            "condition_label": None if sample_meta is None else sample_meta["condition_label"],
            "is_intruder": None if sample_meta is None else bool(sample_meta["is_intruder"]),
            "granted": bool(outcome.granted),
            "accepted": bool(outcome.granted),
            "score": None if outcome.score is None else _finite(outcome.score),
            "route": outcome.route,
            "reason": outcome.reason,
            "decision_code": outcome.decision_code,
            "confidence_band": outcome.confidence_band,
            "next_action": outcome.next_action,
            "uses_biometrics": bool(outcome.uses_biometrics),
            "required_steps": int(outcome.required_steps),
            "comparison_scope": outcome.comparison_scope,
            "candidate_count": int(outcome.candidate_count),
            "event_id": event.event_id,
            "c_result": c_payload,
        })
        return _deep_safe(status)

    def _combined_revoke(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        source, state = self._combined_state_for_uid(uid)
        engine = state["engine"]
        if not engine.revoke(uid):
            raise RequestError("该身份在组合方案中没有活动模板，不能重复撤销", 409)
        state["history"].setdefault(uid, []).append({
            "version": None,
            "event": "撤销密钥（联动 B/C 阻断）",
            "created_at": _utc_now(),
        })
        return self._combined_status_payload(uid, source, state)

    def _combined_reissue(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        source, state = self._combined_state_for_uid(uid)
        engine = state["engine"]
        if uid in engine.templates:
            raise RequestError("该身份在组合方案中已有活动模板，请先撤销再重新签发", 409)
        record = engine.reissue(uid, state["gallery"][uid])
        state["history"].setdefault(uid, []).append({
            "version": int(record.key_version),
            "event": "重新签发（B/C 下次核验使用新模板）",
            "created_at": _utc_now(),
        })
        return self._combined_status_payload(uid, source, state)

    # -------------------------------------------------------------- scheme A
    def _scheme_a_context(self, uid: str) -> tuple[Any, dict[str, list[dict[str, Any]]], float, bool]:
        is_real = self._is_real_uid(uid)
        if is_real:
            profiles = self._ensure_real_state()
            if uid not in profiles:
                raise RequestError("真实照片库中不存在该身份", 404)
            return self._real_a_engine, self._real_a_history, REAL_THRESHOLDS["scheme_a"], True
        return self.engine, self._a_history, self.threshold, False

    def _scheme_a_payload(self, uid: str, sid: str) -> dict[str, Any]:
        embedding, meta = self._sample(uid, sid, mode="scheme")
        engine, history_map, threshold, is_real = self._scheme_a_context(uid)
        active = uid in engine.templates
        verification = engine.verify(uid, embedding)
        version = engine.vault.current_version(uid)
        archived = engine.archived_template_count(uid)
        template_bytes = int(engine.templates[uid].vector.nbytes) if active else 0
        history = deepcopy(history_map.get(uid, []))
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
            "threshold": threshold,
            "data_source": "real_photo_library" if is_real else "synthetic_demo",
            "source_label": "真实照片库（ArcFace 特征）" if is_real else "合成演示身份",
            "message": message,
            "scope_note": (
                "真实照片库模式：使用真实照片识别页已注册的 ArcFace 特征；撤销与重新签发仅作用于网页内存状态，不修改 real_profiles.json。"
                if is_real
                else "撤销与重新签发仅作用于方案 A 的内存状态；重启服务后恢复初始模板。"
            ),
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
        engine, _, _, _ = self._scheme_a_context(uid)
        if not engine.revoke(uid):
            raise RequestError("该身份当前没有活动模板，不能重复撤销", 409)
        return self._scheme_a_payload(uid, sid)

    def _scheme_a_reissue(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        sid = _str_field(body, "sample_id")
        self._sample(uid, sid, mode="scheme")
        engine, history_map, _, is_real = self._scheme_a_context(uid)
        if uid in engine.templates:
            raise RequestError("该身份已有活动模板，请先撤销旧模板再重新签发", 409)
        gallery_embedding = self._gallery_embedding(uid)
        record = engine.reissue(uid, gallery_embedding)
        history_map.setdefault(uid, []).append({
            "version": int(record.key_version),
            "event": "真实照片库重新签发" if is_real else "重新签发",
            "created_at": _utc_now(),
        })
        return self._scheme_a_payload(uid, sid)

    # -------------------------------------------------------------- scheme B
    def _audit_events(self, limit: int = 12, audit_log: Any = None) -> list[dict[str, Any]]:
        log = audit_log if audit_log is not None else self.audit_log
        events = log.to_list()
        return _deep_safe(list(reversed(events[-limit:])))

    @staticmethod
    def _merge_audit_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
        total = granted = denied = biometric = non_biometric = 0
        routes: dict[str, int] = {}
        for summary in summaries:
            total += int(summary.get("total_events", 0))
            granted += int(summary.get("granted_events", 0))
            denied += int(summary.get("denied_events", 0))
            biometric += int(summary.get("biometric_events", 0))
            non_biometric += int(summary.get("non_biometric_events", 0))
            for route, count in (summary.get("route_counts", {}) or {}).items():
                routes[route] = routes.get(route, 0) + int(count)
        return {
            "total_events": total,
            "granted_events": granted,
            "denied_events": denied,
            "biometric_events": biometric,
            "non_biometric_events": non_biometric,
            "route_counts": dict(sorted(routes.items())),
        }

    def _scheme_b_status(self) -> dict[str, Any]:
        self._ensure_real_state()
        events = self.audit_log.to_list() + self._real_audit_log.to_list()
        events.sort(key=lambda item: (item.created_at_utc, item.event_id), reverse=True)
        summary = self._merge_audit_summaries([
            self.audit_log.summary(),
            self._real_audit_log.summary(),
        ])
        return _deep_safe({
            "threshold": self.threshold,
            "real_threshold": REAL_THRESHOLDS["scheme_b"],
            "gray_zone_margin": GRAY_ZONE_MARGIN,
            "gray_zone_lower_bound": self.verifier.gray_zone_lower_bound,
            "real_gray_zone_lower_bound": self._real_verifier.gray_zone_lower_bound,
            "scope": self.verifier.scope_summary(),
            "real_scope": self._real_verifier.scope_summary(),
            "audit_summary": summary,
            "real_audit_summary": self._real_audit_log.summary(),
            "events": _deep_safe(events[:12]),
            "require_separate_consent": True,
            "pending_reviews": len(self._pending_reviews) + len(self._real_pending_reviews),
            "note": "每个请求只与声明身份本人的一个模板比较；真实照片库身份使用 ArcFace 特征与真实阈值，替代通道不采集人脸。",
        })

    def _serialize_b_response(
        self,
        result: Any,
        uid: str,
        *,
        threshold: float | None = None,
        audit_log: Any = None,
        verifier: Any = None,
        pending: dict[str, Any] | None = None,
        data_source: str = "synthetic_demo",
    ) -> dict[str, Any]:
        outcome = result.outcome
        log = audit_log if audit_log is not None else self.audit_log
        active_verifier = verifier if verifier is not None else self.verifier
        active_pending = self._pending_reviews if pending is None else pending
        event_id = outcome.audit_event_id or result.audit_event_id
        if event_id is None and log.last() is not None:
            event_id = log.last().event_id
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
            "events": self._audit_events(audit_log=log),
            "audit_summary": log.summary(),
            "threshold": self.threshold if threshold is None else threshold,
            "gray_zone_lower_bound": active_verifier.gray_zone_lower_bound,
            "can_review": outcome.route == "manual_review" and event_id in active_pending,
            "data_source": data_source,
            "source_label": "真实照片库（ArcFace 特征）" if data_source == "real_photo_library" else "合成演示身份",
        }
        return _deep_safe(payload)

    def _scheme_b_verify(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        is_real = self._is_real_uid(uid)
        if is_real:
            profiles = self._ensure_real_state()
            if uid not in profiles:
                raise RequestError("真实照片库中不存在该身份", 404)
            verifier = self._real_verifier
            workflow = self._real_workflow
            audit_log = self._real_audit_log
            pending = self._real_pending_reviews
            threshold = REAL_THRESHOLDS["scheme_b"]
            data_source = "real_photo_library"
        else:
            verifier = self.verifier
            workflow = self.workflow
            audit_log = self.audit_log
            pending = self._pending_reviews
            threshold = self.threshold
            data_source = "synthetic_demo"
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
        result = workflow.process(request)
        if result.outcome.route == "manual_review":
            event_id = result.outcome.audit_event_id or result.audit_event_id
            if event_id:
                pending[event_id] = result
        return self._serialize_b_response(
            result,
            uid,
            threshold=threshold,
            audit_log=audit_log,
            verifier=verifier,
            pending=pending,
            data_source=data_source,
        )

    def _scheme_b_review(self, body: dict[str, Any]) -> dict[str, Any]:
        event_id = _str_field(body, "event_id")
        valid = _bool_field(body, "valid")
        if event_id in self._pending_reviews:
            stored = self._pending_reviews[event_id]
            workflow = self.workflow
            pending = self._pending_reviews
            audit_log = self.audit_log
            verifier = self.verifier
            threshold = self.threshold
            data_source = "synthetic_demo"
        elif event_id in self._real_pending_reviews:
            stored = self._real_pending_reviews[event_id]
            workflow = self._real_workflow
            pending = self._real_pending_reviews
            audit_log = self._real_audit_log
            verifier = self._real_verifier
            threshold = REAL_THRESHOLDS["scheme_b"]
            data_source = "real_photo_library"
        else:
            raise RequestError("该灰区事件不存在、已复核或已过期，不能重复处理", 409)
        decision = workflow.resolve_gray_zone(
            stored, method="manual", credential_valid=valid
        )
        del pending[event_id]
        return self._serialize_b_response(
            decision,
            stored.outcome.claimed_user_id,
            threshold=threshold,
            audit_log=audit_log,
            verifier=verifier,
            pending=pending,
            data_source=data_source,
        )

    # -------------------------------------------------------------- scheme C
    def _scheme_c_compare(self, body: dict[str, Any]) -> dict[str, Any]:
        uid = self._registered_uid(body.get("user_id"))
        sid = _str_field(body, "sample_id")
        embedding, meta = self._sample(uid, sid, mode="scheme")
        is_real = self._is_real_uid(uid)
        threshold = REAL_THRESHOLDS["scheme_c"] if is_real else self.threshold
        template_embedding = self._gallery_embedding(uid)
        if self.matcher is None:
            self.matcher = get_matcher()
        artifact = self.matcher.compare(template_embedding, embedding)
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
            "accepted": float(artifact.score) >= threshold,
            "threshold": threshold,
            "data_source": "real_photo_library" if is_real else "synthetic_demo",
            "source_label": "真实照片库（ArcFace 特征）" if is_real else "合成演示身份",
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
        is_synthetic = bool(meta.get("is_synthetic", True))
        return _deep_safe({
            "id": "b",
            "member": "B",
            "title": "声明式 1:1 核验 + 同等替代通道",
            "subtitle": "流程与合规层 · 独立方案 B",
            "available": True,
            "dataset": meta.get("dataset", "synthetic-demo-embeddings"),
            "dataset_badge": "合成演示 · 流程验证" if is_synthetic else "LFW 公开照片 · ArcFace · 真实测量",
            "is_synthetic": is_synthetic,
            "warning": str(meta.get("warning", "合成演示摘要" if is_synthetic else "LFW 真实测量摘要")),
            "tag": "合成流程证据" if is_synthetic else "真实 LFW 实测证据",
            "metrics": metrics,
            "sections": sections,
            "checks": self._checks(raw.get("checks")),
            "all_passed": bool(raw.get("all_passed", False)),
            "source": source,
            "note": (
                "该报告验证 1:1 流程与治理控制，不能代替正式人群公平性实验。"
                if is_synthetic
                else "真实 LFW 公开照片测量：与 A 同划分、同 ArcFace 特征，阈值在验证集选定后冻结；合成交互页与正式证据分开标注。"
            ),
        })

    @staticmethod
    def _mean(stats: Any) -> Any:
        return stats.get("mean") if isinstance(stats, dict) else None

    def _report_c(self) -> dict[str, Any]:
        source = "faceid/member_c/evidence/demo_results.json"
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
                "title": "历史真实密态场景",
                "caption": "当时使用 TenSEAL-CKKS；仅作归档，不代表当前浏览器请求的后端",
                "rows": [
                    {"label": "历史后端", "value": meta.get("backend"), "format": "text"},
                    {"label": "本人样本明文分数", "value": genuine.get("plaintext_score"), "format": "decimal"},
                    {"label": "本人样本密文分数", "value": genuine.get("ciphertext_score"), "format": "decimal"},
                    {"label": "本人查询决策", "value": genuine.get("decision"), "format": "decision"},
                    {"label": "本人查询服务端耗时", "value": genuine.get("server_ms"), "format": "ms"},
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
        is_synthetic = bool(meta.get("is_synthetic", True))
        return _deep_safe({
            "id": "c",
            "member": "C",
            "title": "CKKS 密态相似度比对",
            "subtitle": "密码计算层 · 独立方案 C",
            "available": True,
            "dataset": meta.get("dataset", "synthetic-demo-embeddings"),
            "dataset_badge": "合成向量 · TenSEAL-CKKS" if is_synthetic else "LFW 公开照片 · TenSEAL-CKKS",
            "is_synthetic": is_synthetic,
            "warning": str(meta.get("warning", "合成演示摘要" if is_synthetic else "LFW 真实测量摘要")),
            "tag": "真实 CKKS 历史证据" if is_synthetic else "真实 LFW + CKKS 实测证据",
            "metrics": metrics,
            "sections": sections,
            "checks": self._checks(raw.get("checks")),
            "all_passed": bool(raw.get("all_passed", False)),
            "source": source,
            "note": (
                "当前网页的实时密态比对会单独声明实际后端；若 TenSEAL 不可用将明确标注为未加密模拟。"
                if is_synthetic
                else "真实 LFW 公开照片 + TenSEAL-CKKS；阈值在验证集选定后冻结。合成交互页与正式证据分开标注。"
            ),
        })

    def reports(self) -> dict[str, Any]:
        reports = [self._report_a(), self._report_b(), self._report_c()]
        return _deep_safe({
            "available": any(item.get("available") for item in reports),
            "generated_at": _utc_now(),
            "reports": reports,
            "note": "以下为项目已有离线证据的脱敏摘要，不是由浏览器临时训练或重跑的结果。",
        })
