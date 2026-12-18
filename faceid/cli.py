"""命令行入口：评测、打印摘要、启动演示界面。"""

from __future__ import annotations

import argparse
import subprocess
import sys

from .config import DEFAULT_EVALUATION_FILE
from .evaluation import evaluate_all, save_evaluation


def _cmd_evaluate(args: argparse.Namespace) -> int:
    result = evaluate_all()
    out = save_evaluation(result, args.output)
    print(f"已写入：{out}")
    print(f"数据：{result['metadata']['dataset']}（合成演示，仅验证框架）")
    print(f"阈值：{result['metadata']['threshold']}")
    for key, item in result["schemes"].items():
        te = item["task_effect"]
        fair = item["fairness"]
        cost = item["cost"]
        print(
            f"- {key:9s} | {item['label']}\n"
            f"    success={te['task_success_rate']:.3f} "
            f"FAR={te['far']:.3f} FRR={te['frr']:.3f} "
            f"fairness_gap={fair['frr_gap']:.3f} "
            f"latency={cost['avg_latency_ms']:.4f}ms "
            f"bytes={cost['template_bytes']}"
        )
    return 0


def _cmd_serve(_: argparse.Namespace) -> int:
    return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EXP5 T1 人脸门禁实验脚手架")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="运行统一评测并写出 JSON")
    p_eval.add_argument("--output", default=DEFAULT_EVALUATION_FILE)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_serve = sub.add_parser("serve", help="启动 Streamlit 演示界面")
    p_serve.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

