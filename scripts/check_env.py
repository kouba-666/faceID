"""打印当前环境依赖状态，方便三位成员核对解释器。"""

from __future__ import annotations

import importlib.util
import platform
import sys


def main() -> None:
    print("Python:", sys.version.replace("\n", " "))
    print("Platform:", platform.platform())
    print("Executable:", sys.executable)
    for package in ("numpy", "PIL", "pandas", "streamlit", "pytest", "tenseal"):
        available = importlib.util.find_spec(package) is not None
        print(f"{package:12s}: {'OK' if available else 'MISSING'}")


if __name__ == "__main__":
    main()

