"CPU 集成检查。选定的实验必须实际执行，用标准库环境时请改跑 run_tests.py。"
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    suite = unittest.TestSuite()
    for relative, pattern in (
        ("docs/chapter11/code/tests", "test_*.py"),
        ("docs/tests", "test_quickstarts.py"),
        ("docs/tests", "test_extra08_rlvr_control.py"),
        ("docs/tests", "test_learner_journey.py"),
    ):
        tests = unittest.TestLoader().discover(str(ROOT / relative), pattern=pattern)
        if not tests.countTestCases():
            sys.exit(f"No tests in {relative}/{pattern}")
        suite.addTests(tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.skipped:
        print("CPU 集成检查有跳过项，请核对第 5、11 章的依赖", file=sys.stderr)
    return int(not result.wasSuccessful() or bool(result.skipped))


if __name__ == "__main__":
    raise SystemExit(main())
