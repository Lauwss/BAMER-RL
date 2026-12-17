# -*- coding: utf-8 -*-
"""轻量测试运行器：无需 pytest，顺序执行 tests/test_*.py 内的 test_* 函数。"""
import glob
import importlib.util
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def main() -> int:
    ok = fail = 0
    for path in sorted(glob.glob(os.path.join("tests", "test_*.py"))):
        name = os.path.basename(path)[:-3]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for fn_name in sorted(dir(mod)):
            if not fn_name.startswith("test_"):
                continue
            fn = getattr(mod, fn_name)
            if not callable(fn):
                continue
            try:
                fn()
                ok += 1
            except Exception:
                fail += 1
                print(f"FAIL {path}::{fn_name}")
                traceback.print_exc()
    print(f"\npassed {ok}  failed {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
