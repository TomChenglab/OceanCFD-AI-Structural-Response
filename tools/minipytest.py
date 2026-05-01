from __future__ import annotations

import importlib.util
import inspect
import shutil
import sys
import tempfile
import traceback
from pathlib import Path


def _discover(paths: list[str]) -> list[Path]:
    if not paths:
        paths = ["tests"]
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.rglob("test_*.py")))
        elif path.is_file() and path.name.startswith("test_"):
            files.append(path)
    return files


def _load_module(path: Path):
    name = "minipytest_" + "_".join(path.with_suffix("").parts[-4:])
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_test(func, verbose: bool) -> tuple[bool, str | None]:
    temp_dirs: list[Path] = []
    kwargs = {}
    signature = inspect.signature(func)
    for name in signature.parameters:
        if name == "tmp_path":
            tmp = Path(tempfile.mkdtemp(prefix="minipytest_"))
            temp_dirs.append(tmp)
            kwargs[name] = tmp
        else:
            return False, f"unsupported fixture: {name}"
    try:
        func(**kwargs)
        return True, None
    except Exception:
        return False, traceback.format_exc()
    finally:
        for tmp in temp_dirs:
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    verbose = "-v" in argv or "--verbose" in argv
    paths = [arg for arg in argv if not arg.startswith("-")]
    root = Path.cwd()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    files = _discover(paths)
    passed = 0
    failed = 0
    print("minipytest compatibility runner")
    for file_path in files:
        module = _load_module(file_path)
        tests = [(name, obj) for name, obj in vars(module).items() if name.startswith("test_") and callable(obj)]
        for name, func in tests:
            ok, error = _run_test(func, verbose)
            label = f"{file_path.as_posix()}::{name}"
            if ok:
                passed += 1
                if verbose:
                    print(f"{label} PASSED")
            else:
                failed += 1
                print(f"{label} FAILED")
                if error:
                    print(error.rstrip())
    total = passed + failed
    if failed:
        print(f"FAILED: {failed} failed, {passed} passed, {total} collected")
        return 1
    print(f"PASSED: {passed} passed, {total} collected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
