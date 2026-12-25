"""Evidence for the accepted-risk list (.pip-audit-ignore): litellm EXC-001, pillow EXC-002.

Every accepted advisory targets the LiteLLM Proxy HTTP server. The acceptance holds
only while that module is never loaded by the code paths this project runs. Some
``litellm.proxy.*`` helpers *are* imported by the SDK (LOG-038); the server is not.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess  # nosec B404 - fixed argv, no shell, test-only
import sys
from pathlib import Path

import PIL

from ccp.config import REPO_ROOT

SERVER = "litellm.proxy.proxy_server"
ENTRY_POINTS = (
    "ccp.router",
    "ccp.dry_run",
    "tau2.utils.llm_utils",
    "tau2.runner.batch",
    "ccp.tracking",
    "ccp.tracing",
    "mlflow.genai",
)


def test_proxy_server_never_imported_by_project_entry_points() -> None:
    """Fresh interpreter: other tests cannot pre-load or mask the module."""
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in ENTRY_POINTS)
        + f"print({SERVER!r} in sys.modules)\n"
    )
    out = subprocess.run(  # nosec B603 - sys.executable with a literal script
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "False"


def _users_of_image_math(*roots: Path) -> list[str]:
    """Python files that name Pillow's ``ImageMath``, outside Pillow itself."""
    pillow = Path(PIL.__file__).parent
    return [
        str(path)
        for root in roots
        for path in root.rglob("*.py")
        if pillow not in path.parents and b"ImageMath" in path.read_bytes()
    ]


def test_nothing_uses_the_vulnerable_pillow_module() -> None:
    """EXC-002 holds only while no installed code can reach ``PIL.ImageMath``."""
    site_packages = Path(PIL.__file__).parent.parent
    tau2 = REPO_ROOT / "vendor" / "tau2-bench" / "src"
    assert site_packages.is_dir() and tau2.is_dir()
    assert _users_of_image_math(REPO_ROOT / "src", tau2, site_packages) == []


def test_image_math_scan_finds_a_user(tmp_path: Path) -> None:
    (tmp_path / "x.py").write_text("from PIL import ImageMath\n")
    assert _users_of_image_math(tmp_path) == [str(tmp_path / "x.py")]


def test_pillow_exception_is_for_this_version_only() -> None:
    """A new Pillow may hold the fix: delete EXC-002's line and this test then."""
    assert PIL.__version__ == "13.0.0"


def test_mlflow_telemetry_is_off_for_every_entry_point() -> None:
    """MLflow contacts its telemetry host on import unless this is set first."""
    env = {k: v for k, v in os.environ.items() if k != "MLFLOW_DISABLE_TELEMETRY"}
    code = "import ccp.tracking, os; print(os.environ['MLFLOW_DISABLE_TELEMETRY'])"
    out = subprocess.run(  # nosec B603 - sys.executable with a literal script
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert out.stdout.strip().splitlines()[-1] == "true"


def test_readme_commands_exist() -> None:
    """Every ``python -m ccp.x`` in the README names a real module (ER I10)."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    modules = set(re.findall(r"python -m (ccp\.\w+)", readme))
    assert modules
    assert not [m for m in modules if importlib.util.find_spec(m) is None]
