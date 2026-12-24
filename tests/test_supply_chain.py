"""Evidence for the litellm accepted-risk list (.pip-audit-ignore, EXC-001).

Every accepted advisory targets the LiteLLM Proxy HTTP server. The acceptance holds
only while that module is never loaded by the code paths this project runs. Some
``litellm.proxy.*`` helpers *are* imported by the SDK (LOG-038); the server is not.
"""

from __future__ import annotations

import subprocess  # nosec B404 - fixed argv, no shell, test-only
import sys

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
