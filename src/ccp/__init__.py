"""Policy Compliance Control Plane (ccp).

A sibling package that *imports* tau2-bench; it never forks the harness.
See Policy_Compliance_Control_Plane_Implementation_Blueprint.md.
"""

import os

# MLflow contacts its telemetry server when imported. Set before any mlflow import;
# a value already in the environment wins.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

__version__ = "0.1.0"
