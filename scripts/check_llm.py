"""Quick connectivity check for the optional LLM insight-report layer.

It analyses a small built-in sample and prints whether the LLM produced the
report or whether DataPilot fell back to the template (with the reason).

PowerShell example (OpenRouter):
    $env:DATAPILOT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
    $env:DATAPILOT_LLM_MODEL    = "nvidia/nemotron-3.5-lightning:free"
    $env:DATAPILOT_LLM_API_KEY  = "sk-or-v1-..."   # your own key
    .\\.venv\\Scripts\\python.exe scripts\\check_llm.py

Exit codes: 0 = LLM report generated, 2 = fell back to template, 1 = not configured.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from datapilot import analyze_dataframe, llm_config_from_env  # noqa: E402


def main() -> int:
    config = llm_config_from_env()
    if config is None:
        print(
            "No LLM configured. Set DATAPILOT_LLM_API_KEY and DATAPILOT_LLM_MODEL "
            "(plus DATAPILOT_LLM_BASE_URL=https://openrouter.ai/api/v1 for OpenRouter) "
            "in this terminal, then run this script again."
        )
        return 1

    print(f"Configured model : {config.model}")
    print(f"Configured base  : {config.base_url}")
    print("Calling the LLM on the Iris sample (90 rows)...")

    df = pd.read_csv(ROOT / "sample_data" / "iris.csv").head(90)
    result = analyze_dataframe(df, target="species", llm=config)
    report = result.report

    if report.source == "llm":
        print("\nSUCCESS — the LLM generated the report.")
        print(f"model    : {report.model}")
        print(f"headline : {report.headline}")
        print(f"summary  : {report.summary}")
        print(f"findings : {len(report.findings)} | recommendations: {len(report.recommendations)}")
        return 0

    print("\nFALLBACK — the LLM did not produce a usable report; template report shown instead.")
    for warning in report.warnings:
        if "LLM" in warning:
            print(f"reason   : {warning}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
