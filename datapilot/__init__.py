"""DataPilot — an AI data science copilot for tabular datasets."""

from .pipeline import AUTO_TARGET, NO_TARGET, AnalysisResult, analyze_dataframe

__all__ = ["AUTO_TARGET", "NO_TARGET", "AnalysisResult", "analyze_dataframe"]
__version__ = "0.1.0"
