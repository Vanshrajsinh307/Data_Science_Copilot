"""DataPilot — an AI data science copilot for tabular datasets."""

from .insights import LLMConfig, Report, generate_report, llm_config_from_env
from .modeling import ModelResult, ModelingResult, train_and_compare
from .pipeline import AUTO_TARGET, NO_TARGET, AnalysisResult, analyze_dataframe
from .profiling import DatasetProfile, profile_dataframe
from .task import TaskSpec, detect_task

__all__ = [
    "AUTO_TARGET",
    "NO_TARGET",
    "AnalysisResult",
    "DatasetProfile",
    "LLMConfig",
    "ModelResult",
    "ModelingResult",
    "Report",
    "TaskSpec",
    "analyze_dataframe",
    "detect_task",
    "generate_report",
    "llm_config_from_env",
    "profile_dataframe",
    "train_and_compare",
]
__version__ = "0.1.0"
