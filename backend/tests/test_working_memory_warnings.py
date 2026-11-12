"""Known warning extraction and Supervisor issue recording."""
from types import SimpleNamespace

from backend.agents.supervisor.evaluation_support import _rule_check
from backend.models.schemas import AnalysisStep, CodeExecution
from backend.services.working_memory.warnings import known_execution_warnings


def test_warning_extracted_and_surfaced_at_tool_result_top():
    from backend.agents.bioinformatics.executor_execute import build_execution_tool_result
    warning = "UserWarning: adata.X seems to be already log-transformed."
    warnings = known_execution_warnings(warning + "\nnormal output")
    assert len(warnings) == 1
    receipt = CodeExecution(code="sc.pp.log1p(adata)", technical_warnings=warnings)
    result = SimpleNamespace(
        output="normal output", error=None, figures=[],
    )
    text = build_execution_tool_result(receipt, result)
    assert text.startswith("Known technical warnings:")
    assert warning.split(": ", 1)[1] in text
    step = AnalysisStep(
        step_number=1, step_type="execute_code", code="sc.pp.log1p(adata)",
        technical_warnings=warnings,
    )
    supervisor = SimpleNamespace(_recent_errors=[])
    issues = _rule_check(supervisor, step)
    assert any("Known technical warning" in issue for issue in issues)
