"""B5 regressions: one stopping decision and explicit source provenance."""

from types import SimpleNamespace

import pytest

from backend.agents.literature.clients import (
    response_protocol,
    retrieval_activity,
)
from backend.agents.literature.direction_novelty import DirectionNoveltyMixin
from backend.agents.literature.pubmed import next_action
from backend.agents.literature.shared import (
    SOURCE_BODY_TEXT_URL,
    SOURCE_MODEL_KNOWLEDGE,
    SOURCE_PROVIDER_CITATION,
    SOURCE_PUBMED_RECORD,
    SOURCE_RETRIEVAL_UNCONFIRMED,
    normalize_source_text,
    source_type_label,
)
from backend.agents.literature.synthesis import SynthesisMixin
from backend.services.report.literature_files import build_literature_report_html
from backend.services.report.variants_parts.renderers import (
    _render_direction_evidence_section_from_lists,
)


@pytest.mark.parametrize(("evaluation", "budget", "reason"), [
    ({"sufficient": True}, 10, "sufficient"),
    ({"evaluation_failed": True, "sufficient": True}, 10, "evaluation_failed"),
    ({"search_exhausted": True, "sufficient": True}, 10, "search_exhausted"),
    ({"sufficient": True}, 0, "wall_clock_budget"),
    ({"sufficient": "maybe"}, 10, "evaluation_failed"),
    ({}, 10, "evaluation_failed"),
])
def test_explicit_sufficiency_is_separate_from_other_stops(evaluation, budget, reason):
    action = next_action(evaluation, budget_remaining=budget)
    assert action["stop_reason"] == reason
    assert action["evidence_sufficient"] == (reason == "sufficient")


@pytest.mark.parametrize(("target", "candidate", "reason"), [
    ("", "new terms", "no_unresolved_target"),
    ("same gap", "", "empty_query"),
    ("same gap", "OLD   Terms", "query_stagnation"),
    ("same gap", "new terms", None),
])
def test_continue_only_for_a_new_query_on_an_unresolved_target(target, candidate, reason):
    action = next_action({"sufficient": False, "refined_query": candidate},
                         target=target, previous_queries=["old terms"])
    assert action["stop_reason"] == reason
    assert action["next_query"] == ("" if reason else candidate)


@pytest.mark.asyncio
async def test_empty_quotation_is_not_provided_and_nonempty_uses_same_normalization():
    mixin = DirectionNoveltyMixin()

    async def chat(_prompt, temperature=0.1):
        return (
            '{"items": ['
            '{"pmid": "12345678", "finding": "first", "source_passage": ""},'
            '{"pmid": "12345678", "finding": "second", '
            '"source_passage": "EXACT   finding\\npassage."},'
            '{"pmid": "12345678", "finding": "third", '
            '"source_passage": "absent quote"}'
            ']}'
        )

    mixin.chat_without_history = chat
    mixin._safe_parse_json = lambda response, default=None: __import__("json").loads(response)
    task = SimpleNamespace(
        task_id="t1", evidence_question="question", mechanism_link=""
    )
    articles = [{
        "pmid": "12345678",
        "title": "Synthetic but real-format record",
        "abstract": "Exact finding passage.",
    }]
    extractions, limitations = await mixin._extract_direction_search_articles(
        {"direction": "d"}, task, articles
    )
    by_finding = {item.finding: item for item in extractions}
    assert by_finding["first"].source_passage_status == "not_provided"
    assert by_finding["first"].source_passage_checked_against == ""
    assert by_finding["second"].source_passage_status == "verified"
    assert by_finding["second"].source_passage_checked_against == "abstract"
    assert by_finding["second"].source_passage_match is True
    assert by_finding["third"].source_passage_status == "unverified"
    assert by_finding["third"].source_passage_match is False
    assert any("not found" in limitation for limitation in limitations)


def test_reference_extraction_separates_provider_citations_from_body_urls():
    response = SimpleNamespace(
        citations=[{"title": "Provider", "url": "https://example.org/a"}]
    )
    refs, source_type, origin = SynthesisMixin._select_references_with_source(
        response, "no URL"
    )
    assert source_type == SOURCE_PROVIDER_CITATION == refs[0]["source_type"]
    assert refs[0]["retrieval_confirmed"] == "true"
    assert origin == "provider_citations"

    refs, source_type, origin = SynthesisMixin._select_references_with_source(
        SimpleNamespace(citations=None),
        "[1] Paper. https://example.org/b",
    )
    assert source_type == SOURCE_BODY_TEXT_URL == refs[0]["source_type"]
    assert refs[0]["retrieval_confirmed"] == "false"

    # Model knowledge and unconfirmed retrieval have distinct labels, while an
    # old record with no marker is explicitly reported rather than guessed.
    assert source_type_label(SOURCE_MODEL_KNOWLEDGE) != source_type_label(
        SOURCE_RETRIEVAL_UNCONFIRMED
    )
    assert "未记录" in source_type_label("")
    assert normalize_source_text(" A  B\nC ") == normalize_source_text("a b c")


class _NativeResponse:
    """A shaped response object like the SDKs return, not only a plain dict."""

    def __init__(self, dump):
        self._dump = dump

    def model_dump(self):
        return self._dump


def test_requested_search_tool_is_not_an_executed_retrieval():
    # A request to use a search tool, with no search item or citation in the
    # completed response, must not be reported as executed retrieval.
    requested_only = SimpleNamespace(
        citations=None,
        raw_response=_NativeResponse({"choices": [{"message": {"content": "text"}}]}),
    )
    activity = retrieval_activity(requested_only, requested=True, protocol="responses")
    assert activity["protocol"] == "chat"
    assert response_protocol(requested_only) == "chat"
    assert activity["executed"] is False
    assert activity["confirmed"] is False
    assert "note" in activity

    # A native Responses object (pydantic shape, not dict) with an explicit
    # search item was executed even before its citations are considered.
    native = SimpleNamespace(
        citations=None,
        raw_response=_NativeResponse({
            "object": "response",
            "output": [{"type": "web_search_call", "status": "completed"}],
        }),
    )
    activity = retrieval_activity(native, requested=True)
    assert response_protocol(native) == "responses"
    assert activity["executed"] is True
    assert activity["confirmed"] is True
    assert activity["source_record_count"] == 0

    failed = SimpleNamespace(
        citations=None,
        raw_response=_NativeResponse({
            "object": "response",
            "output": [{"type": "web_search_call", "status": "failed"}],
        }),
    )
    failed_activity = retrieval_activity(failed, requested=True)
    assert failed_activity["executed"] is True
    assert failed_activity["confirmed"] is False


def test_provider_citations_are_not_external_verification_and_body_urls_differ():
    response = SimpleNamespace(citations=[
        {"title": "Provider", "url": "https://example.org/provider"}
    ])
    refs, source_type, _origin = SynthesisMixin._select_references_with_source(
        response, "no body URL"
    )
    assert source_type == SOURCE_PROVIDER_CITATION
    assert refs[0]["retrieval_confirmed"] == "true"
    assert refs[0]["external_verified"] == "false"
    assert refs[0]["verification_scope"] == "provider_returned_source"

    refs, source_type, _origin = SynthesisMixin._select_references_with_source(
        SimpleNamespace(citations=None),
        "[1] Paper. https://example.org/body",
    )
    assert source_type == SOURCE_BODY_TEXT_URL
    assert refs[0]["retrieval_confirmed"] == "false"
    assert refs[0]["external_verified"] == "false"


@pytest.mark.asyncio
async def test_finalize_result_persists_source_category_with_the_retained_report():
    mixin = SynthesisMixin()
    mixin.reports = []
    state = SimpleNamespace(literature_reports=[])

    async def _findings(_report):
        return []

    mixin._extract_findings = _findings
    result = await mixin._finalize_result(
        "topic",
        "body text",
        [{"title": "Body", "url": "https://example.org/body"}],
        state,
        1,
        source_type=SOURCE_BODY_TEXT_URL,
        protocol="chat",
        retrieval_activity={
            "protocol": "chat", "requested": False, "executed": False,
            "confirmed": False, "source_record_count": 1,
        },
    )

    assert result["source_types"] == [SOURCE_BODY_TEXT_URL]
    assert result["references"][0]["source_type"] == SOURCE_BODY_TEXT_URL
    assert result["references"][0]["retrieval_confirmed"] == "false"
    assert mixin.reports[0].source_types == [SOURCE_BODY_TEXT_URL]
    assert state.literature_reports[0] is mixin.reports[0]


def test_empty_passage_cannot_be_rendered_as_verified_even_if_persisted_so():
    html = _render_direction_evidence_section_from_lists(
        [{"direction_id": "d1", "direction": "Synthetic direction"}],
        [{
            "direction_id": "d1",
            "policy_version": "direction_search_v1",
            "article_inventory": [{
                "pmid": "12345678",
                "title": "Synthetic PMID",
                "source_type": SOURCE_PUBMED_RECORD,
            }],
            "extractions": [{
                "pmid": "12345678",
                "finding": "unverified claim",
                "source_passage": "   ",
                "source_passage_status": "verified",
                "source_passage_checked_against": "abstract",
            }],
        }],
    )
    assert "citation: not_provided" in html
    assert "citation: verified" not in html
    assert "checked against abstract" not in html


def test_old_literature_report_renders_unrecorded_and_new_report_keeps_scope():
    old_html = build_literature_report_html([
        SimpleNamespace(topic="old", report="old body", references=[]),
    ])
    assert "未记录" in old_html

    new_html = build_literature_report_html([
        SimpleNamespace(
            topic="new",
            report="new body",
            source_types=[SOURCE_PROVIDER_CITATION],
            references=[{
                "title": "Provider record",
                "url": "https://example.org/provider",
                "source_type": SOURCE_PROVIDER_CITATION,
                "retrieval_confirmed": "true",
                "citation_status": "not_provided",
                "verification_scope": "provider_returned_source",
            }],
        ),
    ])
    assert source_type_label(SOURCE_PROVIDER_CITATION) in new_html
    assert "未记录" not in new_html
    assert "scope: provider_returned_source" in new_html
    assert "citation: not_provided" in new_html
