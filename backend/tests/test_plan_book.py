"""PlanDoc model and PlanBook service (simplify-plan-execute, 0.69.0)."""
import json
from datetime import datetime, timezone

import pytest

from backend.config import get_session_dir, get_session_plans
from backend.models.schemas import AnalysisState, PlanDoc, PlanRevision, PlanStepTick
from backend.services import plan_book as pb

T0 = datetime(2026, 12, 11, 10, 40)
T1 = datetime(2026, 12, 11, 10, 52)
T2 = datetime(2026, 12, 11, 11, 15)


def test_plan_docs_round_trip_through_session_json():
    state = AnalysisState(user_id="u")
    state.plan_docs.append(PlanDoc(
        key="r01-stage1", round_number=1, stage="stage1",
        markdown="## Steps\n- [ ] 1. QC\n",
        revisions=[PlanRevision(number=1, at=T0, proposed_by="bioinformatics",
                                decided_by="pi", decision="accepted", reason="r")],
    ))
    state.active_plan_key = "r01-stage1"
    restored = AnalysisState(**json.loads(json.dumps(state.model_dump(mode="json"))))
    assert restored.plan_docs == state.plan_docs
    assert restored.active_plan_key == "r01-stage1"
    assert restored.plan_docs[0].adata_source.mode == "current"


def test_legacy_session_json_without_plan_docs_loads():
    state = AnalysisState(**{
        "id": "legacy", "user_id": "u", "name": "old", "scai_version": "0.66.19",
        "current_plan": None,
        "plan_dialogue_history": [{"role": "pi", "content": "x"}],
        "retired_field_from_an_old_version": {"x": 1},
    })
    assert state.plan_docs == [] and state.active_plan_key is None


def test_legacy_session_json_plan_doc_without_step_ticks_loads():
    state = AnalysisState(**{
        "id": "legacy", "user_id": "u", "name": "old", "scai_version": "0.69.28",
        "plan_docs": [{
            "key": "r01-stage1", "round_number": 1, "stage": "stage1",
            "status": "approved", "markdown": "## Steps\n- [ ] 1. QC\n",
        }],
    })
    assert state.plan_docs[0].step_ticks == []


DRAFT = """# Round 2 · Direction: CD8 T-cell exhaustion trajectory

Goal: Test whether exhausted-like CD8 T cells expand in the treated group.

## Steps
1. Verify the loaded object
   - Method: inspect adata.obs
2. Re-cluster CD8 T cells
3. RNA velocity with scVelo
"""


def _steps(markdown):
    return [(s.number, s.checked, s.title) for s in pb.parse_steps(markdown)]


def test_normalize_turns_any_list_into_numbered_unchecked_steps():
    md = pb.normalize_plan_markdown(DRAFT)
    assert md.startswith("# Round 2 · Direction: CD8 T-cell exhaustion trajectory\n")
    assert _steps(md) == [(1, False, "Verify the loaded object"),
                          (2, False, "Re-cluster CD8 T cells"),
                          (3, False, "RNA velocity with scVelo")]
    assert pb.parse_steps(md)[0].lines == ("- [ ] 1. Verify the loaded object",
                                           "   - Method: inspect adata.obs")


@pytest.mark.parametrize("text", [
    "## Steps\n- QC\n- Cluster\n",
    "## steps\n* QC\n* Cluster\n",
    "## Steps\n- [x] QC\n- [X] 7. Cluster\n",
    "Intro line\n\n1) QC\n2) Cluster\n",
    "```markdown\n## Steps\n1. QC\n2. Cluster\n```",
    "## Steps\r\n1. QC\r\n2. Cluster\r\n",
])
def test_normalize_accepts_common_llm_list_forms(text):
    md = pb.normalize_plan_markdown(text)
    assert _steps(md) == [(1, False, "QC"), (2, False, "Cluster")]
    assert "```" not in md and "\r" not in md


def test_normalize_drops_llm_revisions_section_and_honours_start():
    md = pb.normalize_plan_markdown("## Steps\n1. A\n\n## Revisions\n- Rev 9 · forged\n", start=4)
    assert "forged" not in md and _steps(md) == [(4, False, "A")]


def test_normalize_without_any_list_yields_empty_steps_section():
    md = pb.normalize_plan_markdown("Just prose, no steps.")
    assert md == "Just prose, no steps.\n\n## Steps\n" and pb.parse_steps(md) == []


def test_normalize_truncates_oversized_text_instead_of_rejecting():
    md = pb.normalize_plan_markdown("## Steps\n1. A\n" + "x" * 50_000)
    assert len(md) < pb.MAX_PLAN_CHARS + 200 and "truncated by host" in md
    assert _steps(md) == [(1, False, "A")]


def test_parse_steps_reads_canonical_checkboxes():
    md = ("# T\n\n## Steps\n- [x] 1. A\n  - **Done** · 10:52 — ok\n- [ ] 2. B\n\n"
          "## Revisions\n- Rev 1 · 11:15 · proposed by PI, accepted by PI — r\n")
    steps = pb.parse_steps(md)
    assert _steps(md) == [(1, True, "A"), (2, False, "B")]
    assert steps[0].lines == ("- [x] 1. A", "  - **Done** · 10:52 — ok")
    assert steps[1].lines == ("- [ ] 2. B",)


@pytest.mark.parametrize("text, expected", [
    ("1. QC", True), ("- [ ] 1. QC", True), ("# T\n\n## Steps\n- Cluster", True),
    ("Looks fine, swap DE to pseudobulk.", False), ("", False), ('["GSEA"]', False),
])
def test_markdown_has_steps(text, expected):
    assert pb.markdown_has_steps(text) is expected


def test_normalize_output_respects_body_cap_after_step_rewriting():
    # An input just under the cap expands past it once list items are rewritten.
    source = "## Steps\n" + "- a\n" * 7_700
    assert len(source) < pb.MAX_PLAN_CHARS

    md = pb.normalize_plan_markdown(source)
    assert len(md) < pb.MAX_PLAN_CHARS + 200
    assert "truncated by host" in md
    assert _steps(md)[0] == (1, False, "a")

    # Re-normalizing a truncated document neither stacks notes nor grows it.
    again = pb.normalize_plan_markdown(md)
    assert again.count("truncated by host") == 1
    assert len(again) < pb.MAX_PLAN_CHARS + 200


def _approved(markdown=DRAFT, direction="CD8 T-cell exhaustion trajectory"):
    state = AnalysisState(user_id="u")
    doc = pb.create_plan_doc(state, round_number=2, stage="full",
                             markdown=markdown, direction=direction, at=T0)
    pb.approve(doc, by=["pi"], at=T0)
    return state, doc


def test_create_plan_doc_assigns_keys_and_activates():
    state = AnalysisState(user_id="u")
    specs = [(1, "stage1", ""), (2, "full", "CD8 T-cell exhaustion trajectory"),
             (3, "full", "巨噬细胞极化"), (3, "chat", ""), (1, "stage1", "")]
    docs = [pb.create_plan_doc(state, round_number=r, stage=s, markdown="1. QC",
                               direction=d, at=T0) for r, s, d in specs]
    assert [d.key for d in docs] == ["r01-stage1", "r02-cd8-t-cell-exhaustion-trajectory",
                                     "r03-plan", "chat-001", "r01-stage1-2"]
    assert pb.active_plan_doc(state) is docs[-1] and pb.get_plan_doc(state, "chat-001") is docs[3]
    assert docs[0].status == "draft" and docs[0].lineage_id == "main"
    assert docs[0].markdown == "## Steps\n- [ ] 1. QC\n"


def test_revise_draft_only_before_approval():
    state = AnalysisState(user_id="u")
    doc = pb.create_plan_doc(state, round_number=1, stage="stage1", markdown="1. QC", at=T0)
    pb.revise_draft(doc, "1. QC\n2. Cluster")
    assert _steps(doc.markdown) == [(1, False, "QC"), (2, False, "Cluster")]
    pb.approve(doc, by=["pi", "user"], at=T1)
    assert (doc.status, doc.approved_at, doc.approved_by) == ("approved", T1, ["pi", "user"])
    with pytest.raises(pb.PlanBookError):
        pb.revise_draft(doc, "1. Something else")
    with pytest.raises(pb.PlanBookError):
        pb.approve(doc, by=["pi"])


def test_tick_appends_one_result_line_and_freezes_step():
    state, doc = _approved()
    view = pb.tick(doc, 2, "done", "7 subclusters; C3 high in PDCD1", at=T1, cells=[14, 15, 16, 17])
    assert view.checked and view.lines == (
        "- [x] 2. Re-cluster CD8 T cells",
        "  - **Done** · 10:52 · cells 14–17 — 7 subclusters; C3 high in PDCD1")
    assert doc.status == "executing" and pb.progress(doc) == (1, 3)


def test_tick_records_full_utc_step_timestamp():
    state, doc = _approved()
    at = datetime(2026, 12, 11, 10, 52, tzinfo=timezone.utc)
    pb.tick(doc, 2, "done", "7 subclusters", at=at)
    assert doc.step_ticks == [PlanStepTick(step=2, at=at)]
    assert "**Done** · 10:52" in doc.markdown


def test_reopen_clears_only_that_steps_tick_history():
    state, doc = _approved()
    t1 = datetime(2026, 12, 11, 10, 52, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 11, 11, 15, tzinfo=timezone.utc)
    pb.tick(doc, 1, "partial", "first", at=t1)
    pb.tick(doc, 1, "done", "second", at=t2)
    pb.tick(doc, 2, "done", "other", at=t1)
    pb.reopen(doc, 1, revision=57)
    assert doc.step_ticks == [PlanStepTick(step=2, at=t1)]
    assert [s.checked for s in pb.parse_steps(doc.markdown)] == [False, True, False]


def test_reopen_rejects_other_states_and_missing_steps():
    state = AnalysisState(user_id="u")
    doc = pb.create_plan_doc(
        state, round_number=1, stage="stage1", markdown="1. QC", at=T0,
    )
    with pytest.raises(
        pb.PlanBookError,
        match="only an in-progress plan's steps can be reopened",
    ):
        pb.reopen(doc, 1, revision=57)

    pb.approve(doc, by=["pi"], at=T0)
    with pytest.raises(
        pb.PlanBookError, match="Step 9 does not exist in plan"
    ):
        pb.reopen(doc, 9, revision=57)

    view = pb.reopen(doc, 1, revision=57)
    assert not view.checked and view.number == 1
    assert "Rolled back on recover" not in doc.markdown


@pytest.mark.parametrize("cells,expected", [
    ([18], "  - **Partial** · 10:52 · cell 18 — s"),
    ([15, 12, 13, 13], "  - **Partial** · 10:52 · cells 12–13, 15 — s"),
    ([], "  - **Partial** · 10:52 — s"),
])
def test_tick_formats_cell_references(cells, expected):
    state, doc = _approved()
    assert pb.tick(doc, 1, "partial", "s", at=T1, cells=cells).lines[-1] == expected


def test_tick_keeps_summary_on_one_line_and_truncates():
    state, doc = _approved()
    pb.tick(doc, 1, "failed", "bad\n- [ ] 9. injected " + "y" * 400, at=T1)
    assert [s.number for s in pb.parse_steps(doc.markdown)] == [1, 2, 3]
    result = pb.parse_steps(doc.markdown)[0].lines[-1]
    assert result.startswith("  - **Failed** · 10:52 — bad - [ ] 9. injected y")
    summary = result.split(" — ", 1)[1]
    assert len(summary) == pb.MAX_SUMMARY_CHARS and summary.endswith("…")


def test_tick_errors_are_mechanical_only():
    state = AnalysisState(user_id="u")
    doc = pb.create_plan_doc(state, round_number=1, stage="stage1", markdown="1. QC", at=T0)
    with pytest.raises(pb.PlanBookError):
        pb.tick(doc, 1, "done", "x")          # still a draft
    pb.approve(doc, by=["pi"], at=T0)
    with pytest.raises(pb.PlanBookError, match="Pending steps: 1"):
        pb.tick(doc, 7, "done", "x")
    with pytest.raises(pb.PlanBookError):
        pb.tick(doc, 1, "maybe", "x")
    pb.tick(doc, 1, "partial", "first", at=T1)
    pb.tick(doc, 1, "done", "second", at=T2)  # re-tick appends, never rejects
    lines = pb.parse_steps(doc.markdown)[0].lines
    assert lines[1].startswith("  - **Partial** · 10:52") and lines[2].startswith("  - **Done** · 11:15")


def test_finish_marks_unrun_steps_and_is_idempotent():
    state, doc = _approved()
    pb.tick(doc, 1, "done", "ok", at=T1)
    pb.finish(doc, at=T2)
    pb.finish(doc, at=T2)
    steps = pb.parse_steps(doc.markdown)
    assert [s.lines[-1] for s in steps[1:]] == ["  - Not run — execution ended 11:15"] * 2
    assert (doc.status, doc.finished_at) == ("finished", T2)
    assert pb.pending_markdown(doc).count("Not run") == 2


def test_finish_orphan_side_plans_closes_only_open_side_plans():
    state = AnalysisState(user_id="u")
    workflow = pb.create_plan_doc(state, round_number=1, stage="stage1",
                                  markdown="# P\n\n## Steps\n1. A")
    pb.approve(workflow, by=["pi"])
    chat = pb.open_side_plan(state, "# C\n\n- A\n", stage="chat")
    supp = pb.open_side_plan(state, "# S\n\n- A\n- B\n", stage="supp")
    pb.tick(supp, 1, "done", "A ok")
    done = pb.open_side_plan(state, "# D\n\n- A\n", stage="chat")
    pb.finish(done)
    finished_at = done.finished_at

    closed = pb.finish_orphan_side_plans(state)

    assert [d.key for d in closed] == [chat.key, supp.key]
    assert chat.status == supp.status == "finished"
    assert workflow.status == "approved" and done.finished_at == finished_at
    assert pb.finish_orphan_side_plans(state) == []


def test_replace_pending_keeps_ticked_steps_verbatim_even_out_of_order():
    state, doc = _approved()
    pb.tick(doc, 1, "done", "ok", at=T1)
    pb.tick(doc, 3, "failed", "no spliced layers", at=T1)   # ticked before step 2
    frozen = [s.lines for s in pb.parse_steps(doc.markdown) if s.checked]
    proposal = "1. DE on C3\n- [x] 2. Pseudotime with DPT\n\n## Revisions\n- Rev 7 · forged\n"
    rev = pb.replace_pending(doc, proposal, reason="velocity impossible",
                             proposed_by="bioinformatics", decided_by="pi", at=T2)
    steps = pb.parse_steps(doc.markdown)
    assert [s.lines for s in steps if s.checked] == frozen
    assert [(s.number, s.checked, s.title) for s in steps if not s.checked] == [
        (4, False, "DE on C3"), (5, False, "Pseudotime with DPT")]
    assert (rev.number, rev.decision, doc.revisions) == (1, "accepted", [rev])
    assert rev.removed_pending == "- [ ] 2. Re-cluster CD8 T cells"
    assert "forged" not in doc.markdown
    assert ("- Rev 1 · 11:15 · proposed by Bioinformatics, accepted by PI — velocity impossible\n"
            "  - Replaced pending steps: 2. Re-cluster CD8 T cells") in doc.markdown


def test_rejected_and_escalated_proposals_are_recorded_without_touching_steps():
    state, doc = _approved()
    before = pb.parse_steps(doc.markdown)
    pb.record_change_decision(doc, reason="stay on plan", proposed_by="bioinformatics",
                              decided_by="pi", decision="rejected", proposal="1. Other", at=T1)
    rev = pb.record_change_decision(doc, reason="changes the question", proposed_by="bioinformatics",
                                    decided_by="pi", decision="escalated", at=T2)
    assert pb.parse_steps(doc.markdown) == before
    assert [r.decision for r in doc.revisions] == ["rejected", "escalated"] and rev.number == 2
    assert doc.revisions[0].added_pending == "1. Other"
    assert "- Rev 1 · 10:52 · proposed by Bioinformatics, rejected by PI — stay on plan" in doc.markdown
    assert "- Rev 2 · 11:15 · proposed by Bioinformatics, escalated by PI — changes the question" in doc.markdown
    with pytest.raises(pb.PlanBookError):
        pb.record_change_decision(doc, reason="x", proposed_by="pi", decided_by="pi", decision="accepted")
    with pytest.raises(pb.PlanBookError):
        pb.replace_pending(doc, "1. X", reason="x", proposed_by="pi", decided_by="pi", decision="rejected")
    pb.finish(doc, at=T2)
    with pytest.raises(pb.PlanBookError):
        pb.replace_pending(doc, "1. X", reason="x", proposed_by="pi", decided_by="pi")


def _finished(state, round_number, title, n_steps=2):
    at = datetime(2026, 12, 11, 9, round_number)
    steps = "\n".join(f"{i}. step {i} of {title}" for i in range(1, n_steps + 1))
    doc = pb.create_plan_doc(state, round_number=round_number, stage="full",
                             markdown=f"# {title}\n\n## Steps\n{steps}", direction=title, at=at)
    pb.approve(doc, by=["pi"], at=at)
    pb.tick(doc, 1, "done", f"result of {title} " + "z" * 200, at=at)
    pb.finish(doc, at=at)
    return doc


def test_history_tiers_newest_full_older_compressed_oldest_title_only():
    state = AnalysisState(user_id="u")
    docs = [_finished(state, r, f"Plan {r}") for r in range(1, 7)]
    text = pb.history_for_prompt(state, budget_chars=100_000)
    assert text.index("Plan 1") < text.index("Plan 6")
    assert docs[-1].markdown.strip() in text
    assert "- [x] 1. step 1 of Plan 5 — **Done** · 09:05 — result of Plan 5 z" in text
    assert "- [ ] 2. step 2 of Plan 3 — Not run — execution ended 09:03" in text
    assert "step 1 of Plan 2" not in text
    assert "### r02-plan-2 — Plan 2 (1/2 done)" in text


@pytest.mark.parametrize("budget", [0, 40, 300, 2_000])
def test_history_never_exceeds_budget(budget):
    state = AnalysisState(user_id="u")
    for r in range(1, 7):
        _finished(state, r, f"Plan {r}", n_steps=20)
    assert len(pb.history_for_prompt(state, budget_chars=budget)) <= budget


def test_history_skips_drafts_other_lineages_and_excluded_key():
    state = AnalysisState(user_id="u")
    _finished(state, 1, "Kept")
    pb.create_plan_doc(state, round_number=2, stage="full", markdown="1. a", direction="Draft only", at=T0)
    _finished(state, 3, "Other branch").lineage_id = "branch-b"
    current = _finished(state, 4, "Current")
    text = pb.history_for_prompt(state, budget_chars=10_000, exclude_key=current.key)
    assert "Kept" in text
    assert "Draft only" not in text and "Other branch" not in text and "Current" not in text


def test_history_prompt_section_wraps_history_or_is_empty():
    state = AnalysisState(user_id="u")
    assert pb.history_prompt_section(state, budget_chars=6_000) == ""
    doc = _finished(state, 1, "Plan 1")
    text = pb.history_prompt_section(state, budget_chars=6_000, heading="## Earlier plans")
    assert text.startswith("\n## Earlier plans\n" + pb.PLAN_HISTORY_NOTE)
    assert "### r01-plan-1" in text
    assert pb.history_prompt_section(state, budget_chars=6_000, exclude_key=doc.key) == ""


def test_history_excludes_several_keys():
    state = AnalysisState(user_id="u")
    docs = []
    for n, title in enumerate(["Alpha", "Beta", "Gamma"], 1):
        doc = pb.create_plan_doc(state, round_number=n, stage="full",
                                 markdown=f"# {title}\n\n## Steps\n1. S", direction=title.lower())
        pb.approve(doc, by=["pi"])
        docs.append(doc)
    for kwargs in ({"exclude_keys": {docs[0].key, docs[1].key}},
                   {"exclude_key": docs[0].key, "exclude_keys": [docs[1].key]}):
        text = pb.history_prompt_section(state, budget_chars=6_000, **kwargs)
        assert "# Gamma" in text and "# Alpha" not in text and "# Beta" not in text


def test_plan_files_follow_lineage_and_skip_drafts():
    state = AnalysisState(user_id="u")
    assert pb.plan_files(state, lineage_id="main") == []
    _finished(state, 1, "Main one")
    _finished(state, 2, "Branch one").lineage_id = "branch-b"
    pb.create_plan_doc(state, round_number=3, stage="full", markdown="1. a", direction="Draft", at=T0)
    files = pb.plan_files(state, lineage_id="main")
    assert [f.name for f in files] == ["r01-main-one.md", "analysis-record.md"]
    assert files[0].plan_key == "r01-main-one" and files[-1].plan_key is None
    assert files[0].label == "Analysis Plan — Round 1 · r01-main-one (finished)"
    assert "Branch one" not in files[-1].text and "Main one" in files[-1].text
    branch = pb.plan_files(state, lineage_id="branch-b")
    assert [f.name for f in branch] == ["r02-branch-one.md", "analysis-record.md"]


def test_render_plan_files_writes_index_record_and_prunes(tmp_path):
    state, doc = _approved()
    pb.tick(doc, 1, "done", "ok", at=T1)
    (tmp_path / "stale-plan.md").write_text("old")
    pb.render_plan_files(tmp_path, state)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "analysis-record.md", "index.md", f"{doc.key}.md"]
    text = (tmp_path / f"{doc.key}.md").read_text()
    assert text.startswith(f"> Plan {doc.key} · Round 2 · full · Status: executing\n")
    assert text.endswith(doc.markdown)
    assert f"[{doc.key}]({doc.key}.md)" in (tmp_path / "index.md").read_text()
    record = (tmp_path / "analysis-record.md").read_text()
    assert record.startswith("# Analysis record\n") and doc.markdown.strip() in record


def test_render_skips_unsafe_keys_from_persisted_state(tmp_path):
    state, doc = _approved()
    doc.key = "../escape"
    pb.render_plan_files(tmp_path / "plans", state)
    assert not (tmp_path / "escape.md").exists()
    assert sorted(p.name for p in (tmp_path / "plans").iterdir()) == [
        "analysis-record.md", "index.md"]


def test_render_errors_are_logged_not_raised(tmp_path, caplog):
    state, _ = _approved()
    blocker = tmp_path / "plans"
    blocker.write_text("a file where the directory should be")
    pb.render_plan_files(blocker, state)
    assert "Could not render plan files" in caplog.text


def test_try_render_session_plan_files_warns_instead_of_raising(monkeypatch, caplog):
    state, _ = _approved()

    def boom(session_id, state):
        raise RuntimeError("disk full")

    monkeypatch.setattr(pb, "render_session_plan_files", boom)

    pb.try_render_session_plan_files("plan-book-test", state)

    assert "Failed to render plan files for session plan-book-test" in caplog.text
    assert any(record.levelname == "WARNING" for record in caplog.records)


def test_render_session_plan_files_uses_session_plans_dir():
    state, doc = _approved()
    assert get_session_plans("plan-book-test") == get_session_dir("plan-book-test") / "plans"
    pb.render_session_plan_files("plan-book-test", state)
    assert (get_session_plans("plan-book-test") / f"{doc.key}.md").is_file()


def test_normalize_keeps_valid_steps_section_at_cap_boundary():
    # Prose-only bodies just under the cap overflow it once the host appends
    # its own ``## Steps`` header; truncation must keep that section intact.
    long_paragraph = "Paragraph text without any list items. " * 2_000
    for length in (pb.MAX_PLAN_CHARS - 5, pb.MAX_PLAN_CHARS - 1, pb.MAX_PLAN_CHARS):
        source = long_paragraph[:length]
        assert len(source) == length and "\n" not in source

        md = pb.normalize_plan_markdown(source)
        assert md.count("truncated by host") == 1
        assert md.startswith(pb._TRUNCATION_NOTE + "\n\n")
        body = md[len(pb._TRUNCATION_NOTE) + 2:].rstrip("\n")
        # Exactly one intact host header; no dangling ``##`` fragment remains.
        assert body.split("\n")[-1] == "## Steps"
        assert [line for line in body.split("\n") if line.startswith("#")] == ["## Steps"]
        assert pb.parse_steps(md) == []
        assert len(body) <= pb.MAX_PLAN_CHARS
        assert len(md) <= pb.MAX_PLAN_CHARS + 55


def test_normalize_ignores_fenced_fake_steps():
    source = ("# Plan\nHere is an example:\n```\n## Steps\n1. fake\n```\n"
              "## Steps\n1. real\n2. real2\n")
    md = pb.normalize_plan_markdown(source)

    assert _steps(md) == [(1, False, "real"), (2, False, "real2")]
    assert "```\n## Steps\n1. fake\n```" in md
    assert "- [ ] 1. fake" not in md

    fenced = False
    live_headers = 0
    for line in md.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and line == "## Steps":
            live_headers += 1
    assert live_headers == 1

    # A fenced echo of a host-truncated plan must still carry one note only.
    truncated = pb.normalize_plan_markdown("prose " * (pb.MAX_PLAN_CHARS // 6 + 10))
    echoed = pb.normalize_plan_markdown("```markdown\n" + truncated + "\n```")
    assert echoed.count("truncated by host") == 1


def test_normalize_does_not_promote_fenced_bullets_inside_steps():
    source = "## Steps\n1. real\n```\n- a\n- b\n```\n"
    md = pb.normalize_plan_markdown(source)

    assert md == "## Steps\n- [ ] 1. real\n```\n- a\n- b\n```\n"
    assert _steps(md) == [(1, False, "real")]


@pytest.mark.parametrize("source,kept,dropped", [
    ("Here is the plan:\n```markdown\n# T\n## Steps\n1. A\n2. B\n```\nLet me know.",
     "Here is the plan:", "Let me know"),
    ("```markdown\n## Steps\n1. A\n2. B\n", "## Steps", "```"),
    ("Plan:\n```markdown\n## Steps\n1. A\n2. B\n", "Plan:", "```"),
    ("1. A\n```\n2. B\n", "- [ ] 2. B", "```"),
    ("```md\n## Steps\n- A\n- B\n```", "## Steps", "```"),
])
def test_normalize_unwraps_plan_fence_variants(source, kept, dropped):
    md = pb.normalize_plan_markdown(source)
    assert _steps(md) == [(1, False, "A"), (2, False, "B")]
    assert kept in md
    assert dropped not in md


def test_normalize_keeps_code_blocks_around_real_steps():
    source = "```python\nx = 1\n```\n## Steps\n1. A\n2. B\n```python\ny = 2\n```\n"
    md = pb.normalize_plan_markdown(source)
    assert _steps(md) == [(1, False, "A"), (2, False, "B")]
    assert "```python\nx = 1\n```" in md and "```python\ny = 2\n```" in md


def test_fence_delimiters_need_at_most_three_spaces():
    md = pb.normalize_plan_markdown("## Steps\n1. A\n    ```\n    code\n2. B\n")
    assert _steps(md) == [(1, False, "A"), (2, False, "B")]


def test_cap_boundary_with_dangling_fence_keeps_a_usable_steps_section():
    md = pb.normalize_plan_markdown("p" * 39986 + "\n```")
    assert md.rstrip().endswith("## Steps")
    doc = PlanDoc(key="r01-stage1", round_number=1, stage="stage1", markdown=md)
    pb.approve(doc, by=["pi"], at=T0)
    pb.replace_pending(doc, "1. New", reason="r", proposed_by="pi",
                       decided_by="pi", at=T1)
    assert [s.title for s in pb.parse_steps(doc.markdown)] == ["New"]


def test_subheadings_inside_steps_do_not_end_the_section():
    md = pb.normalize_plan_markdown(
        "## Steps\n### QC\n1. A\n2. B\n### Clustering\n3. C\n## Notes\nx\n")
    assert [s.title for s in pb.parse_steps(md)] == ["A", "B", "C"]
    assert md.endswith("## Notes\nx\n")


@pytest.mark.parametrize("header", ["### Steps", "**Steps**", "**Steps:**", "# Steps"])
def test_steps_header_variants_win_over_earlier_lists(header):
    md = pb.normalize_plan_markdown(f"# T\nGoals:\n- g1\n- g2\n{header}\n1. A\n2. B\n")
    assert [s.title for s in pb.parse_steps(md)] == ["A", "B"]
    assert "- g1\n- g2" in md and md.count("## Steps") == 1


def _approved_stage1(md="## Steps\n- [ ] 1. A\n- [ ] 2. B\n"):
    doc = PlanDoc(key="r01-stage1", round_number=1, stage="stage1", markdown=md)
    pb.approve(doc, by=["pi"], at=T0)
    return doc


def test_prose_proposal_is_rejected_without_touching_the_plan():
    doc = _approved_stage1()
    before = doc.model_copy(deep=True)
    with pytest.raises(pb.PlanBookError, match="no checklist steps"):
        pb.replace_pending(doc, "Sure, I will keep going as planned.", reason="r",
                           proposed_by="bioinformatics", decided_by="pi", at=T1)
    assert doc == before
    pb.replace_pending(doc, "", reason="drop", proposed_by="pi", decided_by="pi", at=T1)
    assert pb.parse_steps(doc.markdown) == [] and len(doc.revisions) == 1


def test_key_with_trailing_newline_is_not_rendered(tmp_path):
    state = AnalysisState(user_id="u")
    state.plan_docs.append(PlanDoc(key="r01-stage1\n", round_number=1,
                                   stage="stage1", markdown="## Steps\n"))
    pb.render_plan_files(tmp_path, state)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["analysis-record.md", "index.md"]


def test_finish_refuses_superseded_plans():
    doc = _approved_stage1()
    doc.status = "superseded"
    with pytest.raises(pb.PlanBookError, match="only approved or executing"):
        pb.finish(doc, at=T1)
    assert doc.status == "superseded"


def test_empty_revision_reason_leaves_no_dangling_dash():
    doc = _approved_stage1()
    pb.record_change_decision(doc, reason="", proposed_by="bioinformatics",
                              decided_by="pi", decision="rejected", at=T1)
    line = [l for l in doc.markdown.split("\n") if l.startswith("- Rev 1")][0]
    assert line.endswith("rejected by PI")


def test_supersede_only_unexecuted_plans():
    draft = PlanDoc(key="k", round_number=1, stage="stage1", markdown="## Steps\n")
    pb.supersede(draft)
    assert draft.status == "superseded"
    doc = _approved_stage1()
    pb.tick(doc, 1, "done", "ok", at=T1)
    with pytest.raises(pb.PlanBookError):
        pb.supersede(doc)


def test_preview_with_pending_matches_replace_without_side_effects():
    doc = _approved_stage1()
    pb.tick(doc, 1, "done", "ok", at=T1)
    before = doc.model_copy(deep=True)
    preview = pb.preview_with_pending(doc, "1. X\n2. Y")
    assert doc == before
    assert [(s.number, s.checked, s.title) for s in pb.parse_steps(preview)] == [
        (1, True, "A"), (2, False, "X"), (3, False, "Y")]
    assert "## Revisions" not in preview


def test_api_plan_docs_filters_lineage_and_omits_internal_fields():
    state = AnalysisState(user_id="u")
    pb.create_plan_doc(state, round_number=1, stage="stage1", markdown="1. A", at=T0)
    state.plan_docs.append(PlanDoc(key="other", round_number=1, stage="stage1",
                                   lineage_id="b2", markdown="## Steps\n"))
    items = pb.api_plan_docs(state)
    assert [i["key"] for i in items] == ["r01-stage1"]
    assert (items[0]["done"], items[0]["total"]) == (0, 1)
    assert "planning_notes" not in items[0] and "pending_proposal" not in items[0]


@pytest.mark.parametrize("key", ["index", "analysis-record"])
def test_reserved_plan_keys_are_never_projected(tmp_path, key):
    state = AnalysisState(user_id="u")
    for _ in range(2):
        doc = pb.create_plan_doc(state, round_number=1, stage="stage1",
                                  markdown="# P\n\n## Steps\n1. A")
        pb.approve(doc, by=["pi"])
    state.plan_docs[0].key = key
    files = pb.plan_files(state, lineage_id="main")
    assert [f.plan_key for f in files] == [state.plan_docs[1].key, None]
    pb.render_plan_files(tmp_path, state)
    assert f"[{key}]" not in (tmp_path / "index.md").read_text()
