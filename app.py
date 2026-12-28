"""Committee interface. Run with: uv run streamlit run app.py"""
import tempfile
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
from openai import OpenAIError

import utils
from config import LABELS, SCORE_MAX, SCORE_MIN, WEIGHTS

STEPS = {
    "extraction": "Paper Text Extraction",
    "context": "Reference Context (RAG)",
    "sampling": "LLM Assessment",
    "uncertainty": "Uncertainty (NSV, WAU)",
    "result": "Final Score & Result",
}


@st.cache_resource(show_spinner="Preparing the reference documents...")
def load_references():
    embedder = utils.load_embedder()
    return embedder, utils.build_index(embedder)


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def badge(text, warning):
    return f'<span class="badge {"warning" if warning else "success"}">{text}</span>'


def show_steps(area, current, log):
    keys = list(STEPS)
    cards = ""
    for i, key in enumerate(keys):
        position = keys.index(current)
        state = "completed" if i < position or current == "result" else "running" if i == position else "pending"
        cards += (f'<div class="step {state}"><div class="row"><span>0{i + 1}</span><span>{state.capitalize()}</span></div>'
                  f"{STEPS[key]}</div>")
    area.markdown(f'<div class="steps">{cards}</div><div class="log">{"<br>".join(map(escape, log))}</div>',
                  unsafe_allow_html=True)


def run_assessment(file, position):
    llm = utils.connect_llm()
    embedder, collection = load_references()
    area, log = st.empty(), []

    def progress(step, message):
        log.append(message)
        show_steps(area, step, log)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / file.name
        path.write_bytes(file.getvalue())
        result = utils.assess_paper(path, position, llm, collection, embedder, progress)
    st.session_state.opened = utils.save_assessment(result)


def show_new():
    _, center, _ = st.columns([1, 5, 1])
    with center:
        with st.container(border=True):
            html('<div class="step-label">Select Target Position</div>')
            position = st.selectbox("Target position", utils.list_positions(), label_visibility="collapsed")
        with st.container(border=True):
            html('<div class="step-label">Upload Paper</div>')
            file = st.file_uploader("Paper", type=["pdf", "docx"], label_visibility="collapsed")
            html('<div class="muted hint">The theme rules are chosen from the position. '
                 "The name, employee ID and unit on the cover page are masked.</div>")
        start = st.button("Start Evaluation", type="primary", icon=":material/fact_check:", disabled=file is None)

    if start:
        try:
            run_assessment(file, position)
            st.rerun()
        except (RuntimeError, ValueError, FileNotFoundError) as error:
            st.error(str(error))
        except OpenAIError as error:
            st.error(f"The LLM API returned an error: {error}")


def show_score(result):
    html(f"""<div class="card score-card">
        <div class="card-title muted">Final Score</div>
        <div class="score-circle">{result["final_score"]:.1f}</div>
        <div class="muted">AI Confidence Level: {badge("Needs human review" if result["review"] else "Consistent", result["review"])}</div>
        <div class="muted" style="margin-top:.5rem">Valid samples: {result["valid_samples"]} / {result["total_samples"]}</div>
    </div>""")

    bars = "".join(f'<div class="row"><span>{LABELS[k]}</span><span>{c["nsv"]:.3f}</span></div>'
                   f'<div class="bar"><div style="width:{min(c["nsv"] / 0.2, 1) * 100:.0f}%"></div></div>'
                   for k, c in result["criteria"].items())
    html(f"""<div class="card"><div class="card-title">Uncertainty Metrics</div>
        <div class="row" style="margin-bottom:.9rem"><span class="muted">WAU (Weighted Aggregate Uncertainty)</span>
        <b>{result["wau"]:.3f}</b></div>{bars}
        <p>Bars show the NSV of each criterion. Above 0.100 needs review.</p></div>""")


def show_criteria(result):
    html(f'<div class="card"><div class="card-title">Evaluation Summary</div><p>{escape(result["summary"])}</p></div>')
    html('<div class="card-title">Criteria Score Breakdown</div>')
    for k, c in result["criteria"].items():
        found = badge("found in the paper" if c["evidence_found"] else "not found in the paper", not c["evidence_found"])
        html(f"""<div class="card criterion">
            <div class="row"><span class="card-title" style="margin:0">{LABELS[k]}</span><span class="score">{c["score"]:g}</span></div>
            <div class="muted">Samples: {", ".join(map(str, c["samples"]))} {badge("review", True) if c["review"] else ""}</div>
            <div class="label">Justification</div><p>{escape(c["justification"])}</p>
            <div class="evidence"><div class="label"><span>Textual Evidence</span>{found}</div><p>{escape(c["evidence"])}</p></div>
        </div>""")


def show_decision(record):
    result, decision = record["result"], record["decision"]
    st.subheader("Committee Decision")
    if decision:
        reason = f" Reason: {decision['reason']}" if decision["reason"] else ""
        st.success(f"Final score {decision['final_score']:.1f}, decided by {decision['member']}.{reason}")
        return

    reasons = utils.review_reasons(result)
    if reasons:
        st.warning("Read the full paper before deciding: " + "; ".join(reasons) + ".")
    with st.form("decision"):
        columns = st.columns(len(WEIGHTS))
        scores = {k: column.number_input(LABELS[k], SCORE_MIN, SCORE_MAX, round(result["criteria"][k]["score"]))
                  for k, column in zip(WEIGHTS, columns)}
        member = st.text_input("Committee member")
        reason = st.text_area("Reason (required if a score is changed)", height=80)
        has_read = st.checkbox("I have read the full paper")
        if st.form_submit_button("Save Decision", type="primary"):
            if not has_read:
                st.error("Read the full paper and tick the box before saving.")
                return
            try:
                utils.save_decision(record["id"], member, scores, reason)
                st.rerun()
            except ValueError as error:
                st.error(str(error))


def show_result(assessment_id):
    record = utils.load_assessment(assessment_id)
    result = record["result"]
    title, back = st.columns([5, 1], vertical_alignment="center")
    title.subheader("Paper Evaluation Results")
    title.caption(f"{result['paper']}  •  {result['position']}  •  {result['model']}")
    if back.button("Back", width="stretch"):
        del st.session_state.opened
        st.rerun()
    if not result["masked"]:
        st.warning("The cover page was not recognised, so the candidate's identity was not masked.")

    left, right = st.columns([1, 2], gap="medium")
    with left:
        show_score(result)
    with right:
        show_criteria(result)
    show_decision(record)


def show_history():
    rows = utils.list_assessments()
    if not rows:
        st.info("No paper evaluation history found.")
        return
    table = [{"Date": datetime.fromisoformat(r["created_at"]), "Paper Name": r["paper"], "Target Position": r["position"],
              "AI Score": r["final_score"], "WAU": r["wau"], 
              "Committee Score": f"{r['committee_score']:.1f}" if r["committee_score"] else "Pending"} for r in rows]
    number = st.column_config.NumberColumn
    event = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row", column_config={
        "Date": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm"),
        "AI Score": number(format="%.1f"), "WAU": number(format="%.3f")})
    st.caption("Select a row to open the result and record the committee decision.")
    if event.selection.rows:
        st.session_state.opened = rows[event.selection.rows[0]]["id"]
        st.rerun()


st.set_page_config("Paper Evaluation", page_icon=":material/description:", layout="wide")
html(f"<style>{(utils.ROOT / '.streamlit' / 'style.css').read_text(encoding='utf-8')}</style>")

with st.sidebar:
    html("""<div class="brand">Bank <span>Arunika</span></div>
        <div class="nav-label">Human Resources</div><div class="nav-item">Paper Evaluation</div>
        <div class="nav-note">The AI gives a first score with evidence. The committee makes the final decision.</div>""")

if "opened" in st.session_state:
    show_result(st.session_state.opened)
else:
    st.title("Promotion Paper Evaluation")
    new, history = st.tabs(["New Evaluation", "Evaluation History"])
    with new:
        show_new()
    with history:
        show_history()
