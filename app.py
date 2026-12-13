"""CampusIQ Streamlit application; all answers come from the shared retrieval backend."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.assistant import CollegeHelpdeskAssistant
from src.config_loader import load_config
from src.data_validator import CATEGORIES
from src.kb_loader import add_faq, compute_kb_hash, next_faq_id
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.helpers import PROJECT_ROOT, read_json

DISCLAIMER = "All institutional policies, contacts, dates, statistics, and facilities shown are fictional CampusIQ Demo College data."


@st.cache_resource(show_spinner=False)
def get_cached_retriever(kb_hash: str, kb_path: str) -> HybridRetriever:
    """Cache by KB identity only; confidence-only changes must not rebuild indexes."""
    del kb_hash  # cache key documents identity; the loader computes the actual index
    config = load_config(PROJECT_ROOT / "config" / "settings.yaml")
    return HybridRetriever.from_project(config, PROJECT_ROOT, kb_path=Path(kb_path))


def current_kb_path() -> Path:
    override = os.environ.get("CAMPUSSIQ_KB_PATH")
    return Path(override).resolve() if override else PROJECT_ROOT / "data" / "knowledge_base.json"


def get_assistant() -> CollegeHelpdeskAssistant:
    kb_path = current_kb_path()
    digest = compute_kb_hash(kb_path)
    retriever = get_cached_retriever(digest, str(kb_path))
    config = load_config(PROJECT_ROOT / "config" / "settings.yaml")
    return CollegeHelpdeskAssistant(config=config, root=PROJECT_ROOT, retriever=retriever, kb_path=kb_path)


def demo_queries() -> dict[str, str]:
    frame = pd.read_csv(PROJECT_ROOT / "data" / "dev_queries.csv", keep_default_na=False)
    selected = frame[frame["query_id"].isin(["DEV-D01", "DEV-P02", "DEV-T01", "DEV-O01"])]
    return {row["query_id"]: row["query"] for row in selected.to_dict(orient="records")}


def metric(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.4f}"


def queue_query(query: str) -> None:
    st.session_state["queued_query"] = query
    st.rerun()


def render_result(result: dict[str, Any], message_index: int) -> None:
    st.markdown(f"**Decision Status:** {result['status_label']} (`{result['action'].upper()}`)")
    st.markdown(f"**Similarity Score:** `{result['top_score']:.4f}` — similarity, not probability")
    corrections = result.get("corrections", [])
    if corrections:
        st.info("Typo correction: " + ", ".join(f"{item['original']} → {item['corrected']}" for item in corrections))
    if result["action"] == "answer":
        primary = result["primary_result"]
        st.markdown(f"<span style='background:#dbeafe;padding:4px 10px;border-radius:12px'><b>{primary['category']}</b></span>", unsafe_allow_html=True)
        st.success(primary["answer"])
        st.caption(f"Retrieved from {primary['faq_id']}: {primary['question']}")
    else:
        if result["action"] == "clarify":
            st.warning(result["message"])
        else:
            st.error(result["message"])
    if result.get("results"):
        top = result["results"][0]
        with st.expander("Score breakdown"):
            st.write({
                "Semantic cosine": round(top["semantic_score"], 4),
                "Word TF-IDF cosine": round(top["word_score"], 4),
                "Character TF-IDF cosine": round(top["character_score"], 4),
                "Hybrid similarity": round(top["hybrid_score"], 4),
                "Top-two margin": round(result["margin"], 4),
            })
            st.caption(result["decision_configuration_note"])
    if result["action"] == "clarify":
        st.markdown("**Choose a related FAQ or add detail:**")
        for suggestion in result["suggestions"]:
            key = f"clarify_{message_index}_{suggestion['faq_id']}"
            if st.button(f"{suggestion['category']}: {suggestion['question']}", key=key):
                queue_query(suggestion["question"])
    elif result["action"] == "answer" and result["suggestions"]:
        with st.expander("Related FAQs"):
            for suggestion in result["suggestions"]:
                st.write(f"- **{suggestion['faq_id']}** — {suggestion['question']}")


def render_helpdesk(assistant: CollegeHelpdeskAssistant) -> None:
    st.header("CampusIQ")
    st.subheader("Intelligent College Helpdesk Assistant")
    queries = demo_queries()
    labels = [
        ("Direct", "DEV-D01"), ("Heavy paraphrase", "DEV-P02"),
        ("Spelling mistake", "DEV-T01"), ("Out of scope", "DEV-O01"),
    ]
    columns = st.columns(4)
    for column, (label, query_id) in zip(columns, labels):
        if column.button(label, key=f"sample_{query_id}", use_container_width=True):
            queue_query(queries[query_id])
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    queued = st.session_state.pop("queued_query", None)
    prompt = st.chat_input("Ask a question about your college...", key="student_query")
    query = queued if queued is not None else prompt
    if query:
        st.session_state["messages"].append({"role": "user", "content": query})
        with st.spinner("Retrieving and evaluating the answer..."):
            result = assistant.ask(query, mode="hybrid")
        st.session_state["messages"].append({"role": "assistant", "content": result["message"], "result": result})
    for index, message in enumerate(st.session_state["messages"]):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.write(message["content"])
            else:
                render_result(message["result"], index)


def save_new_faq(form: dict[str, Any]) -> dict[str, Any]:
    kb_path = current_kb_path()
    policy_path = kb_path.with_name("demo_policy.json")
    if not policy_path.exists():
        policy_path = PROJECT_ROOT / "data" / "demo_policy.json"
    return add_faq(form, kb_path, policy_path=policy_path)


def render_kb_manager(assistant: CollegeHelpdeskAssistant) -> None:
    st.header("Knowledge Base Manager")
    success = st.session_state.pop("kb_success", None)
    if success:
        st.success(success)
    records = assistant.retriever.records
    st.caption(f"Next IDs are generated per category. Current total: {len(records)} FAQs.")
    with st.form("add_faq_form", clear_on_submit=True):
        category = st.selectbox("Category", CATEGORIES)
        question = st.text_input("Canonical question")
        answer = st.text_area("Answer retrieved for students")
        alternate_1 = st.text_input("Alternate question 1")
        alternate_2 = st.text_input("Alternate question 2")
        keyword_columns = st.columns(4)
        keywords = [column.text_input(f"Keyword {index}", key=f"keyword_{index}") for index, column in enumerate(keyword_columns, 1)]
        submitted = st.form_submit_button("Validate and add FAQ", type="primary")
    if submitted:
        candidate = {
            "id": next_faq_id(records, category),
            "category": category,
            "question": question,
            "answer": answer,
            "alternate_questions": [alternate_1, alternate_2],
            "keywords": keywords,
            "source": f"CampusIQ Demo Handbook - {category}",
            "updated_at": date.today().isoformat(),
        }
        try:
            added = save_new_faq(candidate)
        except (TypeError, ValueError, OSError) as error:
            st.error(str(error))
        else:
            get_cached_retriever.clear()
            st.session_state["kb_success"] = f"Added {added['id']} atomically and invalidated the retrieval cache."
            st.rerun()
    st.subheader("Active FAQs")
    search = st.text_input("Search questions and answers", key="kb_search")
    category_filter = st.selectbox("Filter category", ["All", *CATEGORIES], key="kb_category_filter")
    filtered = [
        record for record in records
        if (category_filter == "All" or record["category"] == category_filter)
        and search.casefold() in (record["question"] + " " + record["answer"]).casefold()
    ]
    st.dataframe(
        [{"ID": item["id"], "Category": item["category"], "Question": item["question"], "Updated": item["updated_at"]} for item in filtered],
        use_container_width=True, hide_index=True,
    )


def render_dashboard(assistant: CollegeHelpdeskAssistant) -> None:
    st.header("Evaluation Dashboard")
    summary_path = PROJECT_ROOT / "reports" / "results_summary.json"
    if not summary_path.exists():
        st.info("Final evaluation has not been run. No metrics are available.")
        return
    summary = read_json(summary_path)
    retrieval = summary["retrieval"]
    answerable = summary["answerable"]
    overall = summary["overall"]
    ambiguous = summary["ambiguous"]
    oos = summary["oos"]
    metrics = [
        ("Top-1 Accuracy", retrieval["top1_accuracy"]),
        ("Recall@3", retrieval["recall_at_3"]),
        ("MRR@3", retrieval["mrr_at_3"]),
        ("Category Accuracy", retrieval["category_accuracy"]),
        ("Answer Precision", overall["answer_precision"]),
        ("Answerable Coverage", answerable["coverage"]),
        ("Clarification Recall", ambiguous["clarification_recall"]),
        ("OOS Rejection Recall", oos["rejection_recall"]),
        ("OOS F1", oos["rejection_f1"]),
    ]
    for row_start in range(0, len(metrics), 3):
        columns = st.columns(3)
        for column, (label, value) in zip(columns, metrics[row_start:row_start + 3]):
            column.metric(label, metric(value))
    evaluated_hash = summary["metadata"]["knowledge_base_sha256"]
    st.code(f"Evaluated KB SHA-256: {evaluated_hash}", language=None)
    if assistant.kb_hash != evaluated_hash:
        st.warning("The current KB differs from the evaluated KB. Results refer to the original evaluated version, not the current additions.")
    st.subheader("Evaluation figures")
    for filename, caption in (
        ("model_comparison.png", "A–D retrieval comparison by query type"),
        ("recall_at_k.png", "Answerable retrieval recall at K"),
        ("threshold_tradeoff.png", "Development-only threshold calibration"),
        ("score_distribution.png", "Final-test similarity distributions"),
        ("action_confusion_matrix.png", "All 60 final-test decisions"),
    ):
        path = PROJECT_ROOT / "reports" / "figures" / filename
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)
    st.subheader("Model comparison")
    model_rows = []
    for name, values in summary["ablation"]["retrieval"].items():
        model_rows.append({
            "Model": name, "Top-1": values["top1_accuracy"], "Recall@3": values["recall_at_3"],
            "MRR@3": values["mrr_at_3"], "Category Accuracy": values["category_accuracy"],
        })
    st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)
    st.subheader("Error analysis and near misses")
    error_path = PROJECT_ROOT / "reports" / "error_analysis.csv"
    if error_path.exists():
        st.dataframe(pd.read_csv(error_path), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="CampusIQ", layout="wide")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("NLTK_DATA", str(PROJECT_ROOT / ".nltk_data"))
    assistant = get_assistant()
    with st.sidebar:
        st.title("CampusIQ status")
        st.metric("Total FAQs", len(assistant.retriever.records))
        counts = assistant.category_statistics()
        for category in CATEGORIES:
            st.write(f"**{category}:** {counts.get(category, 0)}")
        st.divider()
        st.write("**Active model:** all-MiniLM-L6-v2 (CPU)")
        st.write("**Mode:** Hybrid")
        st.write(f"**Answer threshold:** {assistant.config['confidence']['answer_threshold']:.2f}")
        st.write(f"**Rejection threshold:** {assistant.config['confidence']['reject_threshold']:.2f}")
        st.write(f"**Minimum margin:** {assistant.config['confidence']['minimum_score_margin']:.2f}")
        st.info(DISCLAIMER)
    helpdesk_tab, manager_tab, dashboard_tab = st.tabs(["Student Helpdesk", "Knowledge Base Manager", "Evaluation Dashboard"])
    with helpdesk_tab:
        render_helpdesk(assistant)
    with manager_tab:
        render_kb_manager(assistant)
    with dashboard_tab:
        render_dashboard(assistant)
    st.divider()
    st.caption("CampusIQ Demo College — " + DISCLAIMER)


if __name__ == "__main__":
    main()
