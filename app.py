    selected_summary_doc = st.selectbox("Document to summarize", ["All uploaded PDFs"] + st.session_state.doc_names, key="summary_doc")
    summary_style = st.selectbox("Summary style", ["Executive summary", "Detailed notes", "Key points for revision"], key="summary_style")
    if st.button("✨ Generate summary", type="primary"):
        chosen = st.session_state.doc_chunks if selected_summary_doc == "All uploaded PDFs" else [c for c in st.session_state.doc_chunks if c["file"] == selected_summary_doc]
        try:
            if not chosen:
                st.error("No readable text was extracted from this selection. If it is scanned, enable OCR with a vision-capable Groq model.")
            else:
                with st.spinner(f"Summarizing all {len(chosen)} passages in batches..."):
                    summary = summarize_chunks(chosen, summary_style)
                st.session_state.summary_result = summary
                st.session_state.summary_sources = chosen
        except Exception as exc:
            st.error(f"Summary failed: {exc}")
    if st.session_state.get("summary_result"):
        st.markdown(st.session_state.summary_result)
        s1, s2 = st.columns(2)
        with s1:
            try:
                st.download_button("Download summary PDF", create_report_pdf("DocMind AI — Summary", st.session_state.summary_result, st.session_state.get("summary_sources", [])), "docmind_summary.pdf", "application/pdf")
            except Exception as exc:
                st.caption(f"PDF export unavailable: {exc}")
        with s2:
            try:
                st.download_button("Download summary Word", create_report_docx("DocMind AI — Summary", st.session_state.summary_result, st.session_state.get("summary_sources", [])), "docmind_summary.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            except Exception as exc:
                st.caption(f"Word export unavailable: {exc}")

with tab_quiz:
    st.subheader("Create MCQs from your PDFs")
    quiz_doc = st.selectbox("Quiz source", ["All uploaded PDFs"] + st.session_state.doc_names, key="quiz_doc")
    quiz_count = st.slider("Number of questions", min_value=5, max_value=20, value=10, step=5)
    quiz_difficulty = st.selectbox("Difficulty", ["Mixed", "Easy", "Medium", "Hard"])
    if st.button("🧠 Generate quiz", type="primary"):
        chosen = st.session_state.doc_chunks if quiz_doc == "All uploaded PDFs" else [c for c in st.session_state.doc_chunks if c["file"] == quiz_doc]
        sample = evenly_sample(chosen, 24)
        prompt = f"""Create exactly {quiz_count} multiple-choice questions at {quiz_difficulty.lower()} difficulty from the source excerpts.
For each question provide four options A-D, one correct answer, and a one-sentence explanation with citation [filename, page N].
Do not use information absent from the excerpts. Format each question clearly in Markdown and put the answer after the options.

SOURCE EXCERPTS:
{format_sources(sample)}
"""
        try:
            with st.spinner("Building your quiz..."):
                st.session_state.quiz_result = ask_groq(prompt)
                st.session_state.quiz_sources = sample
        except Exception as exc:
            st.error(f"Quiz generation failed: {exc}")
    if st.session_state.get("quiz_result"):
        st.markdown(st.session_state.quiz_result)
        try:
            st.download_button("Download quiz as Word", create_report_docx("DocMind AI — Quiz", st.session_state.quiz_result, st.session_state.get("quiz_sources", [])), "docmind_quiz.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        except Exception as exc:
            st.caption(f"Word export unavailable: {exc}")

with tab_compare:
    st.subheader("Compare two uploaded PDFs")
    if len(st.session_state.doc_names) < 2:
        st.info("Upload at least two PDFs to use document comparison.")
    else:
        left_doc = st.selectbox("First document", st.session_state.doc_names, index=0, key="compare_left")
        right_default = 1 if len(st.session_state.doc_names) > 1 else 0
        right_doc = st.selectbox("Second document", st.session_state.doc_names, index=right_default, key="compare_right")
        compare_focus = st.text_input("Comparison focus (optional)", placeholder="e.g. methods, conclusions, dates, pros and cons")
        if st.button("⚖️ Compare documents", type="primary"):
            left_chunks = [c for c in st.session_state.doc_chunks if c["file"] == left_doc]
            right_chunks = [c for c in st.session_state.doc_chunks if c["file"] == right_doc]
            def sample_doc(chunks):
                return evenly_sample(chunks, 16)
            prompt = f"""Compare these two documents fairly and clearly. Cover common themes, differences, contradictions if supported, and practical takeaways. Cite claims as [filename, page N]. Do not assume that a missing detail means it is false.
Focus: {compare_focus or 'main ideas, evidence, conclusions, and differences'}

DOCUMENT A:
{format_sources(sample_doc(left_chunks))}

DOCUMENT B:
{format_sources(sample_doc(right_chunks))}
"""
            try:
                with st.spinner("Comparing documents..."):
                    st.session_state.compare_result = ask_groq(prompt)
                    st.session_state.compare_sources = sample_doc(left_chunks) + sample_doc(right_chunks)
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")
        if st.session_state.get("compare_result"):
            st.markdown(st.session_state.compare_result)
            try:
                st.download_button("Download comparison Word", create_report_docx("DocMind AI — Document Comparison", st.session_state.compare_result, st.session_state.get("compare_sources", [])), "docmind_comparison.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            except Exception as exc:
                st.caption(f"Word export unavailable: {exc}")

with tab_history:
    st.subheader("Saved in this session")
    st.caption("Chat history is kept in this browser session while the Streamlit session remains active. It is not a permanent database.")
    if not st.session_state.chat_history:
        st.info("Your questions and answers will appear here.")
    else:
        for idx in range(0, len(st.session_state.chat_history), 2):
            user_item = st.session_state.chat_history[idx]
            assistant_item = st.session_state.chat_history[idx + 1] if idx + 1 < len(st.session_state.chat_history) else None
            with st.expander(user_item["content"][:100] or "Question"):
                st.markdown("**Question**")
                st.write(user_item["content"])
                if assistant_item:
                    st.markdown("**Answer**")
                    st.markdown(assistant_item["content"])
                    if assistant_item.get("sources"):
                        st.markdown("**Sources**")
                        for src in assistant_item["sources"]:
                            st.caption(f"{src['file']} — page {src['page']}")
        history_text = "\n\n".join(
            ("QUESTION: " + item["content"] if item["role"] == "user" else "ANSWER: " + item["content"])
            for item in st.session_state.chat_history
        )
        try:
            st.download_button("Download chat history (Word)", create_report_docx("DocMind AI — Chat History", history_text, []), "docmind_chat_history.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        except Exception as exc:
            st.caption(f"History export unavailable: {exc}")

st.divider()
st.caption("Privacy note: uploaded PDFs are processed by this Streamlit app. When Groq AI features are used, relevant extracted PDF text is sent to Groq's API. Scanned page images are sent only if OCR is enabled. Avoid uploading confidential documents unless permitted.")
