
Focus: {compare_focus or 'main ideas, evidence, conclusions, and differences'}

DOCUMENT A:
{format_sources(left_sample)}

DOCUMENT B:
{format_sources(right_sample)}
"""
            try:
                with st.spinner("Comparing documents..."):
                    st.session_state.compare_result = ask_gemini(prompt)
                    st.session_state.compare_sources = (
                        left_sample + right_sample
                    )
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")

        if st.session_state.compare_result:
            st.markdown(st.session_state.compare_result)
            try:
                st.download_button(
                    "Download comparison Word",
                    create_report_docx(
                        "DocMind AI — Document Comparison",
                        st.session_state.compare_result,
                        st.session_state.compare_sources,
                    ),
                    "docmind_comparison.docx",
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            except Exception as exc:
                st.caption(f"Word export unavailable: {exc}")


# ---------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------
with tab_history:
    st.subheader("Saved in this session")
    st.caption(
        "Chat history is kept in this browser session while the Streamlit "
        "session remains active. It is not a permanent database."
    )

    if not st.session_state.chat_history:
        st.info("Your questions and answers will appear here.")
    else:
        for idx in range(0, len(st.session_state.chat_history), 2):
            user_item = st.session_state.chat_history[idx]
            assistant_item = (
                st.session_state.chat_history[idx + 1]
                if idx + 1 < len(st.session_state.chat_history)
                else None
            )

            with st.expander(user_item["content"][:100] or "Question"):
                st.markdown("**Question**")
                st.write(user_item["content"])

                if assistant_item:
                    st.markdown("**Answer**")
                    st.markdown(assistant_item["content"])

                    if assistant_item.get("sources"):
                        st.markdown("**Sources**")
                        for source in assistant_item["sources"]:
                            st.caption(
                                f"{source['file']} — page {source['page']}"
                            )

        history_text = "\n\n".join(
            (
                "QUESTION: " + item["content"]
                if item["role"] == "user"
                else "ANSWER: " + item["content"]
            )
            for item in st.session_state.chat_history
        )

        try:
            st.download_button(
                "Download chat history (Word)",
                create_report_docx(
                    "DocMind AI — Chat History", history_text, []
                ),
                "docmind_chat_history.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        except Exception as exc:
            st.caption(f"History export unavailable: {exc}")


# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------
st.divider()
st.caption(
    "Privacy note: uploaded PDFs are processed by this Streamlit app. "
    "When Gemini features are used, relevant extracted text (and scanned "
    "page images for OCR) are sent to Google's Gemini API. Avoid uploading "
    "confidential documents unless permitted."
)

