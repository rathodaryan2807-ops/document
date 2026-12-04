import io
import os
import re
from datetime import datetime
from typing import List, Dict, Any

import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import fitz  # PyMuPDF: render scanned PDF pages for OCR
except ImportError:
    fitz = None

st.set_page_config(page_title="DocMind AI", page_icon="📚", layout="wide")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Default Groq chat model; override it with GROQ_MODEL in Streamlit Secrets.
try:
    MODEL_NAME = st.secrets.get("GROQ_MODEL", os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"))
except Exception:
    MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

st.markdown("""
<style>
.main-header {font-size:2.25rem;font-weight:800;letter-spacing:-.03em}
.sub-header {color:#6b7280;margin-top:-.6rem}
.source-card {border:1px solid rgba(128,128,128,.3);border-radius:10px;padding:12px;margin:8px 0}
.small-muted {color:#6b7280;font-size:.88rem}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📚 DocMind AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Your AI-powered document research assistant — upload, ask, compare, summarize, and learn.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Settings")
    try:
        saved_groq_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
    except Exception:
        saved_groq_key = os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=saved_groq_key,
        help="Paste your Groq API key, or store GROQ_API_KEY in Streamlit Secrets. Never share it publicly.",
    )
    st.caption(f"Groq model: `{MODEL_NAME}`")
    st.caption(f"API endpoint: `{GROQ_BASE_URL}`")
    if not api_key:
        st.warning("Add GROQ_API_KEY in Streamlit Secrets to use chat, summaries, quizzes, and comparisons.")
    st.divider()
    st.markdown("**Features**")
    st.markdown("• Multiple PDF upload\n• Document comparison\n• Chat history\n• Smart summaries\n• MCQ quiz generator\n• Page citations\n• PDF/Word export\n• Scanned PDF OCR (vision-capable model required)")
    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_chunks" not in st.session_state:
    st.session_state.doc_chunks = []
if "doc_names" not in st.session_state:
    st.session_state.doc_names = []

def groq_client():
    if not api_key:
        return None
    if OpenAI is None:
        raise RuntimeError("OpenAI SDK is missing. Install the updated requirements.txt.")
    return OpenAI(base_url=GROQ_BASE_URL, api_key=api_key, timeout=180.0)


def ask_groq(prompt: str, images=None, model: str = None) -> str:
    client = groq_client()
    if client is None:
        raise RuntimeError("Add your Groq API key in the sidebar or Streamlit secrets.")

    user_content = [{"type": "text", "text": prompt}]
    if images:
        import base64
        for image in images:
            image_buffer = io.BytesIO()
            image.save(image_buffer, format="PNG")
            encoded = base64.b64encode(image_buffer.getvalue()).decode("utf-8")
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            })

    response = client.chat.completions.create(
        model=model or MODEL_NAME,
        messages=[{"role": "user", "content": user_content if images else prompt}],
    )
    result = response.choices[0].message.content
    if not result:
        raise RuntimeError("Groq returned an empty response.")
    return result.strip()

def extract_pdf_pages(uploaded_file, allow_ocr: bool) -> List[Dict[str, Any]]:
    raw = uploaded_file.getvalue()
    filename = uploaded_file.name
    pages = []
    try:
        reader = PdfReader(io.BytesIO(raw))
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                txt = (page.extract_text(extraction_mode="layout") or "").strip()
            except TypeError:
                txt = (page.extract_text() or "").strip()
            if txt:
                pages.append({"file": filename, "page": page_num, "text": txt, "ocr": False})
    except Exception as exc:
        st.warning(f"Could not read text layer in {filename}: {exc}")

    # If the PDF has no useful text layer, optionally OCR a limited number of pages with Groq vision.
    extracted_chars = sum(len(p["text"]) for p in pages)
    if allow_ocr and extracted_chars < 80:
        if not api_key:
            st.warning(f"{filename} appears scanned. Add a Groq API key to OCR it.")
            return pages
        if fitz is None:
            st.warning("Scanned PDF OCR requires PyMuPDF. Check requirements.txt.")
            return pages
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
            max_pages = min(len(doc), 30)
            st.info(f"Using Groq OCR for {filename} ({max_pages} pages max). This may use API quota.")
            progress = st.progress(0, text=f"OCR: {filename}")
            for i in range(max_pages):
                pix = doc.load_page(i).get_pixmap(matrix=fitz.Matrix(1.4, 1.4), alpha=False)
                from PIL import Image
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                prompt = (
                    "Transcribe all readable text in this document page as faithfully as possible. "
                    "Preserve headings, lists, numbers, and tables in plain text. Do not summarize. "
                    "If no readable text exists, return an empty string."
                )
                vision_model = os.getenv("GROQ_VISION_MODEL", "")
                if not vision_model:
                    try:
                        vision_model = st.secrets.get("GROQ_VISION_MODEL", "")
                    except Exception:
                        vision_model = ""
                if not vision_model:
                    raise RuntimeError("Set GROQ_VISION_MODEL to a vision-capable Groq model before using OCR.")
                text = ask_groq(prompt, images=[image], model=vision_model)
                if text.strip():
                    pages.append({"file": filename, "page": i + 1, "text": text.strip(), "ocr": True})
                progress.progress((i + 1) / max_pages, text=f"OCR page {i+1}/{max_pages}")
            progress.empty()
            doc.close()
        except Exception as exc:
            st.warning(f"Groq OCR failed for {filename}: {exc}")
    return pages

def split_pages_into_chunks(pages: List[Dict[str, Any]], chunk_size: int = 2200, overlap: int = 280):
    """Split each PDF page independently so every passage keeps an accurate page citation."""
    chunks = []
    for page in pages:
        text = re.sub(r"[ \t]+", " ", page["text"]).strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            part = text[start:end].strip()
            if part:
                chunks.append({
                    "file": page["file"], "page": page["page"], "text": part,
                    "ocr": page.get("ocr", False)
                })
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


QUERY_EXPANSIONS = {
    "candidate personal details": (
        "candidate applicant personal information profile name full name date of birth DOB "
        "age address contact mobile phone email father's name mother's name category "
        "nationality education qualification"
    ),
    "personal details": (
        "name full name date of birth DOB age address contact mobile phone email "
        "father mother qualification education"
    ),
    "contact details": "phone mobile number email address correspondence",
    "qualification": "education degree university college passing year marks percentage",
}


def _expanded_query(question: str) -> str:
    normalized = re.sub(r"\s+", " ", question.lower()).strip()
    additions = [expansion for phrase, expansion in QUERY_EXPANSIONS.items() if phrase in normalized]
    return question + (" " + " ".join(additions) if additions else "")


def retrieve(question: str, chunks: List[Dict[str, Any]], top_k: int = 10):
    """Hybrid retrieval using word TF-IDF, character n-grams, and lexical overlap."""
    if not chunks or not question.strip():
        return []
    corpus = [c["text"] for c in chunks]
    query = _expanded_query(question)
    try:
        import numpy as np

        word_vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
            max_features=50000, token_pattern=r"(?u)\b[\w@.+-]+\b"
        )
        word_matrix = word_vectorizer.fit_transform(corpus + [query])
        word_scores = cosine_similarity(word_matrix[-1], word_matrix[:-1]).ravel()

        char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), lowercase=True,
            sublinear_tf=True, max_features=60000
        )
        char_matrix = char_vectorizer.fit_transform(corpus + [question])
        char_scores = cosine_similarity(char_matrix[-1], char_matrix[:-1]).ravel()

        query_terms = {t for t in re.findall(r"[\w@.+-]+", query.lower()) if len(t) > 1}
        overlap_scores = []
        for passage in corpus:
            passage_terms = set(re.findall(r"[\w@.+-]+", passage.lower()))
            overlap_scores.append(len(query_terms & passage_terms) / max(1, len(query_terms)))

        combined = 0.55 * word_scores + 0.25 * char_scores + 0.20 * np.asarray(overlap_scores)
        ranked = combined.argsort()[::-1]
        results, page_counts = [], {}
        for idx in ranked:
            score = float(combined[idx])
            if score <= 0:
                continue
            item = dict(chunks[int(idx)], score=score)
            key = (item["file"], item["page"])
            if page_counts.get(key, 0) >= 2:
                continue
            page_counts[key] = page_counts.get(key, 0) + 1
            results.append(item)
            if len(results) >= top_k:
                break
        return results
    except ValueError:
        return []

def format_sources(sources):
    if not sources:
        return "No matching source passages were found."
    out = []
    for s in sources:
        marker = " (OCR)" if s.get("ocr") else ""
        out.append(f"[{s['file']}, page {s['page']}{marker}]\n{s['text']}")
    return "\n\n".join(out)

def generate_answer(question, sources):
    context = format_sources(sources)
    prompt = f"""You are DocMind AI, a helpful document research assistant.

CORE RULES:
1. Answer the user's likely intent directly. Do NOT ask the user to identify an item or clarify a broad request when the excerpts provide enough context to make a useful answer.
2. If the user asks for details, personal details, candidate details, form details, or a summary of an application form, extract ALL relevant fields visible in the supplied excerpts. Do not choose only one item.
3. Present extracted information in a clear table with columns: Field, Value, Source. Include every field actually present in the excerpts, such as name, date of birth, contact details, address, category, education, application/post details, and other form fields when present.
4. If a field is not shown in the supplied excerpts, write "Not found in the provided pages". Never invent or infer personal information.
5. If the excerpts cover only part of the PDF, answer from those pages and clearly say which pages were available; do not imply that the entire document was checked.
6. Use ONLY the source excerpts. Cite each extracted item using [filename, page N]. Preserve the wording and labels used in the document.
7. If the user's wording is genuinely unclear and the excerpts do not reveal a likely task, provide a short useful description of what the excerpts contain, then ask ONE specific follow-up question.

SOURCE EXCERPTS:
{context}

USER QUESTION:
{question}

Now provide the most useful direct answer possible. Do not begin with "I'm not sure what you're asking for" if the request can reasonably be interpreted from the document context.
"""
    client = groq_client()
    if client is None:
        raise RuntimeError("Add your Groq API key in the sidebar or Streamlit secrets.")
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are DocMind AI. Follow the document-grounding and direct-answer rules. Never invent source details."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    result = response.choices[0].message.content
    if not result:
        raise RuntimeError("Groq returned an empty response.")
    return result.strip()


def summarize_chunks(chunks: List[Dict[str, Any]], style: str) -> str:
    """Summarize all selected passages in batches, then combine the intermediate notes."""
    if not chunks:
        raise ValueError("No readable text was extracted from the selected PDF(s).")
    notes = []
    batch_size = 8
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset:offset + batch_size]
        prompt = f"""You are DocMind AI. Create concise {style.lower()} notes from ONLY these PDF passages.
Preserve terminology, facts, definitions, names, dates, figures, and qualifications.
Do not add outside knowledge. Cite factual points as [filename, page N].
If a detail is absent, do not guess.

PASSAGES:
{format_sources(batch)}
"""
        notes.append(ask_groq(prompt))
    if len(notes) == 1:
        return notes[0]
    combine_prompt = f"""Combine these passage-by-passage notes into one coherent {style.lower()}.
Retain important facts, headings, definitions, numbers, exceptions, and page citations.
Remove repetition without discarding distinct information. Do not add outside facts.

NOTES:
{chr(10).join(notes)}
"""
    return ask_groq(combine_prompt)


def evenly_sample(items, limit: int):
    if len(items) <= limit:
        return items
    indexes = sorted(set(round(i * (len(items) - 1) / (limit - 1)) for i in range(limit)))
    return [items[i] for i in indexes]


def create_report_pdf(title: str, body: str, sources: List[Dict[str, Any]]):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib import colors
    from xml.sax.saxutils import escape

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=42, leftMargin=42, topMargin=48, bottomMargin=42)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_LEFT, textColor=colors.HexColor("#243b53")))
    styles.add(ParagraphStyle(name="BodyCustom", parent=styles["BodyText"], leading=15, spaceAfter=8))
    story = [Paragraph(escape(title), styles["ReportTitle"]), Spacer(1, 12)]
    for para in body.split("\n"):
        if para.strip():
            story.append(Paragraph(escape(para).replace("&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>"), styles["BodyCustom"]))
        else:
            story.append(Spacer(1, 6))
    if sources:
        story += [Spacer(1, 12), Paragraph("Retrieved source passages", styles["Heading2"])]
        for s in sources:
            story.append(Paragraph(escape(f"{s['file']} — page {s['page']}"), styles["Heading3"]))
            story.append(Paragraph(escape(s["text"][:1200]), styles["BodyCustom"]))
    doc.build(story)
    return buffer.getvalue()

def create_report_docx(title: str, body: str, sources: List[Dict[str, Any]]):
    from docx import Document
    from docx.shared import Inches
    doc = Document()
    doc.add_heading(title, 0)
    doc.add_paragraph(f"Generated by DocMind AI on {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    for para in body.split("\n"):
        if para.strip():
            doc.add_paragraph(para)
    if sources:
        doc.add_heading("Retrieved source passages", level=1)
        for s in sources:
            doc.add_heading(f"{s['file']} — page {s['page']}", level=2)
            doc.add_paragraph(s["text"][:2500])
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()

uploaded_files = st.file_uploader(
    "📄 Upload one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload several PDFs to search across them and compare their content.",
)

ocr_enabled = st.checkbox(
    "Enable OCR for scanned/image-based PDFs (requires a vision-capable Groq model)",
    value=False,
    help="Set GROQ_VISION_MODEL in Streamlit Secrets before enabling OCR. The default text model may not accept images."
)

if uploaded_files:
    fingerprint = ([(f.name, len(f.getvalue())) for f in uploaded_files], ocr_enabled)
    if st.session_state.get("loaded_fingerprint") != fingerprint:
        with st.spinner("Reading PDFs and preparing searchable passages..."):
            all_pages = []
            for f in uploaded_files:
                all_pages.extend(extract_pdf_pages(f, ocr_enabled))
            st.session_state.doc_chunks = split_pages_into_chunks(all_pages)
            st.session_state.doc_names = [f.name for f in uploaded_files]
            st.session_state.loaded_fingerprint = fingerprint
            st.session_state.last_answer = ""
            st.session_state.last_sources = []
    st.success(f"Loaded {len(st.session_state.doc_names)} PDF(s) and {len(st.session_state.doc_chunks)} searchable passages.")
    with st.expander("📚 Documents loaded"):
        for name in st.session_state.doc_names:
            st.write(f"• {name}")
else:
    st.session_state.doc_chunks = []
    st.session_state.doc_names = []
    st.session_state.loaded_fingerprint = None

if not st.session_state.doc_chunks:
    st.info("Upload one or more PDFs to begin. For scanned PDFs, enable OCR and configure GROQ_VISION_MODEL with a vision-capable Groq model.")
    st.stop()

tab_chat, tab_summary, tab_quiz, tab_compare, tab_history = st.tabs([
    "💬 Ask documents", "📝 Smart summary", "🧠 Quiz generator", "⚖️ Compare PDFs", "🕘 Chat history"
])

with tab_chat:
    st.subheader("Ask questions with source citations")
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item.get("sources"):
                with st.expander("Sources"):
                    for src in item["sources"]:
                        st.caption(f"{src['file']} — page {src['page']}")
                        st.write(src["text"][:700])
    question = st.text_input("Your question", key="question_input", placeholder="e.g. What are the key findings across these documents?")
    col1, col2 = st.columns([1, 3])
    with col1:
        answer_button = st.button("Ask AI", type="primary", use_container_width=True)
    with col2:
        st.caption("Answers are grounded in retrieved passages. Verify important details against the original PDF.")
    if answer_button and question.strip():
        with st.spinner("Searching documents and generating an answer..."):
            sources = retrieve(question.strip(), st.session_state.doc_chunks, top_k=18)
            try:
                if not sources:
                    answer = (
                        "I couldn't find a matching passage in the extracted PDF text. "
                        "Try a shorter phrase, a person's name, or an exact heading from the document. "
                        "If this is a scanned PDF, configure OCR with a vision-capable Groq model."
                    )
                elif not api_key:
                    answer = "Groq API key not configured. Closest matching passages:\n\n" + format_sources(sources)
                else:
                    answer = generate_answer(question.strip(), sources)
            except Exception as exc:
                answer = "Groq answer generation failed; showing the closest retrieved passages instead.\n\n" + format_sources(sources) + f"\n\n**Groq error:** {exc}"
            st.session_state.chat_history.append({"role": "user", "content": question.strip(), "sources": []})
            st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": sources})
            st.session_state.last_answer = answer
            st.session_state.last_sources = sources
            st.rerun()
    if st.session_state.get("last_answer"):
        st.divider()
        st.subheader("Export latest answer")
        c1, c2 = st.columns(2)
        with c1:
            try:
                pdf_data = create_report_pdf("DocMind AI — Answer Report", st.session_state.last_answer, st.session_state.get("last_sources", []))
                st.download_button("⬇️ Download PDF report", data=pdf_data, file_name="docmind_answer_report.pdf", mime="application/pdf", use_container_width=True)
            except Exception as exc:
                st.warning(f"PDF export unavailable: {exc}")
        with c2:
            try:
                docx_data = create_report_docx("DocMind AI — Answer Report", st.session_state.last_answer, st.session_state.get("last_sources", []))
                st.download_button("⬇️ Download Word report", data=docx_data, file_name="docmind_answer_report.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True)
            except Exception as exc:
                st.warning(f"Word export unavailable: {exc}")

with tab_summary:
    st.subheader("Generate a smart summary")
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
