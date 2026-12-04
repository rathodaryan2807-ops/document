import io
import json
import os
import re
import time
from datetime import datetime
from typing import List, Dict, Any, Optional

import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai
except ImportError:
    genai = None

try:
    import fitz  # PyMuPDF: render scanned PDF pages for Gemini-based OCR
except ImportError:
    fitz = None


# ---------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------
st.set_page_config(page_title="DocMind AI", page_icon="📚", layout="wide")

# Keep the model configurable so it can be changed without editing code.
# Set GEMINI_MODEL in Streamlit Secrets or environment variables if needed.
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MAX_API_ATTEMPTS = 3

st.markdown(
    """
    <style>
    .main-header {font-size:2.25rem;font-weight:800;letter-spacing:-.03em}
    .sub-header {color:#6b7280;margin-top:-.6rem}
    .source-card {border:1px solid rgba(128,128,128,.3);border-radius:10px;padding:12px;margin:8px 0}
    .small-muted {color:#6b7280;font-size:.88rem}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">📚 DocMind AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Your AI-powered document research assistant — '
    'upload, ask, compare, summarize, and learn.</div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
DEFAULT_STATE = {
    "chat_history": [],
    "doc_chunks": [],
    "doc_names": [],
    "last_answer": "",
    "last_sources": [],
    "summary_result": "",
    "summary_sources": [],
    "quiz_result": "",
    "quiz_sources": [],
    "quiz_data": None,
    "quiz_submitted": False,
    "compare_result": "",
    "compare_sources": [],
}
for key, default_value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


# ---------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    try:
        saved_api_key = st.secrets.get(
            "GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", "")
        )
    except Exception:
        saved_api_key = os.getenv("GEMINI_API_KEY", "")

    api_key = st.text_input(
        "Google Gemini API key",
        type="password",
        value=saved_api_key,
        help="Create a key at https://aistudio.google.com/apikey. Keep it private.",
    )

    st.caption(f"Gemini model: `{MODEL_NAME}`")
    st.caption(f"Automatic retry: up to {MAX_API_ATTEMPTS} attempts")
    st.divider()
    st.markdown("**Features**")
    st.markdown(
        "• Multiple PDF upload\n"
        "• Document comparison\n"
        "• Chat history\n"
        "• Smart summaries\n"
        "• MCQ quiz generator with scoring\n"
        "• Page citations\n"
        "• PDF/Word export\n"
        "• Scanned PDF OCR"
    )

    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.last_answer = ""
        st.session_state.last_sources = []
        st.rerun()


# ---------------------------------------------------------------------
# Gemini API helpers
# ---------------------------------------------------------------------
def gemini_client():
    if not api_key:
        return None
    if genai is None:
        raise RuntimeError(
            "Google GenAI package is missing. Install the packages in requirements.txt."
        )
    return genai.Client(api_key=api_key)


def get_error_status(exc: Exception) -> Optional[int]:
    """Read an HTTP/API status from common Google GenAI exception attributes."""
    for attr in ("code", "status_code", "http_status", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            match = re.search(r"\b(429|500|502|503|504)\b", value)
            if match:
                return int(match.group(1))

    match = re.search(r"\b(429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def is_transient_error(exc: Exception) -> bool:
    status = get_error_status(exc)
    if status in (429, 500, 502, 503, 504):
        return True

    message = str(exc).lower()
    transient_phrases = (
        "temporarily unavailable",
        "high demand",
        "overloaded",
        "resource exhausted",
        "rate limit",
        "too many requests",
        "server error",
        "service unavailable",
        "deadline exceeded",
        "timed out",
        "timeout",
    )
    return any(phrase in message for phrase in transient_phrases)


def ask_gemini(prompt: str, images=None) -> str:
    client = gemini_client()
    if client is None:
        raise RuntimeError(
            "Add your Gemini API key in the sidebar or Streamlit Secrets."
        )

    contents = [prompt]
    if images:
        contents.extend(images)

    last_error = None
    for attempt in range(MAX_API_ATTEMPTS):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
            )
            result = getattr(response, "text", None)
            if not result or not result.strip():
                raise RuntimeError("Gemini returned an empty response.")
            return result.strip()

        except Exception as exc:
            last_error = exc
            if not is_transient_error(exc) or attempt == MAX_API_ATTEMPTS - 1:
                break

            # Exponential backoff: 2 seconds, then 4 seconds.
            wait_seconds = 2 ** (attempt + 1)
            time.sleep(wait_seconds)

    status = get_error_status(last_error) if last_error else None
    if status == 503:
        raise RuntimeError(
            "Gemini is temporarily overloaded (503). The app retried "
            f"{MAX_API_ATTEMPTS} times. Please wait a few minutes and try again. "
            "Your uploaded PDFs remain loaded in this session."
        ) from last_error
    if status == 429:
        raise RuntimeError(
            "Gemini API rate limit or quota reached (429). Check your API quota "
            "and billing/project limits, then try again."
        ) from last_error
    raise RuntimeError(f"Gemini request failed: {last_error}") from last_error


def generate_answer(question: str, sources: List[Dict[str, Any]]) -> str:
    context = format_sources(sources)
    prompt = f"""You are DocMind AI, a careful document research assistant.
Answer the user's question using ONLY the source excerpts below. If the excerpts
do not contain enough evidence, say so clearly.
Cite every important claim using [filename, page N]. Do not invent page numbers
or facts. Be clear and structured.

SOURCE EXCERPTS:
{context}

USER QUESTION:
{question}
"""
    return ask_gemini(prompt)


# ---------------------------------------------------------------------
# PDF extraction, OCR, chunking, and retrieval
# ---------------------------------------------------------------------
def extract_pdf_pages(uploaded_file, allow_ocr: bool) -> List[Dict[str, Any]]:
    raw = uploaded_file.getvalue()
    filename = uploaded_file.name
    pages: List[Dict[str, Any]] = []

    try:
        reader = PdfReader(io.BytesIO(raw))
        for page_num, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(
                    {
                        "file": filename,
                        "page": page_num,
                        "text": txt,
                        "ocr": False,
                    }
                )
    except Exception as exc:
        st.warning(f"Could not read the text layer in {filename}: {exc}")

    extracted_chars = sum(len(page["text"]) for page in pages)

    if allow_ocr and extracted_chars < 80:
        if not api_key:
            st.warning(
                f"{filename} appears scanned. Add a Gemini API key to OCR it."
            )
            return pages
        if fitz is None:
            st.warning("Scanned PDF OCR requires PyMuPDF. Check requirements.txt.")
            return pages

        doc = None
        progress = None
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
            max_pages = min(len(doc), 30)
            st.info(
                f"Using Gemini OCR for {filename} ({max_pages} pages maximum). "
                "This sends rendered page images to Google's API."
            )
            progress = st.progress(0, text=f"OCR: {filename}")

            from PIL import Image

            for i in range(max_pages):
                pix = doc.load_page(i).get_pixmap(
                    matrix=fitz.Matrix(1.4, 1.4), alpha=False
                )
                image_obj = Image.open(io.BytesIO(pix.tobytes("png")))
                prompt = (
                    "Transcribe all readable text in this document page as "
                    "faithfully as possible. Preserve headings, lists, numbers, "
                    "and tables in plain text. Do not summarize. If no readable "
                    "text exists, return an empty string."
                )
                page_text = ask_gemini(prompt, images=[image_obj])
                if page_text.strip():
                    # Replace any sparse text-layer page with OCR text for that page.
                    pages = [
                        p for p in pages
                        if not (p["file"] == filename and p["page"] == i + 1)
                    ]
                    pages.append(
                        {
                            "file": filename,
                            "page": i + 1,
                            "text": page_text.strip(),
                            "ocr": True,
                        }
                    )
                progress.progress(
                    (i + 1) / max_pages, text=f"OCR page {i + 1}/{max_pages}"
                )
        except Exception as exc:
            st.warning(f"Gemini OCR failed for {filename}: {exc}")
        finally:
            if progress is not None:
                progress.empty()
            if doc is not None:
                doc.close()

    return sorted(pages, key=lambda p: (p["file"], p["page"]))


def split_pages_into_chunks(
    pages: List[Dict[str, Any]], chunk_size: int = 1400, overlap: int = 180
):
    chunks = []
    for page in pages:
        text_value = re.sub(r"\s+", " ", page["text"]).strip()
        if not text_value:
            continue

        start = 0
        while start < len(text_value):
            end = min(len(text_value), start + chunk_size)
            chunks.append(
                {
                    "file": page["file"],
                    "page": page["page"],
                    "text": text_value[start:end],
                    "ocr": page.get("ocr", False),
                }
            )
            if end >= len(text_value):
                break
            start = max(end - overlap, start + 1)

    return chunks


def retrieve(
    question: str, chunks: List[Dict[str, Any]], top_k: int = 5
):
    if not chunks:
        return []

    corpus = [chunk["text"] for chunk in chunks]
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english", max_features=30000
        )
        matrix = vectorizer.fit_transform(corpus + [question])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        ranked = scores.argsort()[::-1][: min(top_k, len(chunks))]
        return [
            dict(chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]
    except ValueError:
        return []



# ---------------------------------------------------------------------
# Offline fallbacks (work without Gemini when the API is unavailable)
# ---------------------------------------------------------------------
def local_summary(chunks: List[Dict[str, Any]], max_points: int = 12) -> str:
    """Create an extractive, source-cited summary using local TF-IDF only."""
    sentences = []
    for chunk in chunks:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.get("text", "")):
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if len(sentence.split()) >= 7:
                sentences.append((sentence, chunk))
    if not sentences:
        return "स्थानीय सारांश नहीं बन सका: PDF में पर्याप्त पढ़ने योग्य टेक्स्ट नहीं मिला।"

    texts = [item[0] for item in sentences]
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=12000)
        matrix = vectorizer.fit_transform(texts)
        scores = matrix.sum(axis=1).A1
        ranked = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)
    except ValueError:
        ranked = list(range(len(texts)))

    chosen, seen = [], set()
    for idx in ranked:
        sentence, chunk = sentences[idx]
        normalized = sentence.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        chosen.append((sentence, chunk))
        if len(chosen) >= max_points:
            break

    lines = [
        "### स्थानीय सारांश (Gemini उपलब्ध नहीं था)",
        "",
        "यह सारांश PDF के उपलब्ध टेक्स्ट से TF-IDF के आधार पर चुने गए महत्वपूर्ण वाक्यों का संकलन है; यह AI द्वारा तैयार व्याख्यात्मक सारांश नहीं है।",
        "",
    ]
    for sentence, chunk in chosen:
        lines.append(
            f"- {sentence} [{chunk.get('file', 'PDF')}, page {chunk.get('page', '?')}]"
        )
    return "\n".join(lines)


def local_quiz(chunks: List[Dict[str, Any]], count: int = 10) -> Dict[str, Any]:
    """Build basic offline fill-in-the-blank MCQs from statements in the PDFs."""
    stop = {
        "about", "after", "again", "against", "also", "among", "because",
        "before", "being", "between", "could", "does", "during", "each",
        "from", "have", "having", "into", "more", "most", "other", "over",
        "same", "such", "than", "that", "their", "there", "these", "they",
        "this", "those", "through", "under", "using", "very", "were",
        "which", "while", "where", "when", "what", "with", "would", "your",
        "shall", "should", "will", "must", "been", "then", "them", "only",
        "some", "many", "much", "does", "used", "based", "page", "chapter",
    }
    candidates = []
    all_terms = []
    for chunk in chunks:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.get("text", "")):
            words = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{4,}\b", sentence)
            useful = [w for w in words if w.lower() not in stop]
            if len(sentence.split()) >= 7 and useful:
                candidates.append((sentence.strip(), chunk, useful))
                all_terms.extend(useful)

    if len(candidates) < 1:
        raise RuntimeError("PDF में ऑफलाइन Quiz बनाने के लिए पर्याप्त टेक्स्ट नहीं मिला।")

    # Prefer terms that occur more often in the source as distractor candidates.
    frequencies = {}
    for term in all_terms:
        frequencies[term.lower()] = frequencies.get(term.lower(), 0) + 1
    questions = []
    used = set()
    for sentence, chunk, terms in candidates:
        if len(questions) >= count:
            break
        ranked_terms = sorted(
            terms, key=lambda w: (frequencies.get(w.lower(), 0), len(w)), reverse=True
        )
        answer = next((w for w in ranked_terms if w.lower() not in used), None)
        if not answer:
            continue
        used.add(answer.lower())
        question_text = re.sub(
            rf"\b{re.escape(answer)}\b", "________", sentence, count=1,
            flags=re.IGNORECASE
        )
        distractors = []
        for term in sorted(all_terms, key=lambda w: (frequencies.get(w.lower(), 0), len(w)), reverse=True):
            if term.lower() != answer.lower() and term.lower() not in {
                d.lower() for d in distractors
            }:
                distractors.append(term)
            if len(distractors) == 3:
                break
        if len(distractors) < 3:
            continue
        options_list = [answer] + distractors
        # Stable shuffle so the correct option is not always A.
        shift = len(questions) % 4
        options_list = options_list[shift:] + options_list[:shift]
        keys = ["A", "B", "C", "D"]
        options = dict(zip(keys, options_list))
        answer_key = keys[options_list.index(answer)]
        questions.append({
            "question": question_text,
            "options": options,
            "answer": answer_key,
            "explanation": f"यह शब्द स्रोत वाक्य में दिया गया है: {sentence}",
            "citation": f"{chunk.get('file', 'PDF')}, page {chunk.get('page', '?')}",
        })

    if not questions:
        raise RuntimeError("ऑफलाइन Quiz के लिए पर्याप्त अलग-अलग शब्द/वाक्य नहीं मिले।")
    return {"questions": questions}

def format_sources(sources):
    if not sources:
        return "No matching source passages were found."

    output = []
    for source in sources:
        marker = " (OCR)" if source.get("ocr") else ""
        output.append(
            f"[{source['file']}, page {source['page']}{marker}]\n"
            f"{source['text']}"
        )
    return "\n\n".join(output)


# ---------------------------------------------------------------------
# Report export
# ---------------------------------------------------------------------
def create_report_pdf(title: str, body: str, sources: List[Dict[str, Any]]):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from xml.sax.saxutils import escape

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=48,
        bottomMargin=42,
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_LEFT,
            textColor=colors.HexColor("#243b53"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyCustom",
            parent=styles["BodyText"],
            leading=15,
            spaceAfter=8,
        )
    )

    story = [
        Paragraph(escape(title), styles["ReportTitle"]),
        Spacer(1, 12),
    ]
    for paragraph in body.split("\n"):
        if paragraph.strip():
            safe_text = escape(paragraph).replace(
                "&lt;b&gt;", "<b>"
            ).replace("&lt;/b&gt;", "</b>")
            story.append(Paragraph(safe_text, styles["BodyCustom"]))
        else:
            story.append(Spacer(1, 6))

    if sources:
        story.extend(
            [Spacer(1, 12), Paragraph("Retrieved source passages", styles["Heading2"])]
        )
        for source in sources:
            story.append(
                Paragraph(
                    escape(f"{source['file']} — page {source['page']}"),
                    styles["Heading3"],
                )
            )
            story.append(
                Paragraph(escape(source["text"][:1200]), styles["BodyCustom"])
            )

    doc.build(story)
    return buffer.getvalue()


def create_report_docx(title: str, body: str, sources: List[Dict[str, Any]]):
    from docx import Document

    doc = Document()
    doc.add_heading(title, 0)
    doc.add_paragraph(
        f"Generated by DocMind AI on {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )
    for paragraph in body.split("\n"):
        if paragraph.strip():
            doc.add_paragraph(paragraph)

    if sources:
        doc.add_heading("Retrieved source passages", level=1)
        for source in sources:
            doc.add_heading(
                f"{source['file']} — page {source['page']}", level=2
            )
            doc.add_paragraph(source["text"][:2500])

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------------
# Quiz parsing and interactive quiz display
# ---------------------------------------------------------------------
def extract_json_object(text_value: str):
    """Parse model JSON, including JSON wrapped in a Markdown code fence."""
    cleaned = text_value.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def validate_quiz_data(data):
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        return False

    questions = data["questions"]
    if not questions:
        return False

    for question in questions:
        if not isinstance(question, dict):
            return False
        if not str(question.get("question", "")).strip():
            return False
        options = question.get("options")
        if not isinstance(options, dict) or len(options) < 2:
            return False
        answer = str(question.get("answer", "")).strip().upper()
        if answer not in options:
            return False

    return True


def render_interactive_quiz(quiz_data):
    questions = quiz_data["questions"]

    if not st.session_state.quiz_submitted:
        with st.form("docmind_interactive_quiz"):
            st.markdown("### 📝 Attempt your quiz")
            st.caption(
                "Select one answer for each question, then submit to calculate your score."
            )
            selections = {}

            for index, question in enumerate(questions, start=1):
                st.markdown(f"**Q{index}. {question['question']}**")
                option_map = question["options"]
                option_keys = list(option_map.keys())
                labels = [
                    f"{key}. {option_map[key]}" for key in option_keys
                ]
                selected_label = st.radio(
                    f"Choose your answer for question {index}",
                    labels,
                    key=f"quiz_answer_{index}",
                    index=None,
                    label_visibility="collapsed",
                )
                selections[index - 1] = selected_label

            submitted = st.form_submit_button(
                "Submit quiz and calculate score",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            answers = {}
            for index, selected_label in selections.items():
                if selected_label:
                    answers[index] = selected_label.split(".", 1)[0].strip()
            st.session_state.quiz_user_answers = answers
            st.session_state.quiz_submitted = True
            st.rerun()

    else:
        user_answers = st.session_state.get("quiz_user_answers", {})
        score = 0

        for index, question in enumerate(questions):
            correct = str(question["answer"]).strip().upper()
            selected = user_answers.get(index)
            is_correct = selected == correct
            if is_correct:
                score += 1

            st.markdown(f"**Q{index + 1}. {question['question']}**")
            if selected:
                selected_text = question["options"].get(selected, "Unknown answer")
                st.write(f"Your answer: {selected}. {selected_text}")
            else:
                st.write("Your answer: Not attempted")

            correct_text = question["options"].get(correct, "Not available")
            if is_correct:
                st.success(f"Correct — {correct}. {correct_text}")
            else:
                st.error(f"Correct answer: {correct}. {correct_text}")

            explanation = question.get("explanation", "")
            citation = question.get("citation", "")
            if explanation:
                st.caption(f"Explanation: {explanation}")
            if citation:
                st.caption(f"Source: {citation}")
            st.divider()

        total = len(questions)
        percentage = (score / total) * 100 if total else 0
        st.subheader(f"Your score: {score}/{total} ({percentage:.1f}%)")

        if st.button("🔄 Try a new quiz", use_container_width=True):
            st.session_state.quiz_result = ""
            st.session_state.quiz_data = None
            st.session_state.quiz_submitted = False
            st.session_state.quiz_user_answers = {}
            st.rerun()


# ---------------------------------------------------------------------
# Upload PDFs and prepare searchable chunks
# ---------------------------------------------------------------------
uploaded_files = st.file_uploader(
    "📄 Upload one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload several PDFs to search across them and compare their content.",
)

ocr_enabled = st.checkbox(
    "Enable Gemini OCR for scanned/image-based PDFs "
    "(up to 30 pages per scanned file)",
    value=True,
)

if uploaded_files:
    fingerprint = [
        (uploaded_file.name, len(uploaded_file.getvalue()))
        for uploaded_file in uploaded_files
    ]

    if st.session_state.get("loaded_fingerprint") != fingerprint:
        with st.spinner("Reading PDFs and preparing searchable passages..."):
            all_pages = []
            for uploaded_file in uploaded_files:
                all_pages.extend(extract_pdf_pages(uploaded_file, ocr_enabled))

            st.session_state.doc_chunks = split_pages_into_chunks(all_pages)
            st.session_state.doc_names = [
                uploaded_file.name for uploaded_file in uploaded_files
            ]
            st.session_state.loaded_fingerprint = fingerprint

            # Clear results tied to the previous document set.
            st.session_state.last_answer = ""
            st.session_state.last_sources = []
            st.session_state.summary_result = ""
            st.session_state.summary_sources = []
            st.session_state.quiz_result = ""
            st.session_state.quiz_sources = []
            st.session_state.quiz_data = None
            st.session_state.quiz_submitted = False
            st.session_state.compare_result = ""
            st.session_state.compare_sources = []

    st.success(
        f"Loaded {len(st.session_state.doc_names)} PDF(s) and "
        f"{len(st.session_state.doc_chunks)} searchable passages."
    )
    with st.expander("📚 Documents loaded"):
        for name in st.session_state.doc_names:
            st.write(f"• {name}")
else:
    st.session_state.doc_chunks = []
    st.session_state.doc_names = []
    st.session_state.loaded_fingerprint = None

if not st.session_state.doc_chunks:
    st.info(
        "Upload one or more PDFs to begin. For scanned PDFs, enable OCR "
        "and provide a Gemini API key."
    )
    st.stop()


# ---------------------------------------------------------------------
# Main feature tabs
# ---------------------------------------------------------------------
tab_chat, tab_summary, tab_quiz, tab_compare, tab_history = st.tabs(
    [
        "💬 Ask documents",
        "📝 Smart summary",
        "🧠 Quiz generator",
        "⚖️ Compare PDFs",
        "🕘 Chat history",
    ]
)


# ---------------------------------------------------------------------
# Ask documents
# ---------------------------------------------------------------------
with tab_chat:
    st.subheader("Ask questions with source citations")

    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item.get("sources"):
                with st.expander("Sources"):
                    for source in item["sources"]:
                        st.caption(
                            f"{source['file']} — page {source['page']}"
                        )
                        st.write(source["text"][:700])

    question = st.text_input(
        "Your question",
        key="question_input",
        placeholder="e.g. What are the key findings across these documents?",
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        answer_button = st.button(
            "Ask Gemini", type="primary", use_container_width=True
        )
    with col2:
        st.caption(
            "Answers are grounded in retrieved passages. Verify important "
            "details against the original PDF."
        )

    if answer_button:
        if not question.strip():
            st.warning("Please enter a question first.")
        else:
            with st.spinner("Searching documents and generating an answer..."):
                sources = retrieve(
                    question.strip(), st.session_state.doc_chunks, top_k=6
                )
                try:
                    if api_key:
                        answer = generate_answer(question.strip(), sources)
                    else:
                        answer = (
                            "Gemini key not provided. Here are the most relevant "
                            "passages instead:\n\n" + format_sources(sources)
                        )
                except Exception as exc:
                    answer = (
                        "Gemini answer generation failed; showing retrieved "
                        "passages instead.\n\n"
                        + format_sources(sources)
                        + f"\n\n**Gemini error:** {exc}"
                    )

                st.session_state.chat_history.append(
                    {
                        "role": "user",
                        "content": question.strip(),
                        "sources": [],
                    }
                )
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )
                st.session_state.last_answer = answer
                st.session_state.last_sources = sources
                st.rerun()

    if st.session_state.last_answer:
        st.divider()
        st.subheader("Export latest answer")
        c1, c2 = st.columns(2)

        with c1:
            try:
                pdf_data = create_report_pdf(
                    "DocMind AI — Answer Report",
                    st.session_state.last_answer,
                    st.session_state.last_sources,
                )
                st.download_button(
                    "⬇️ Download PDF report",
                    data=pdf_data,
                    file_name="docmind_answer_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as exc:
                st.warning(f"PDF export unavailable: {exc}")

        with c2:
            try:
                docx_data = create_report_docx(
                    "DocMind AI — Answer Report",
                    st.session_state.last_answer,
                    st.session_state.last_sources,
                )
                st.download_button(
                    "⬇️ Download Word report",
                    data=docx_data,
                    file_name="docmind_answer_report.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
            except Exception as exc:
                st.warning(f"Word export unavailable: {exc}")


# ---------------------------------------------------------------------
# Smart summary
# ---------------------------------------------------------------------
with tab_summary:
    st.subheader("Generate a smart summary")

    selected_summary_doc = st.selectbox(
        "Document to summarize",
        ["All uploaded PDFs"] + st.session_state.doc_names,
        key="summary_doc",
    )
    summary_style = st.selectbox(
        "Summary style",
        ["Executive summary", "Detailed notes", "Key points for revision"],
        key="summary_style",
    )

    if st.button("✨ Generate summary", type="primary"):
        chosen = (
            st.session_state.doc_chunks
            if selected_summary_doc == "All uploaded PDFs"
            else [
                chunk
                for chunk in st.session_state.doc_chunks
                if chunk["file"] == selected_summary_doc
            ]
        )
        sample = (
            chosen
            if len(chosen) <= 18
            else [
                chosen[i]
                for i in sorted(
                    set(
                        round(i * (len(chosen) - 1) / 17)
                        for i in range(18)
                    )
                )
            ]
        )

        context = format_sources(sample)
        prompt = f"""Create a {summary_style.lower()} of the following document excerpts.
Organize with headings and bullet points.
Use only the provided text. Mention important definitions, claims, numbers,
and conclusions. If excerpts are incomplete, state that this is a summary
of sampled passages. Cite key statements as [filename, page N].

EXCERPTS:
{context}
"""
        try:
            with st.spinner("Generating summary..."):
                summary = ask_gemini(prompt)
            st.session_state.summary_result = summary
            st.session_state.summary_sources = sample
        except Exception as exc:
            # If Gemini is unavailable, still provide a clearly labelled local summary.
            try:
                local_result = local_summary(chosen)
                st.session_state.summary_result = local_result
                st.session_state.summary_sources = chosen
                st.warning(
                    f"Gemini से सारांश नहीं बन पाया ({exc}). नीचे PDF टेक्स्ट से "
                    "बना स्थानीय सारांश दिया गया है।"
                )
            except Exception as local_exc:
                st.error(f"सारांश नहीं बन सका: {exc}. स्थानीय विकल्प: {local_exc}")

    if st.session_state.summary_result:
        st.markdown(st.session_state.summary_result)
        s1, s2 = st.columns(2)

        with s1:
            try:
                st.download_button(
                    "Download summary PDF",
                    create_report_pdf(
                        "DocMind AI — Summary",
                        st.session_state.summary_result,
                        st.session_state.summary_sources,
                    ),
                    "docmind_summary.pdf",
                    "application/pdf",
                )
            except Exception as exc:
                st.caption(f"PDF export unavailable: {exc}")

        with s2:
            try:
                st.download_button(
                    "Download summary Word",
                    create_report_docx(
                        "DocMind AI — Summary",
                        st.session_state.summary_result,
                        st.session_state.summary_sources,
                    ),
                    "docmind_summary.docx",
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            except Exception as exc:
                st.caption(f"Word export unavailable: {exc}")


# ---------------------------------------------------------------------
# MCQ quiz generator + interactive scoring
# ---------------------------------------------------------------------
with tab_quiz:
    st.subheader("Create MCQs from your PDFs")

    quiz_doc = st.selectbox(
        "Quiz source",
        ["All uploaded PDFs"] + st.session_state.doc_names,
        key="quiz_doc",
    )
    quiz_count = st.slider(
        "Number of questions",
        min_value=5,
        max_value=20,
        value=10,
        step=5,
    )
    quiz_difficulty = st.selectbox(
        "Difficulty", ["Mixed", "Easy", "Medium", "Hard"]
    )

    if st.button("🧠 Generate quiz", type="primary"):
        chosen = (
            st.session_state.doc_chunks
            if quiz_doc == "All uploaded PDFs"
            else [
                chunk
                for chunk in st.session_state.doc_chunks
                if chunk["file"] == quiz_doc
            ]
        )
        sample = (
            chosen
            if len(chosen) <= 14
            else [
                chosen[i]
                for i in sorted(
                    set(
                        round(i * (len(chosen) - 1) / 13)
                        for i in range(14)
                    )
                )
            ]
        )

        prompt = f"""Create exactly {quiz_count} multiple-choice questions at
{quiz_difficulty.lower()} difficulty using ONLY the source excerpts below.

Return ONLY valid JSON, with no Markdown fences and no text outside JSON.
Use this exact structure:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": {{
        "A": "Option A",
        "B": "Option B",
        "C": "Option C",
        "D": "Option D"
      }},
      "answer": "A",
      "explanation": "One-sentence explanation based only on the excerpts.",
      "citation": "filename, page N"
    }}
  ]
}}

Rules:
- Exactly {quiz_count} questions.
- Four plausible options A, B, C, D for every question.
- Exactly one correct answer per question.
- The answer field must be A, B, C, or D.
- Do not invent facts absent from the excerpts.
- Cite the source filename and page in the citation field.
- Keep questions clear and avoid duplicate questions.

SOURCE EXCERPTS:
{format_sources(sample)}
"""
        try:
            with st.spinner(
                "Building your quiz... If Gemini is busy, the app will retry automatically."
            ):
                quiz_text = ask_gemini(prompt)

            parsed_quiz = extract_json_object(quiz_text)
            st.session_state.quiz_result = quiz_text
            st.session_state.quiz_sources = sample
            st.session_state.quiz_submitted = False
            st.session_state.quiz_user_answers = {}

            if validate_quiz_data(parsed_quiz):
                st.session_state.quiz_data = parsed_quiz
            else:
                st.session_state.quiz_data = None
                st.warning(
                    "Gemini returned quiz text that could not be converted "
                    "into interactive questions. The generated response is "
                    "shown below instead."
                )
        except Exception as exc:
            # Offline fallback creates basic cloze-style MCQs from extracted PDF text.
            try:
                offline_quiz = local_quiz(chosen, quiz_count)
                st.session_state.quiz_data = offline_quiz
                st.session_state.quiz_result = "स्थानीय ऑफलाइन Quiz"
                st.session_state.quiz_sources = sample
                st.session_state.quiz_submitted = False
                st.session_state.quiz_user_answers = {}
                st.warning(
                    f"Gemini से Quiz नहीं बन पाया ({exc}). नीचे PDF के टेक्स्ट से "
                    "बना स्थानीय अभ्यास Quiz दिया गया है। प्रश्नों को मूल PDF से जाँच लें।"
                )
            except Exception as local_exc:
                st.error(f"Quiz नहीं बन सका: {exc}. स्थानीय विकल्प: {local_exc}")

    if st.session_state.quiz_data:
        render_interactive_quiz(st.session_state.quiz_data)

        # Build a readable export including the answer key and explanations.
        export_lines = []
        for index, question in enumerate(
            st.session_state.quiz_data["questions"], start=1
        ):
            export_lines.append(f"Q{index}. {question['question']}")
            for key, value in question["options"].items():
                export_lines.append(f"{key}. {value}")
            export_lines.append(f"Answer: {question['answer']}")
            if question.get("explanation"):
                export_lines.append(
                    f"Explanation: {question['explanation']}"
                )
            if question.get("citation"):
                export_lines.append(f"Source: {question['citation']}")
            export_lines.append("")

        quiz_export_text = "\n".join(export_lines)
        try:
            st.download_button(
                "Download quiz as Word",
                create_report_docx(
                    "DocMind AI — Quiz",
                    quiz_export_text,
                    st.session_state.quiz_sources,
                ),
                "docmind_quiz.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        except Exception as exc:
            st.caption(f"Word export unavailable: {exc}")

    elif st.session_state.quiz_result:
        st.markdown(st.session_state.quiz_result)
        try:
            st.download_button(
                "Download quiz as Word",
                create_report_docx(
                    "DocMind AI — Quiz",
                    st.session_state.quiz_result,
                    st.session_state.quiz_sources,
                ),
                "docmind_quiz.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        except Exception as exc:
            st.caption(f"Word export unavailable: {exc}")


# ---------------------------------------------------------------------
# Compare PDFs
# ---------------------------------------------------------------------
with tab_compare:
    st.subheader("Compare two uploaded PDFs")

    if len(st.session_state.doc_names) < 2:
        st.info("Upload at least two PDFs to use document comparison.")
    else:
        left_doc = st.selectbox(
            "First document",
            st.session_state.doc_names,
            index=0,
            key="compare_left",
        )
        right_doc = st.selectbox(
            "Second document",
            st.session_state.doc_names,
            index=1,
            key="compare_right",
        )
        compare_focus = st.text_input(
            "Comparison focus (optional)",
            placeholder="e.g. methods, conclusions, dates, pros and cons",
        )

        if st.button("⚖️ Compare documents", type="primary"):
            left_chunks = [
                chunk
                for chunk in st.session_state.doc_chunks
                if chunk["file"] == left_doc
            ]
            right_chunks = [
                chunk
                for chunk in st.session_state.doc_chunks
                if chunk["file"] == right_doc
            ]

            def sample_doc(chunks):
                if len(chunks) <= 10:
                    return chunks
                return [
                    chunks[i]
                    for i in sorted(
                        set(
                            round(i * (len(chunks) - 1) / 9)
                            for i in range(10)
                        )
                    )
                ]

            left_sample = sample_doc(left_chunks)
            right_sample = sample_doc(right_chunks)

            prompt = f"""Compare these two documents fairly and clearly.
Cover common themes, differences, contradictions if supported, and practical
takeaways. Cite claims as [filename, page N]. Do not assume that a missing
detail means it is false.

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
