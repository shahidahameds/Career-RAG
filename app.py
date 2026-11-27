
import os
import re
import json
from pathlib import Path

import fitz
import streamlit as st
import pandas as pd

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

st.set_page_config(
    page_title="CareerRAG",
    page_icon="🎯",
    layout="wide"
)


# =====================================================
# 2. SKILL DATABASE
# =====================================================

SKILLS = [
    "python",
    "java",
    "sql",
    "machine learning",
    "deep learning",
    "tensorflow",
    "pytorch",
    "nlp",
    "computer vision",
    "data analysis",
    "pandas",
    "numpy",
    "scikit-learn",
    "power bi",
    "tableau",
    "excel",
    "flask",
    "fastapi",
    "streamlit",
    "aws",
    "azure",
    "docker",
    "git",
    "statistics",
    "random forest",
    "generative ai",
    "rag",
    "llm",
    "opencv",
    "langchain",
    "github",
    "html",
    "css",
    "javascript",
    "react"
]


def extract_skills(text):

    text = text.lower()
    found = []

    for skill in SKILLS:

        pattern = r"\b" + re.escape(skill) + r"\b"

        if re.search(pattern, text):
            found.append(skill.title())

    return sorted(set(found))


# =====================================================
# 3. RESUME PDF EXTRACTION
# =====================================================

def extract_resume(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    text = ""

    for page in document:
        text += page.get_text() + "\n"

    document.close()

    return text.strip()


# =====================================================
# 4. KNOWLEDGE BASE
# =====================================================

DEFAULT_KNOWLEDGE = [
    {
        "id": 9,
        "category": "learning",
        "title": "Python Skill Improvement Roadmap",
        "content": """
        To improve Python programming skills, practice variables,
        data types, loops, conditional statements, functions,
        lists, tuples, dictionaries and sets.

        Learn object-oriented programming, inheritance,
        exception handling, file handling, modules and packages.

        Build practical projects such as calculators,
        automation scripts, web applications, APIs and
        data analysis applications.

        Practice coding problems regularly.
        Learn NumPy, Pandas, Flask, FastAPI and
        object-oriented programming.

        Read Python documentation and learn debugging.
        """
    },
    {
        "id": 10,
        "category": "learning",
        "title": "Python Project Roadmap",
        "content": """
        Beginners can build a calculator, to-do list,
        expense tracker and file organizer.

        Intermediate developers can build a weather application,
        web scraper, automation tool, REST API and database
        management application.

        Advanced developers can build machine learning systems,
        recommendation engines, AI chatbots and RAG applications.
        """
    },
    {
        "id": 11,
        "category": "learning",
        "title": "Python Interview Preparation",
        "content": """
        Important Python interview topics include variables,
        data types, lists, tuples, dictionaries, sets,
        functions, lambda expressions, OOP, inheritance,
        polymorphism, exception handling, decorators,
        generators, iterators and file handling.
        """
    }
]


@st.cache_data
def load_knowledge():

    file_path = BASE_DIR / "data" / "knowledge_base.json"

    if not file_path.exists():
        raise FileNotFoundError(
            "knowledge_base.json not found inside the data folder."
        )

    with open(file_path, "r", encoding="utf-8-sig") as file:
        documents = json.load(file)

    if not isinstance(documents, list):
        raise ValueError(
            "Knowledge base must contain a JSON list of documents."
        )

    # Add built-in documents if they are not already present.
    existing_titles = {
        doc.get("title", "").lower()
        for doc in documents
    }

    for item in DEFAULT_KNOWLEDGE:

        if item["title"].lower() not in existing_titles:
            documents.append(item)

    return documents


# =====================================================
# 5. IMPROVED DOCUMENT RETRIEVAL
# =====================================================

def retrieve_documents(query, documents, top_k=3):

    if not documents or not query.strip():
        return []

    contents = []

    for doc in documents:

        title = doc.get("title", "")
        category = doc.get("category", "")
        content = doc.get("content", "")

        # Titles are repeated to give them more importance.
        combined = (
            title + " " + title + " "
            + category + " "
            + content
        )

        contents.append(combined)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    try:

        matrix = vectorizer.fit_transform(
            contents + [query]
        )

        scores = cosine_similarity(
            matrix[-1],
            matrix[:-1]
        ).flatten()

    except ValueError:
        return []

    indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in indices:

        if scores[index] <= 0:
            continue

        results.append({
            "document": documents[index],
            "score": float(scores[index])
        })

    return results


# =====================================================
# 6. GEMINI AI STREAMING GENERATION
# =====================================================

def generate_answer(question, context, resume_text=""):

    if not API_KEY:
        return

    from google import genai

    client = genai.Client(
        api_key=API_KEY
    )

    prompt = f"""
You are CareerRAG, an intelligent AI-powered career
guidance and job recommendation assistant.

YOUR RESPONSIBILITIES:

1. Provide career guidance.
2. Explain technical concepts.
3. Recommend learning roadmaps.
4. Help users improve technical skills.
5. Identify skill gaps.
6. Recommend practical projects.
7. Prepare users for technical interviews.
8. Explain job roles and required skills.

IMPORTANT ANSWERING RULES:

- Understand the user's actual question.
- Answer directly without unnecessary introductions.
- Use retrieved knowledge as supporting context.
- You may use your general technical knowledge
  when the retrieved context is incomplete.
- Never claim that information is unavailable
  merely because the knowledge base lacks it.
- Do not invent resume qualifications or personal details.
- Give practical examples and actionable suggestions.
- Use headings, numbered lists and bullet points.
- Keep answers concise unless the user asks for detail.
- Clearly distinguish general recommendations from
  information extracted from the resume.

RETRIEVED KNOWLEDGE:

{context if context else "No closely matching documents were retrieved. Use reliable general knowledge to answer technical questions."}

USER RESUME:

{resume_text[:3000] if resume_text else "No resume uploaded."}

USER QUESTION:

{question}

Provide a useful, accurate and structured response.
"""

    response = client.models.generate_content_stream(
        model=MODEL_NAME,
        contents=prompt
    )

    for chunk in response:

        if chunk.text:
            yield chunk.text


# =====================================================
# 7. JOB DATABASE
# =====================================================

JOBS = [

    {
        "role": "Junior AI Engineer",
        "skills": [
            "Python",
            "Machine Learning",
            "Deep Learning",
            "TensorFlow",
            "NLP",
            "SQL"
        ]
    },

    {
        "role": "Data Analyst",
        "skills": [
            "Python",
            "SQL",
            "Power Bi",
            "Excel",
            "Statistics",
            "Pandas"
        ]
    },

    {
        "role": "Machine Learning Engineer",
        "skills": [
            "Python",
            "Machine Learning",
            "Deep Learning",
            "Scikit-Learn",
            "Pytorch",
            "Docker"
        ]
    },

    {
        "role": "Python Developer",
        "skills": [
            "Python",
            "Flask",
            "Fastapi",
            "SQL",
            "Git"
        ]
    },

    {
        "role": "Generative AI Engineer",
        "skills": [
            "Python",
            "Rag",
            "Llm",
            "Generative Ai",
            "NLP",
            "Fastapi"
        ]
    }
]


# =====================================================
# 8. JOB MATCHING
# =====================================================

def match_jobs(resume_skills):

    results = []

    resume_set = {
        skill.lower()
        for skill in resume_skills
    }

    for job in JOBS:

        required = {
            skill.lower()
            for skill in job["skills"]
        }

        matched = resume_set.intersection(required)

        missing = required.difference(resume_set)

        score = (
            len(matched) / len(required) * 100
            if required else 0
        )

        results.append({

            "Job Role": job["role"],

            "Match Score": round(score, 2),

            "Matched Skills": ", ".join(
                sorted(matched)
            ),

            "Missing Skills": ", ".join(
                sorted(missing)
            )

        })

    return pd.DataFrame(results).sort_values(
        by="Match Score",
        ascending=False
    )


# =====================================================
# 9. APPLICATION HEADER
# =====================================================

st.title("🎯 CareerRAG")

st.subheader(
    "AI-Powered Career Guidance and Job Matching"
)

st.write(
    "Upload your resume, discover relevant jobs, "
    "identify skill gaps and receive personalized "
    "career guidance using Retrieval-Augmented Generation."
)

if API_KEY:

    st.success(
        f"Gemini AI Connected | Model: {MODEL_NAME}"
    )

else:

    st.warning(
        "Gemini API key not configured. "
        "Local document retrieval is available."
    )


# Load knowledge base safely.
try:

    documents = load_knowledge()

except Exception as error:

    st.error(f"Knowledge base error: {error}")

    st.stop()


# =====================================================
# 10. APPLICATION TABS
# =====================================================

tab1, tab2, tab3 = st.tabs([

    "📄 Resume Analyzer",

    "🤖 Career RAG Assistant",

    "🎤 Interview Preparation"

])


# =====================================================
# TAB 1: RESUME ANALYZER
# =====================================================

with tab1:

    st.header("📄 Resume Analysis")

    st.write(
        "Upload your resume to extract skills, "
        "find suitable jobs and identify skill gaps."
    )

    uploaded_file = st.file_uploader(
        "Upload your resume (PDF)",
        type=["pdf"]
    )

    if uploaded_file:

        try:

            resume_text = extract_resume(
                uploaded_file
            )

            if not resume_text.strip():

                st.warning(
                    "No selectable text found in this PDF. "
                    "It may be a scanned document."
                )

            else:

                resume_skills = extract_skills(
                    resume_text
                )

                st.session_state["resume_text"] = resume_text

                st.session_state["resume_skills"] = resume_skills

                st.success(
                    "Resume successfully analyzed!"
                )

                # Extracted skills

                st.subheader("Extracted Skills")

                if resume_skills:

                    st.write(
                        ", ".join(resume_skills)
                    )

                else:

                    st.warning(
                        "No recognized skills were detected."
                    )

                # Job recommendations

                st.subheader("Job Recommendations")

                job_results = match_jobs(
                    resume_skills
                )

                st.dataframe(
                    job_results,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Match scores measure overlap with "
                    "the sample job requirements. "
                    "They are not hiring probabilities."
                )

                # Skill gap analysis

                st.subheader("Skill Gap Analysis")

                selected_role = st.selectbox(
                    "Choose a job role",
                    job_results["Job Role"].tolist()
                )

                selected_job = job_results[
                    job_results["Job Role"] == selected_role
                ].iloc[0]

                missing_skills = selected_job[
                    "Missing Skills"
                ]

                if missing_skills:

                    st.warning(
                        f"Skills to improve: {missing_skills}"
                    )

                else:

                    st.success(
                        "You have all the skills listed "
                        "for this sample job role!"
                    )

        except Exception as error:

            st.error(
                f"Resume processing failed: {error}"
            )


# =====================================================
# TAB 2: CAREER RAG CHATBOT
# =====================================================

with tab2:

    st.header("🤖 Career Guidance Assistant")

    st.write(
        "Ask questions about careers, technical skills, "
        "job opportunities and learning roadmaps."
    )

    if "messages" not in st.session_state:

        st.session_state["messages"] = []

    # Display previous conversation

    for message in st.session_state["messages"]:

        with st.chat_message(message["role"]):

            st.markdown(
                message["content"]
            )

    # Chat input

    question = st.chat_input(
        "Ask about careers, skills, learning paths or jobs..."
    )

    if question:

        st.session_state["messages"].append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                # Retrieve relevant documents

                retrieved = retrieve_documents(
                    question,
                    documents,
                    top_k=3
                )

                # Build context

                context = "\n\n".join([

                    (
                        f"Title: {item['document']['title']}\n"
                        f"Category: {item['document'].get('category', 'general')}\n"
                        f"Content: {item['document']['content']}"
                    )

                    for item in retrieved

                ])

                # Resume context

                resume_text = st.session_state.get(
                    "resume_text",
                    ""
                )

                # Generate response

                if API_KEY:

                    with st.spinner(
                        "CareerRAG is preparing your answer..."
                    ):

                        answer = st.write_stream(

                            generate_answer(
                                question,
                                context,
                                resume_text
                            )

                        )

                else:

                    answer = (
                        "Gemini is not connected.\n\n"
                        + (
                            context
                            if context
                            else "No relevant documents were found."
                        )
                    )

                    st.markdown(answer)

                # Display retrieved sources

                if retrieved:

                    with st.expander(
                        "View retrieved knowledge sources"
                    ):

                        for item in retrieved:

                            doc = item["document"]

                            st.markdown(
                                f"**{doc['title']}**"
                            )

                            st.caption(
                                f"Category: {doc.get('category', 'general')} "
                                f"| TF-IDF similarity: {item['score']:.3f}"
                            )

                            st.write(
                                doc["content"]
                            )

                else:

                    st.caption(
                        "No closely matching knowledge-base "
                        "documents were found. The assistant "
                        "used general knowledge where appropriate."
                    )

                # Save assistant answer

                st.session_state["messages"].append({

                    "role": "assistant",

                    "content": answer

                })

            except Exception as error:

                error_text = str(error)

                if "503" in error_text or "UNAVAILABLE" in error_text:

                    st.error(
                        "Gemini is temporarily experiencing "
                        "high demand. Please try again shortly."
                    )

                elif "429" in error_text:

                    st.error(
                        "Gemini API quota or rate limit reached. "
                        "Check your Google AI Studio usage and quota."
                    )

                elif "404" in error_text:

                    st.error(
                        "The configured Gemini model was not found. "
                        "Check the GEMINI_MODEL value in your .env file."
                    )

                else:

                    st.error(
                        f"Assistant error: {error}"
                    )

    # Clear chat

    if st.button("Clear Chat History"):

        st.session_state["messages"] = []

        st.rerun()


# =====================================================
# TAB 3: INTERVIEW PREPARATION
# =====================================================

with tab3:

    st.header("🎤 Interview Preparation")

    st.write(
        "Generate technical interview questions "
        "and answers for your selected topic."
    )

    topic = st.selectbox(

        "Select an interview topic",

        [

            "Python",

            "Machine Learning",

            "Deep Learning",

            "SQL",

            "Data Science",

            "Generative AI",

            "Computer Vision",

            "Natural Language Processing"

        ]

    )

    difficulty = st.selectbox(

        "Select difficulty level",

        [

            "Beginner",

            "Intermediate",

            "Advanced"

        ]

    )

    if st.button(
        "Generate Interview Questions",
        type="primary"
    ):

        query = (
            f"{topic} interview questions "
            f"for {difficulty} level"
        )

        retrieved = retrieve_documents(
            query,
            documents,
            top_k=3
        )

        context = "\n\n".join([

            (
                item["document"]["title"]
                + ": "
                + item["document"]["content"]
            )

            for item in retrieved

        ])

        if API_KEY:

            try:

                from google import genai

                client = genai.Client(
                    api_key=API_KEY
                )

                interview_prompt = f"""

You are an expert technical interviewer.

Generate 10 interview questions and detailed answers.

Topic: {topic}

Difficulty: {difficulty}

Include:

1. Basic conceptual questions.
2. Technical questions.
3. Practical coding or scenario questions.
4. Real-world application questions.
5. Frequently asked interview questions.

For every question:

- Display the question clearly.
- Provide an accurate answer.
- Include examples wherever appropriate.
- Keep explanations suitable for the selected level.

Use the following retrieved knowledge as supporting context.
You may use general technical knowledge when necessary.

Retrieved Context:

{context}

"""

                response = client.models.generate_content_stream(

                    model=MODEL_NAME,

                    contents=interview_prompt

                )

                with st.spinner(
                    "Preparing your interview questions..."
                ):

                    st.write_stream(

                        chunk.text
                        for chunk in response
                        if chunk.text

                    )

            except Exception as error:

                st.error(
                    f"Interview generation failed: {error}"
                )

        else:

            st.warning(
                "Gemini API is not connected."
            )

            st.write(context)


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.caption(
    "CareerRAG | AI-Powered Career Guidance "
    "| RAG-Based Knowledge Retrieval"
)
