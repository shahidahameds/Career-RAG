
# CareerRAG 🎯

AI-Powered Career Guidance and Job Matching Platform.

## Overview

CareerRAG is an AI-powered career guidance assistant that uses Retrieval-Augmented Generation (RAG) to provide personalized career recommendations and technical learning guidance.

## Features

- Resume PDF Upload and Text Extraction
- Automated Skill Extraction
- Job Role Matching
- Skill Gap Analysis
- RAG-Based Career Assistant
- Gemini API Integration
- Interview Question Generation
- Knowledge Base Retrieval

## Technology Stack

- Python
- Streamlit
- Google Gemini API
- Scikit-learn
- TF-IDF
- PyMuPDF
- Pandas
- NumPy

## Project Structure

```text
CareerRAG/
├── data/
│   └── knowledge_base.json
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── .env
```

## Installation

```bash
git clone YOUR_REPOSITORY_URL
cd CareerRAG

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=your_supported_gemini_model
```

Never commit your `.env` file.

## Run Application

```bash
streamlit run app.py
```

## Project Status

Working prototype. Current retrieval uses TF-IDF and cosine similarity.
