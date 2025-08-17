# School Policy RAG Assistant

A retrieval-augmented generation system for answering questions about school policies.

## Features
- Web-based interface for policy queries
- PDF document processing
- Semantic search using FAISS
- Source attribution for answers
- Docker container support

## Setup

1. **Clone repository**:
   ```bash
   git clone https://github.com/yourusername/school-policy-rag.git
   cd school-policy-rag
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Add policy PDFs**:
   Place your policy documents in `data/docs/`:
   - attendance_policy.pdf
   - grading_policy.pdf
   - code_of_conduct.pdf

## Running the Application

```bash
python app.py
```

Visit `http://localhost:5000` in your browser.

## API Usage

```bash
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the attendance target percentage?"}'
```

## Sample Questions
- What is the penalty for unauthorized absence?
- Can students use mobile phones during class?
- How are grades calculated?
- What is the process for reporting absences?