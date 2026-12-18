# UniGuide – Academic Advisor Agent

UniGuide is a Streamlit chat application where **Emma**, an Academic Advisor at the
fictional Northstar University, answers student questions using:

- a **hand-written agent loop** with two tools (`search_university_docs`, `calculate_gpa`)
- a **hand-written RAG pipeline** (extract → chunk → embed → store → retrieve → grounded answer)

No agent/RAG frameworks are used (no LangChain, LlamaIndex, etc.).
The Google Gemini API is used only to send model and embedding requests.

## Project Structure

```
uniguide/
├── app.py                  # Streamlit interface (chat, sidebar, upload, sources)
├── agent.py                # System prompt + conversation and tool-calling loop
├── tools.py                # Tool functions, tool declarations, safe dispatcher
├── rag/
│   ├── document_loader.py  # Extract text (paragraphs + tables) from DOCX with section headings
│   ├── chunking.py         # Split text into chunks (per section, ~400 chars, 1-block overlap)
│   ├── embeddings.py       # Gemini embeddings (gemini-embedding-001, 768 dimensions)
│   └── retrieval.py        # Vector store + cosine similarity search (numpy)
├── data/                   # Sample student guide + saved index (index.json)
├── screenshots/
├── .env.example
└── requirements.txt
```

## Setup and Run

1. Create and activate a virtual environment (Windows):
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
3. Get a free API key from https://aistudio.google.com/apikey
4. Copy `.env.example` to `.env` and put your key in it:
   ```
   GEMINI_API_KEY=your_key_here
   CHAT_MODEL=gemini-3.5-flash-lite
   EMBED_MODEL=gemini-embedding-001
   ```
5. Run the app:
   ```
   streamlit run app.py
   ```
6. In the sidebar, upload `data/UniGuide_Computer_Science_Student_Guide_Sample.docx`.

## How the Agent Works (`agent.py`)

1. The conversation is a list of messages with roles `system`, `user`, `assistant`.
   The whole history is sent with every request, so the agent remembers earlier details.
2. The messages and the **tool declarations** (name, description, parameters) are sent to Gemini.
3. If Gemini answers with **text**, the loop ends (e.g. greetings need no tool).
4. If Gemini asks for a **tool**, Python runs it through `run_tool()`, which looks up the
   function by name in a dictionary (**no `eval()`**), and sends the result back to Gemini.
5. Steps 2–4 repeat (max 5 rounds) until Gemini gives the final answer.

| Tool | When it is used | What it returns |
|---|---|---|
| `search_university_docs(query)` | Any university-specific question | Top 4 chunks with source, section and score |
| `calculate_gpa(courses)` | GPA calculation requests | GPA = Σ(grade points × credits) ÷ total credits |

## How RAG Works (`rag/`)

1. **Upload**: the DOCX is uploaded from the sidebar.
2. **Extraction**: paragraphs and tables are read in their original order. Each table row
   becomes one line (e.g. `Code: CS301; Course: Machine Learning; Credits: 3; ...`).
3. **Chunking**: text is grouped by section heading into ~400-character chunks, with a
   one-block overlap so that a question and its answer stay together.
4. **Metadata**: every chunk keeps the document name and section heading.
5. **Embeddings**: chunks are embedded with `gemini-embedding-001` (task type `RETRIEVAL_DOCUMENT`).
6. **Storage**: vectors, text and metadata are saved in `data/index.json`.
7. **Retrieval**: the question is embedded (`RETRIEVAL_QUERY`) and compared with all chunks
   using cosine similarity; the top chunks are returned.
8. **Grounded answer**: the chunks are sent to Gemini as the tool result, and the system
   prompt tells Emma to answer only from this evidence.
9. **Sources**: the document name and section are shown under each document-based answer.

If the answer is not in the document (e.g. scholarship policy), Emma says so and refers
the student to the Academic Advising Office.

## Test Results

| Question | Result |
|---|---|
| What is the minimum attendance requirement? | 75%, Source: 2. Attendance Policy |
| What are the prerequisites for Machine Learning? | CS102 and STAT201 |
| How many credits is Database Systems? | 3 credits |
| Calculate my GPA: 3.7 (3 cr) and 3.0 (3 cr) | `calculate_gpa` → 3.35 |
| What is the university's scholarship policy? | Not found → contact Advising Office |
| Hello, my name is Sara… / What is my name? | Remembers "Sara" |

## Security

- The API key is stored only in `.env` (not submitted). `.env.example` has variable names only.
- Model output is never executed; tools are called through a fixed name → function dictionary.
- GPA inputs are validated (grade points 0–4, credits > 0).