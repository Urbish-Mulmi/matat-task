# Setup and Run

### 1. Clone the repository

```bash
git clone https://github.com/Urbish-Mulmi/matat-task.git
cd matat-task
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key
```

### 5. Run the application

```bash
uvicorn main:app --reload
```

By default, Uvicorn starts the application at `http://127.0.0.1:8000`.

### 6. Access the API

Send a **POST request** to `http://127.0.0.1:8000/ask` using Bruno or Postman.

**Request body (JSON):**

```json
{
  "question": "How much does standard delivery cost?"
}
```

# Design

## 1. Chunking

- Each `.md` file starts with a `#` document title and is structured into `##` sections and `###` subsections.
- Documents are split at `##` and `###` headings so that each chunk represents a complete topic rather than an arbitrary portion of text.
- Each chunk retains its heading hierarchy (`document title > section > subsection`), followed by the corresponding section text. This preserves context during embedding generation and when providing retrieved passages to the LLM.
- Lines starting and ending with `*` (italic metadata notes) are ignored because they contain developer notes rather than customer-facing content.
- The resulting document collection contains **100 chunks**.

## 2. Embedding Generation

The Sentence Transformers library is used to load pretrained multilingual embedding models and generate vector representations of document chunks and incoming questions.

Two embedding models are used:

- `paraphrase-multilingual-MiniLM-L12-v2`
- `intfloat/multilingual-e5-small`

Both models support multilingual text embeddings and semantic similarity search. However, they differ in their input requirements:

| Model | Input format |
|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | No query or passage prefix required |
| `intfloat/multilingual-e5-small` | Uses `query:` and `passage:` prefixes for questions and document chunks, respectively |

Each chunk is converted into an embedding vector. The same process is applied to incoming questions to enable semantic similarity comparison.

## 3. Embedding and Retrieval

- Both embedding models independently generate embeddings for the document chunks and incoming questions.
- Each model performs its own similarity search and returns a ranked list of relevant chunks.
- The two ranked lists are combined using **Reciprocal Rank Fusion (RRF)** rather than directly combining similarity scores.

RRF avoids relying on scores from different models that may operate on different scales.

The combined ranking is then used to select the most relevant passages for the question.

## 4. Vector Storage

- Since the dataset produces a relatively small number of chunks, document embeddings are generated at application startup and stored in memory as NumPy arrays.
- NumPy matrix operations are sufficient to perform similarity search across the 100 document chunks.
- This keeps the implementation lightweight and avoids introducing additional infrastructure for a relatively small dataset.

## 5. Answer Generation

Google's Gemini API is used to generate answers from the retrieved passages.

- The retrieved passages are numbered and provided alongside the original question as context.
- A system instruction instructs Gemini to:
  - Answer using only the provided passages.
  - Respond in the same language as the question.
  - Avoid guessing when the context is insufficient.
  - Return the passage numbers supporting its answer.

**Structured Output:**

Pydantic defines the expected response structure:

- `answer`: Generated answer.
- `answerable`: Whether the available context is sufficient.
- `used`: Supporting passage numbers.

The returned passage numbers are mapped back to their original documents to provide sources alongside the answer.

**Model Fallback:**

- An ordered list of Gemini models is maintained.
- If the current model encounters a supported API error or returns an invalid structured response, the application attempts the next model.
---

# Results

Tested all 6 questions from `questions.json`, including additional cross-language tests.

| Test | Question language | Source language | API output |
|---|---|---|---|
| Q1 | English | English | [View output](images/q1.png) |
| Q2 | English | English | [View output](images/q2.png) |
| Q3 | Hebrew | Hebrew | [English input](images/q3-english.png) · [Hebrew input](images/q3-hebrew.png) |
| Q4 | Hebrew | Hebrew | [English input](images/q4-english.png) · [Hebrew input](images/q4-hebrew.png) |
| Q5 | English | Hebrew | [View output](images/q5.png) |
| Q6 | English | No relevant source | [View output](images/q6-null.png) |

---
# Decision Log

## 1. Heading-Based Chunking Instead of Fixed-Size Chunking

**Decision:**

Split documents using their existing Markdown heading structure.

**Reasoning:**

- The provided documents already have a consistent heading hierarchy.
- Splitting by headings helps preserve complete topics within individual chunks.
- Retaining the heading hierarchy provides additional context for semantic retrieval.

## 2. Combining Two Embedding Models

**Decision:**

Use both `paraphrase-multilingual-MiniLM-L12-v2` and `intfloat/multilingual-e5-small`, combining their retrieval rankings using RRF.

**Reasoning:**

- I initially experimented with each model independently.
- During testing, I noticed that some questions retrieved useful passages with one model while the other failed to retrieve those same passages.
- Rather than relying on either model alone, I combined their rankings to improve retrieval coverage.
- RRF was chosen because it combines rankings instead of assuming that similarity scores from different models are directly comparable.

### Retrieval Experiments

The following examples demonstrate differences in retrieval results between the two embedding models and illustrate the reasoning behind combining their rankings using RRF.

<details>
<summary><strong>Timeline question — E5 succeeds, MiniLM misses</strong></summary>

**E5 — Successful retrieval**

![E5 successful timeline retrieval](images/e5-successful-timeline.png)

**MiniLM — Unsuccessful retrieval**

![MiniLM unsuccessful timeline retrieval](images/MiniLM-unsuccess-timeline.png)

**Combined retrieval using RRF**

![Combined timeline retrieval](images/combined-success-timeline.png)

</details>

<details>
<summary><strong>VAT question — MiniLM succeeds, E5 misses</strong></summary>

**MiniLM — Successful retrieval**

![MiniLM successful VAT retrieval](images/MiniLM-success-vat.png)

**E5 — Unsuccessful retrieval**

![E5 unsuccessful VAT retrieval](images/e5-unsuccess-vat.png)

**Combined retrieval using RRF**

![Combined VAT retrieval](images/combined-vat-success.png)

</details>

## 3. In-Memory NumPy Storage Instead of a Vector Database

**Decision:**

Store document embeddings in memory using NumPy rather than introducing ChromaDB or another dedicated vector database.

**Reasoning:**

- The dataset contains only 12 relatively small documents, resulting in 100 chunks.
- At this scale, calculating cosine similarity directly with NumPy is sufficient.
- A dedicated vector database would introduce additional setup and infrastructure without providing a meaningful benefit for this particular task.

This decision also reflects a lesson from a previous machine learning project: a more complex solution is not necessarily a better one. In that project, I experimented with architectures such as ResNet and VGGNet alongside EfficientNet, even though the additional complexity was not necessary.

For this project, I prioritized an approach that was sufficient for the actual dataset rather than introducing unnecessary infrastructure.

# Unsuccessful Experiment

Initially, I tested each embedding model independently. Neither consistently retrieved the relevant passages across all test questions. In some cases, one model retrieved relevant passages that the other missed.

This showed that relying on a single embedding model could limit retrieval coverage, leading me to experiment with combining their rankings using Reciprocal Rank Fusion (RRF).

# Limitations

- **In-memory embeddings:** Document embeddings are regenerated whenever the application starts. Persisting them would avoid repeated computation.
- **Heading-dependent chunking:** The chunking strategy relies on consistent Markdown heading structures and may not work as well with unstructured documents.

# Time spent
Approximately 8 hours