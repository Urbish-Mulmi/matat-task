# Design

## 1. Chunking

- Each `.md` file starts with a `#` document title and is structured into `##` sections and `###` subsections.
- Documents are split using `##` and `###` headings so that each chunk represents a complete topic rather than an arbitrary portion of text.
- Each chunk retains its heading hierarchy (`document title > section > subsection`) followed by the corresponding section text. This preserves context when generating embeddings and providing retrieved passages to the LLM.
- Lines starting and ending with `*` (italic metadata notes) are ignored because they contain developer notes rather than customer-facing content.
- The resulting document collection contains **100 chunks**.

**Limitation:** This approach relies on consistent Markdown heading structures. Documents without the expected `##` and `###` headings may not be chunked correctly.

## 2. Embedding Generation

I used the Sentence Transformers library to load pretrained multilingual embedding models and generate vector representations of document chunks and incoming questions.

Two embedding models are used:

- `paraphrase-multilingual-MiniLM-L12-v2`
- `intfloat/multilingual-e5-small`

Both models support multilingual semantic similarity. However, they differ in their input requirements:

| Model | Input format |
|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | No query or passage prefix required |
| `intfloat/multilingual-e5-small` | Uses `query:` and `passage:` prefixes for questions and document chunks respectively |

Each chunk is converted into a numerical embedding vector. The same process is applied to incoming questions to enable semantic similarity comparison.

## 3. Embedding and Retrieval

Both embedding models independently generate embeddings for the document chunks and incoming questions.

Each model performs its own similarity search and returns a ranked list of relevant chunks.

I combine the two ranked lists using **Reciprocal Rank Fusion (RRF)** rather than directly combining similarity scores. This avoids relying on scores from different models that may operate on different scales.

The combined ranking is then used to select the most relevant passages for the question.

## 4. Vector Storage

Instead of using a dedicated vector database such as ChromaDB, I generate document embeddings at application startup and keep them in memory as NumPy arrays.

NumPy matrix operations are sufficient for calculating cosine similarity across the 100 document chunks.

This keeps the implementation lightweight and avoids introducing additional infrastructure for a relatively small dataset.

**Trade-off:** Since embeddings are held in memory rather than persisted, they must be regenerated whenever the application restarts.

---

# Decision Log

## 1. Heading-Based Chunking Instead of Fixed-Size Chunking

**Decision:** Split documents using their existing Markdown heading structure.

**Reasoning:**
- The provided documents already have a consistent heading hierarchy.
- Splitting by headings helps preserve complete topics within individual chunks.
- Retaining the heading hierarchy provides additional context for semantic retrieval.

**Trade-off:** This approach depends on consistent document formatting and does not handle arbitrary unstructured documents as effectively.

## 2. Combining Two Embedding Models

**Decision:** Use both `paraphrase-multilingual-MiniLM-L12-v2` and `intfloat/multilingual-e5-small`, combining their retrieval rankings using RRF.

**Reasoning:**

I initially experimented with each model independently. During testing, I noticed that some questions retrieved useful passages with one model while the other failed to retrieve those same passages.

Rather than relying on either model alone, I combined their rankings to improve retrieval coverage.

RRF was chosen because it combines rankings instead of assuming that similarity scores from different models are directly comparable.

## 3. In-Memory NumPy Storage Instead of a Vector Database

**Decision:** Store document embeddings in memory using NumPy rather than introducing ChromaDB or another dedicated vector database.

**Reasoning:**

The dataset contains only 12 relatively small documents, resulting in 100 chunks.

At this scale, calculating cosine similarity directly with NumPy is sufficient. A dedicated vector database would introduce additional setup and infrastructure without providing a meaningful benefit for this particular task.

This decision also reflects a lesson from my previous machine learning project: choosing a more complex or larger solution does not automatically make it a better solution. I used EfficientNet for image classification, but spent time experimenting with larger alternatives such as ResNet and VGGNet without a clear need for that additional complexity.

For this project, I prioritized an approach that was sufficient for the actual dataset rather than introducing unnecessary infrastructure.

**Trade-off:** The embeddings are not persisted between application restarts, so they need to be generated again at startup. For this dataset, the additional startup work is acceptable.

---

# Retrieval Experiments

The following examples demonstrate the retrieval differences between the two embedding models and how Reciprocal Rank Fusion (RRF) combines their results.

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