### Chunking
- Each `.md` file starts with a `#` document title and is structured into `##` sections and `###` subsections.
- I split the documents on `##` and `###` headings so each chunk represents one complete topic.
- Each chunk is prefixed with its heading hierarchy (`title > section > subsection`) followed by the section text, giving the embedding model and LLM clear context.
- Lines starting and ending with `*` (italic metadata notes) are ignored, as they are developer notes rather than customer-facing content.
- **Limitation:** This approach relies on consistent markdown heading structure; unstructured documents without `##`/`###` headings would not chunk properly.