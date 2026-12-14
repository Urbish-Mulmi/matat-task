# Chunking Pattern: each ## heading starts a new chunk, and each chunk remembers its file name which begins with single #.

from pathlib import Path  

DOCS_DIR = Path(__file__).parent / "documents"  # documents folder contains data for project


def chunk_file(path):
    """Split one markdown file into one chunk per ## or ### section."""
    title, section, subsection = "", "", ""  # Creates 3 string variables, initially empty
    lines, chunks = [], []  
    #create empty lists to store chunks at end.

    def save():
       
        body = "\n".join(lines).strip()
        if body:  # ignore headings with no text under them
          
            heading = " > ".join(h for h in (title, section, subsection) if h)
            chunks.append({"document": path.name, "passage": f"{heading}\n{body}"})
        lines.clear()

    # extract text from .md files line by line
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):  # extract document title
            title = line[2:]  # removes first 2 characters (# and space)
        elif line.startswith("## "):  # detect new section and save previous chunk
            save()
            section, subsection = line[3:], ""  # extracts text after first 3 characters (## and space), resets subsection
        elif line.startswith("### "):  # detect new subsection and save previous chunk
            save()
            subsection = line[4:]  # extracts text after first 4 characters (### and space)
        elif not (line.startswith("*") and line.endswith("*")):  # skip italic metadata
            lines.append(line)

    save()  # save the last chunk

    return chunks


def load_chunks():
    # Chunk every .md file and combine the results into one list
    return [c for path in sorted(DOCS_DIR.glob("*.md")) for c in chunk_file(path)]



if __name__ == "__main__":
    import json

    chunks = load_chunks()
    lengths = [len(c["passage"]) for c in chunks]
    print(f"{len(chunks)} chunks (min: {min(lengths)} chars, max: {max(lengths)} chars)")

    out_path = Path(__file__).parent / "chunk_output.json"
    out_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved chunk output to {out_path.name}")

    for c in chunks[:2] + chunks[-1:]:
        print(f"--- [{c['document']}]\n{c['passage']}")