"""
Step 3: Split the extracted blocks into smaller chunks.

Rules:
  1. A chunk never mixes two different sections.
  2. Inside a section, we add blocks until the chunk reaches MAX_CHARS.
  3. The next chunk starts with the last block of the previous one
     (overlap), so a question and its answer are not separated.
"""

MAX_CHARS = 400


def chunk_blocks(blocks, source_name, max_chars=MAX_CHARS):
    """blocks: output of load_docx().  source_name: the document file name.
    Returns a list like:
    [{'id': 0, 'text': '...', 'source': 'guide.docx', 'section': '2. Attendance Policy'}, ...]"""

    # 1) Group the blocks by section, keeping the original order
    sections = []                     # [(section_name, [text, text, ...]), ...]
    for b in blocks:
        if sections and sections[-1][0] == b["section"]:
            sections[-1][1].append(b["text"])
        else:
            sections.append((b["section"], [b["text"]]))

    # 2) Inside each section, build chunks of about max_chars
    chunks = []
    for section, texts in sections:
        current = []
        for text in texts:
            size = sum(len(t) for t in current) + len(text)
            if current and size > max_chars:
                chunks.append(make_chunk(len(chunks), current, section, source_name))
                # overlap: keep the last block, but only if the chunk had more
                # than one block (otherwise the new chunk would repeat the old one)
                current = [current[-1]] if len(current) > 1 else []
            current.append(text)
        if current:
            chunks.append(make_chunk(len(chunks), current, section, source_name))

    return chunks


def make_chunk(chunk_id, texts, section, source_name):
    # We put the section title inside the text too: it helps the search
    body = "\n".join(texts)
    return {
        "id": chunk_id,
        "text": f"Section: {section}\n{body}",
        "source": source_name,
        "section": section,
    }


# Quick test: python -m rag.chunking
if __name__ == "__main__":
    import glob, os
    from rag.document_loader import load_docx

    path = glob.glob("data/*.docx")[0]
    chunks = chunk_blocks(load_docx(path), os.path.basename(path))
    print("Number of chunks:", len(chunks))
    for c in chunks:
        print("=" * 60)
        print(f"#{c['id']}  ({len(c['text'])} chars)")
        print(c["text"])