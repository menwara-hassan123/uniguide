"""
Step 2: Read a DOCX file and extract its text in order.

The output is a list of "blocks". Each block remembers which section
(heading) it came from, so later we can show the source of an answer.
"""
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def table_to_lines(table):
    """Turn each table row into one readable line.
    Example: 'Code: CS301; Course: Machine Learning; Credits: 3; ...'"""
    rows = table.rows
    headers = [cell.text.strip() for cell in rows[0].cells]
    lines = []
    for row in rows[1:]:
        values = [cell.text.strip() for cell in row.cells]
        pairs = [f"{h}: {v}" for h, v in zip(headers, values)]
        lines.append("; ".join(pairs))
    return lines


def load_docx(file):
    """file can be a path ('data/guide.docx') or a file uploaded in Streamlit.
    Returns a list like: [{'section': '2. Attendance Policy', 'text': '...'}, ...]"""
    doc = Document(file)
    blocks = []
    main_heading = "Introduction"   # Heading 1
    sub_heading = ""                # Heading 2

    # Go through the body in the original order (paragraphs AND tables)
    for element in doc.element.body.iterchildren():
        tag = element.tag.split("}")[-1]   # 'p' = paragraph, 'tbl' = table

        if tag == "p":
            para = Paragraph(element, doc)
            text = para.text.strip()
            if not text:
                continue
            style = para.style.name
            if style == "Heading 1":
                main_heading, sub_heading = text, ""
            elif style == "Heading 2":
                sub_heading = text
            else:
                section = f"{main_heading} > {sub_heading}" if sub_heading else main_heading
                blocks.append({"section": section, "text": text})

        elif tag == "tbl":
            table = Table(element, doc)
            for line in table_to_lines(table):
                blocks.append({"section": main_heading, "text": line})

    return blocks


# Quick test: python -m rag.document_loader
if __name__ == "__main__":
    import glob
    path = glob.glob("data/*.docx")[0]
    for b in load_docx(path):
        print(f"[{b['section']}]  {b['text'][:80]}")