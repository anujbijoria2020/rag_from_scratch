import pymupdf as fitz


def extract_text(pdf_path):
    doc = fitz.open(pdf_path)

    pages = []

    for page_number,page in enumerate(doc):
        text=page.get_text()
        pages.append({
            "page_number": page_number + 1,
            "text": text
        })
    return pages

from chunking import create_chunk

if __name__ == "__main__":

    pages = extract_text("documents/rag.pdf")

    for page in pages:
        chunks = create_chunk(page["text"])

        for i,chunk in enumerate(chunks):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Page Number: {page['page_number']}")
            print(chunk)

