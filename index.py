from ingest import extract_text
from chunking import create_chunk
from embeddings import generate_embeddings
import numpy as np

#extract text from pdf
pages = extract_text("documents/rag.pdf")

#chunks
all_chunks = []

for page in pages:
    chunks = create_chunk(page["text"])

    for chunk in chunks:
        all_chunks.append({
            "text": chunk,
            "page_number": page["page_number"]
        })

#embeddings

texts = []
for chunk in all_chunks:
    texts.append(chunk["text"])

embeddings = generate_embeddings(texts)


#save locally for now using numpy
np.save("storage/embeddings.npy", embeddings)
np.save("storage/chunks.npy", all_chunks)

print("Embeddings and chunks saved successfully.")
print(f"Total chunks created: {len(all_chunks)}")
print(f"Embeddings shape: {embeddings.shape}")