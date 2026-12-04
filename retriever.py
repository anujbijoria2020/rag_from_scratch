import numpy as np
from embeddings import generate_embeddings

def retrieve(query,top_k=5):
    #load stored vectors and chunks

    embeddings = np.load("storage/embeddings.npy")
    chunks = np.load("storage/chunks.npy",allow_pickle=True)

   #generate embedding for the query
    query_embedding = generate_embeddings([query])[0]

   #compute cosine similarity between query embedding and stored embeddings
    scores = np.dot(embeddings,query_embedding)/(np.linalg.norm(embeddings,axis=1)*np.linalg.norm(query_embedding))

    #top indices
    top_indices =  np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "text": chunks[index]["text"],
            "page_number":int( chunks[index]["page_number"]),
            "score":float(scores[index])
        })

    return results

