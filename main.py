from retriever import retrieve
from generator import generate_answer


while True:

    query = input("\nAsk your PDF (type exit to quit): ")

    if query.lower() == "exit":
        break

    # Step 1: Retrieve relevant chunks
    retrieved_chunks = retrieve(query, top_k=3)

    # Step 2: Generate answer
    answer = generate_answer(query, retrieved_chunks)

    print("\nAnswer:")
    print(answer)