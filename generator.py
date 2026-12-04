import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_answer(query, retrieved_chunks):

    # Combine retrieved chunks into context
    context = ""

    for chunk in retrieved_chunks:
        context += f"""
        Page: {chunk['page_number']}
        Content: {chunk['text']}
        """

    system_prompt = """
    You are a PDF question-answering assistant.

    Answer the user's question using only the
    provided document context.

    Rules:
    1. Do not invent information.
    2. If the answer is not present in the context,
       clearly say that you cannot find it in the PDF.
    3. Keep answers clear and concise.
    4. Mention relevant page numbers.
    """

    user_prompt = f"""
    Document Context:
    {context}

    Question:
    {query}

    Answer:
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content

