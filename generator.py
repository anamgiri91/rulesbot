from groq import Groq
from config import GROQ_API_KEY, LLM_MODEL

_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


def generate_response(query, retrieved_chunks):
    """
    Generate a grounded answer from retrieved rule chunks.

    `retrieved_chunks` is the ranked list returned by retrieve(). Each item is
    a dict with:
      - "text"     : the chunk text
      - "game"     : the game name
      - "distance" : similarity score from ChromaDB

    The prompt explicitly limits the model to the retrieved context so answers
    stay tied to the local rulebooks instead of the model's general knowledge.
    """
    if not retrieved_chunks:
        return (
            "I couldn't find anything relevant in the loaded rule books. "
            "Try rephrasing your question — or check that your ingestion pipeline is working."
        )

    if _client is None:
        return (
            "Groq API key is missing. Add GROQ_API_KEY to your .env file, "
            "then restart the app."
        )

    context_blocks = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"Chunk {index}\n"
            f"Game: {chunk['game']}\n"
            f"Rule text:\n{chunk['text']}"
    )
    context = "\n\n---\n\n".join(context_blocks)

    # The system prompt is the grounding contract for the LLM. If the answer is
    # not supported by the chunks, the model should say so instead of guessing.
    system_prompt = """You are a rules assistant for board games. Answer questions using ONLY the provided retrieved rule text. Do not use any outside knowledge, do not invent rules, and do not guess. If the answer is not contained in the supplied text, say so clearly. Identify which game the answer comes from by name, and make it clear that your answer is based on that game's retrieved rule text. If you cannot find the answer in the provided chunks, respond with: "I'm sorry, I couldn't find an answer to that question in the loaded rule books." """

    # The user message contains both the original question and the retrieved
    # rule text. Keeping them together makes the model's task explicit.
    user_message = f"Question: {query}\n\nRetrieved Rule Text:\n{context}"

    try:
        response = _client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
    except Exception as exc:
        return f"Sorry, I couldn't generate a response because the LLM request failed: {exc}"

    return response.choices[0].message.content
