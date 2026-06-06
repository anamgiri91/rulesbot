# RulesBot

RulesBot is a retrieval-augmented board game rules assistant. It lets users ask natural-language questions about supported board games, retrieves the most relevant rulebook passages from a local ChromaDB vector store, and asks a Groq-hosted language model to answer only from those retrieved passages.

The goal is simple: make rulebook lookups faster while keeping answers grounded in the actual loaded rules.

## What It Does

- Loads plain-text rulebooks from the `docs/` folder.
- Splits each rulebook into overlapping text chunks so important rules are easier to retrieve.
- Stores those chunks in ChromaDB with sentence-transformer embeddings.
- Searches the vector database when a user asks a question.
- Sends the retrieved rule text to Groq for answer generation.
- Returns a concise answer that names the game and avoids unsupported guesses.
- Provides a Gradio chat UI for local use.

## Supported Rulebooks

The repository currently includes rule summaries for:

- Catan
- Clue
- Codenames
- Monopoly
- Pandemic
- Risk
- Ticket to Ride
- Uno

You can add more games by placing additional `.txt` files in `docs/`. The app derives the game name from the filename, so `ticket_to_ride.txt` becomes `Ticket To Ride`.

## How The App Works

RulesBot follows a standard RAG pipeline:

1. **Ingestion**

   `app.py` calls `run_ingestion()` on startup. If the ChromaDB collection is empty, the app loads every `.txt` file from `docs/`, chunks each file, embeds the chunks, and stores them in `chroma_db/`.

2. **Chunking**

   `ingest.py` uses a sliding-window chunking strategy. Each chunk is 300 characters with 50 characters of overlap. The overlap helps preserve rules that fall across chunk boundaries.

3. **Retrieval**

   `retriever.py` embeds the user's question and queries ChromaDB for the closest matching chunks. Each result includes the rule text, game name, and distance score.

4. **Generation**

   `generator.py` formats the retrieved chunks into a context block and sends them to Groq. The system prompt instructs the model to answer only from the retrieved rule text and to say when the answer is not available.

5. **Interface**

   `app.py` uses Gradio's `ChatInterface` to provide a local browser-based chat experience.

## Project Structure

```text
rulesbot/
├── app.py              # Gradio UI, startup orchestration, and chat handler
├── config.py           # Central settings for model names, paths, and retrieval count
├── ingest.py           # Rulebook loading and chunking
├── retriever.py        # ChromaDB storage and semantic retrieval
├── generator.py        # Grounded LLM response generation with Groq
├── docs/               # Loaded board game rule documents
├── specs/              # Architecture notes and design documentation
├── chroma_db/          # Local persisted vector database, created after ingestion
├── requirements.txt    # Python dependencies
└── .env.example        # Example environment variables
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create your environment file:

```bash
cp .env.example .env
```

Open `.env` and set your Groq API key:

```bash
GROQ_API_KEY=your_groq_api_key_here
```

Run the app:

```bash
python app.py
```

Gradio will print a local URL, usually `http://127.0.0.1:7860`.

## Rebuilding The Vector Store

ChromaDB persists embeddings in `chroma_db/`. If you edit files in `docs/`, change the chunking strategy, or want a clean re-ingestion, delete the vector store and restart:

```bash
rm -rf chroma_db/
python app.py
```

On restart, RulesBot will rebuild the vector store from the current documents.

## Example Questions

- Can two players claim the same route in Ticket to Ride?
- What happens if you roll a 7 in Catan?
- How does the Spymaster give clues in Codenames?
- What happens when a city gets a fourth disease cube in Pandemic?
- How do you get out of Jail in Monopoly?

## Notes On Grounding

RulesBot is designed to answer from retrieved context, not from the model's general board game knowledge. If retrieval does not surface the answer, the assistant should say that it could not find the answer in the loaded rulebooks.

This design makes the app more trustworthy for rules questions because the response is tied to the local documents you provide.
