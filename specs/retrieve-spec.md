# Spec: `retrieve()`

**File:** `retriever.py`
**Status:** Implemented

---

## Purpose

Given a user's natural language query, find the most relevant chunks from the vector store using semantic similarity search. Return them ranked by relevance so that `generate_response()` can use them as context.

---

## Input / Output Contract

**Inputs:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `query` | `str` | The user's natural language question |
| `n_results` | `int` | Maximum number of chunks to return (default: `N_RESULTS` from `config.py`) |

**Output:** `list[dict]`

Each dict in the returned list must contain exactly these keys:

| Key | Type | Description |
|-----|------|-------------|
| `"text"` | `str` | The chunk text |
| `"game"` | `str` | The game name this chunk came from |
| `"distance"` | `float` | Cosine distance score — lower means more similar to the query |

Results should be ordered from most to least relevant (lowest to highest distance). Returns an empty list `[]` if the collection contains no documents.

---

## Design Decisions

The retrieval layer uses ChromaDB's built-in query API and returns a small,
normalized result list for the generator.

---

### Query approach

*Describe how you will use `_collection.query()` to find relevant chunks. What arguments will you pass, and why?*

```
Call `_collection.query()` with:
- `query_texts=[query]` so ChromaDB embeds the user's question.
- `n_results=n_results` so the caller can control how many chunks are returned.
- `include=["documents", "metadatas", "distances"]` so the generator receives
  both the source text and attribution metadata.
```

---

### Return structure

*Sketch out what one item in your return list looks like as a concrete example. Where does each field come from in the query results?*

```
{
    "text": "4- or 5-player game, double routes are allowed...",
    "game": "Ticket To Ride",
    "distance": 0.3444,
}

`text` comes from `results["documents"]`, `game` comes from the stored
metadata, and `distance` comes from ChromaDB's similarity result.
```

---

### Handling the nested result structure

*`_collection.query()` returns nested lists. Describe what index you need to access to get the actual list of results for a single query, and why the nesting exists.*

```
ChromaDB returns one result list per query because it supports batched
queries. RulesBot sends a single query, so the implementation reads index `[0]`
from `documents`, `metadatas`, and `distances`.
```

---

### Relevance threshold

*Will you filter out results above a certain distance score, or return all `n_results` regardless of how relevant they are? What are the tradeoffs of each approach?*

```
The current implementation returns all `n_results`. That keeps the behavior
simple and lets the generator decide whether the provided context is enough.
A future improvement could filter out high-distance results to reduce noisy
context for questions outside the loaded rulebooks.
```

---

### Edge cases

*How does your implementation behave when: (a) the collection is empty, (b) the query matches no chunks well, (c) the query matches chunks from multiple games?*

```
(a) If the collection is empty, return `[]`.
(b) If the query matches poorly, return the nearest chunks anyway; the
    generator is instructed to avoid unsupported answers.
(c) If chunks from multiple games are returned, preserve each chunk's game
    metadata so the final answer can cite the correct source.
```

---

## Implementation Notes

The exact distances can change if the documents or embedding model changes.

**Test query and top result returned:**

```
Query: Can two players claim the same route in Ticket to Ride?
Top result game: Ticket To Ride
Distance score: about 0.34 in the current local vector store
Does it make sense? Yes. The retrieved text discusses double routes.
```

**One thing about the query results that surprised you:**

```
Even very short rule summaries can retrieve well when the query names the game
and uses similar wording to the source document.
```
