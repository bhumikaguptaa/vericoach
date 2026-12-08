# VeriCoach

A trial balance variance analysis agent for audit teams, built with LangChain and Streamlit.
All company data in this repository is fictional (Prairie Ridge Distribution Co.).

## The two gaps it addresses

**1. The AI trust gap.** AI tools can give confident explanations that nothing supports.
VeriCoach explains a variance only when a retrieved document supports it, cites the file,
and labels the result:

| Label | Meaning |
| --- | --- |
| 🟢 SUPPORTED | The documents explain the whole change |
| 🟡 PARTIALLY SUPPORTED | Only part is explained; the rest is stated |
| 🔴 UNEXPLAINED | No document states a cause; a person should follow up |

**2. The junior staff learning gap.** AI is automating the entry-level work through which new
associates build judgment. In **Coach** mode the agent asks what you think caused a variance
and where you would look, before showing the evidence. **Reviewer** mode answers directly.

## Run it locally

You need Python 3.11 or newer and an OpenAI API key.

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then put your real key in .env
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app from the repository with
   `app.py` as the main file.
3. Under **Advanced settings**, choose Python 3.12 and add this to **Secrets**:
   ```toml
   OPENAI_API_KEY = "your-key-here"
   ```

## Files

| File | What is in it |
| --- | --- |
| `app.py` | Streamlit interface only |
| `agent.py` | System prompt, model, agent loop, memory, terminal output |
| `tools.py` | The four tools and the pandas variance calculations |
| `rag.py` | Loading, splitting, embedding and searching the documents |
| `data/` | Sample trial balances and 11 supporting documents |

## Tools

| Tool | What it does |
| --- | --- |
| `calculate_variance(account)` | Prior, current, $ change and % change for one account |
| `find_material_variances(dollar_threshold, percent_threshold)` | Ranked material accounts, plus sign flips and new or missing accounts |
| `search_documents(query)` | RAG search that returns chunks with their file names |
| `save_finding(account, status, note)` | Appends a finding to `data/findings.csv` |

Every tool returns an error message instead of crashing, so the model can correct itself.
Inputs of the wrong type are rejected by LangChain before the function runs, and the model
receives that message too.

## RAG design

`.txt files → TextLoader → RecursiveCharacterTextSplitter → OpenAI embeddings → FAISS → top 5 chunks`

| Setting | Value | Why |
| --- | --- | --- |
| Chunk size | 400 characters | One decision in minutes or a contract is 1–3 sentences (about 150–350 characters). 400 keeps a decision and its amount together without mixing many topics. |
| Overlap | 80 characters | About one sentence, so a fact on a boundary is not cut off. The splitter prefers paragraph breaks, so overlap only applies when a long paragraph must be split. |
| k | 5 | One variance can have evidence in two or three documents, and the chart of accounts often takes one slot with a definition. At 4, testing sometimes pushed the real evidence out. |
| Minimum similarity | 0.2 | In testing, unrelated text scored under 0.1 and useful chunks as low as 0.25. Weaker chunks are dropped. |
| Embedding model | `text-embedding-3-small` | Cheap and accurate enough for short business text. |
| Vector store | FAISS, in memory | Needs no database or system setup on Streamlit Cloud. Built once, on the first search. |

The similarity cutoff only removes unrelated text. A chunk can be *about* an account without
*explaining* it (the inventory count memo, for example), so the system prompt also tells the
model that a mention is not an explanation.

## How it works: one question from start to finish

Question: **"Why did rent expense increase?"**

1. `app.py` calls `ask_agent(question, history, mode, prior, current)`.
2. `agent.py` adds the question to the history and sends the model three things:
   the **system prompt** (plus the account names and mode instructions), **all messages so far**, and the
   **tool descriptions** (name, docstring and typed inputs of each tool).
3. The model does not answer yet. It replies with a **tool call**:
   `calculate_variance(account="Rent Expense")`. The model cannot run code; it only asks.
4. LangChain runs the Python function. The result (prior $430,000, current $610,000, change
   $180,000, 41.9%) is added to the messages as a **tool message**.
5. The model is called again with the longer message list. It now asks for
   `search_documents(query="rent lease")`.
6. The tool embeds the query, FAISS returns the 5 closest chunks, weak ones are dropped, and
   the text comes back labelled with file names.
7. The model is called a third time. The June 12 minutes support $120,000 of the $180,000, so
   it answers **🟡 PARTIALLY SUPPORTED**, with $60,000 unexplained, and cites the file.
8. This reply has no tool call, so the loop ends.

**Memory.** The model remembers nothing between calls. `ask_agent` returns the full message
list (questions, tool calls, tool results and answers), and `app.py` stores it in
`st.session_state.history`. The next question is added to that list, which is why
"what about marketing?" works. **New conversation** empties the list.

**Uploaded files.** The model never sees the CSV tables directly. They are passed to the tools
through LangChain's `config`, which is invisible to the model.

**Terminal output.** `ask_agent` prints each tool call, its arguments and its result, and
`search_documents` prints the retrieved chunks with their similarity scores.

## Known limitations

- Search matches meaning, not accounting knowledge. A query with only an account name can miss
  a document that describes the event in other words, so the prompt asks for business words
  and a second search.

- Annual amounts in documents are not prorated for the period. The warehouse lease starts
  July 1, so a reviewer should check how much of the $120,000 falls in the period.
- `findings.csv` is shared by everyone using the same deployed app and is erased when the app
  restarts.
- The supporting documents are fixed; only the trial balances can be uploaded.
- Status labels are the model's judgement and need human review. The Legal Fees to Consulting
  Fees case is sometimes labelled SUPPORTED when it should be partial.
- When asked to split an amount by period, the model may assume a calendar year.
