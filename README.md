# VeriCoach

An AI agent that explains changes between two trial balances, built with LangChain and Streamlit.
All company data is fictional.

It addresses two problems in audit work:

- **Trust:** AI can sound confident without evidence. VeriCoach cites a document for every cause
  and labels it 🟢 Supported, 🟡 Partially supported or 🔴 Unexplained.
- **Learning:** junior staff lose practice when AI does the work. **Coach** mode asks for your
  reasoning before showing the evidence. **Reviewer** mode answers directly.

## Run it

You need Python 3.11 or newer and an OpenAI API key.

```bash
git clone https://github.com/bhumikaguptaa/vericoach.git
cd vericoach
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your key to .env
streamlit run app.py
```

To deploy on Streamlit Community Cloud, choose `app.py` as the main file and add
`OPENAI_API_KEY = "your-key"` under Secrets.

## Files

- `app.py`: the web interface
- `agent.py`: system prompt, model and memory
- `tools.py`: the four tools
- `rag.py`: document search
- `data/`: sample trial balances and supporting documents

## Tools

- `calculate_variance`: balances and change for one account
- `find_material_variances`: accounts above the dollar and percent thresholds
- `search_documents`: searches the documents and returns text with file names
- `save_finding`: saves a finding to a CSV file

## Document search (RAG)

Documents are split into chunks, embedded with `text-embedding-3-small` and stored in FAISS.

- **Chunk size 400 characters:** one decision is 1–3 sentences, so it stays in one chunk.
- **Overlap 80:** about one sentence, so facts are not cut in half.
- **5 chunks retrieved:** leaves room for evidence from more than one document.
- **Minimum similarity 0.2:** drops unrelated text.

## How it works

For "Why did rent expense increase?":

1. The model receives the system prompt, the conversation so far and the tool descriptions.
2. It asks for `calculate_variance`. LangChain runs it and sends the result back.
3. It then asks for `search_documents` and gets the matching text.
4. It answers: a $120,000 lease explains part of the $180,000 increase, so 🟡 with $60,000
   unexplained.

**Memory:** the full message list is stored in Streamlit's session state and sent with every new
question, so follow-ups work.

## Limitations

- Status labels are the model's judgement and need human review.
- The model may assume dates, such as a calendar year, that the data does not give.
- Saved findings are shared by all users and reset when the app restarts.
