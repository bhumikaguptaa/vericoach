"""
rag.py - loads the supporting documents and searches them (RAG).

RAG = Retrieval-Augmented Generation: instead of hoping the model "knows" why a
balance changed, we find the relevant text first and give it to the model.

Pipeline:  load .txt files -> split into chunks -> embed each chunk
           -> store in FAISS -> embed the question -> return the closest chunks
"""

import os
from functools import lru_cache

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENTS_FOLDER = os.path.join(os.path.dirname(__file__), "data", "documents")

# One business decision in our minutes and contracts is 1-3 sentences, which is
# roughly 150-350 characters. 400 keeps a whole decision (and its amount) in one
# chunk without mixing in many unrelated topics.
CHUNK_SIZE = 400
# About one sentence is repeated between neighbouring chunks, so a fact that falls
# on a boundary is not cut in half.
CHUNK_OVERLAP = 80
# One variance can have evidence in two or three documents (rent: the board minutes
# AND the management commentary), and the chart of accounts often takes a slot with
# a definition. 5 leaves room for both without flooding the model.
TOP_K = 5
# Similarity runs from about 0 (unrelated) to 1 (same meaning). Chunks below this
# are thrown away, so the agent hears "no document found" instead of reading noise.
MIN_SIMILARITY = 0.2


def load_chunks():
    """Read every .txt file and split it into chunks that remember their file name."""
    documents = []
    for file_name in sorted(os.listdir(DOCUMENTS_FOLDER)):
        if file_name.endswith(".txt"):
            loader = TextLoader(os.path.join(DOCUMENTS_FOLDER, file_name), encoding="utf-8")
            for document in loader.load():
                # Keep only the file name (not the full path) so citations are short.
                document.metadata["source"] = file_name
                documents.append(document)

    # "Recursive" means it tries to split at paragraphs first, then lines, then
    # words, so chunks end at natural places.
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                              chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(documents)


# lru_cache runs this once and then reuses the result, so we do not pay to embed
# the documents again on every message.
@lru_cache(maxsize=1)
def get_vector_store():
    """Embed all chunks and put them in an in-memory FAISS index."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    # OpenAI embeddings have length 1, so the inner product is the cosine
    # similarity: a higher score means a closer match.
    return FAISS.from_documents(load_chunks(), embeddings,
                                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)


def retrieve(query):
    """Return the TOP_K closest chunks as (document, similarity) pairs."""
    return get_vector_store().similarity_search_with_score(query, k=TOP_K)
