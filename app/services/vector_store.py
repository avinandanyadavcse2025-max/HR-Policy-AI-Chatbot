
import uuid
import re
import requests
import chromadb

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# ==========================================
# CONFIGURATION
# ==========================================

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL_NAME = "llama3.2:3b"

CHROMA_DB_PATH = "app/chroma_db"
COLLECTION_NAME = "hr_policy_handbook_v2"

DEFAULT_TOP_K = 5
CANDIDATE_MULTIPLIER = 5
MIN_CANDIDATES = 15
EMBEDDING_BATCH_SIZE = 32

SEMANTIC_WEIGHT = 0.65
BM25_WEIGHT = 0.35


# ==========================================
# LOAD MODELS
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)

print("Loading cross-encoder reranker...")

reranker = CrossEncoder(
    RERANKER_MODEL_NAME,
    device="cpu"
)

print("AI models loaded successfully!")


# ==========================================
# INITIALIZE CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def normalize_text(text):

    return re.sub(
        r"\s+",
        " ",
        str(text).lower()
    ).strip()


def tokenize_text(text):

    return re.findall(
        r"[a-z0-9]+",
        normalize_text(text)
    )


def clean_translated_query(text):

    text = str(text).strip()

    text = re.sub(
        r"^(english search query|search query|translation)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    return text.strip().strip('"').strip("'")


# ==========================================
# MULTILINGUAL QUERY TRANSLATION
# ==========================================

def translate_query_to_english(query):

    prompt = f"""
You are an HR policy search query translator.

Convert the employee question into a clear English
search query.

Rules:
1. Understand English, Hindi and Hinglish.
2. Preserve the exact meaning of the question.
3. Preserve important words and phrases.
4. Do not remove policy terms, dates or conditions.
5. Do not answer the question.
6. Do not add unrelated concepts.
7. Return only the English search query.

Employee question:
{query}

English search query:
"""

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "num_predict": 128
                }
            },
            timeout=45
        )

        response.raise_for_status()

        translated = response.json().get(
            "response",
            ""
        )

        translated = clean_translated_query(
            translated
        )

        if translated:
            return translated

    except requests.RequestException as error:

        print("Translation request failed:", error)

    except (ValueError, KeyError, TypeError) as error:

        print("Translation response error:", error)

    print("Using original query as fallback.")

    return query.strip()


# ==========================================
# QUERY EXPANSION
# ==========================================

def expand_query(query):

    query = normalize_text(query)

    expansions = {
        "annual leave": [
            "annual leave",
            "yearly vacation",
            "paid annual holiday",
            "annual leave entitlement",
            "number of annual leave days",
            "vacation days per year"
        ],

        "leave balance": [
            "leave balance",
            "available leave balance",
            "remaining annual leave",
            "check leave balance with HR",
            "unused leave days"
        ],

        "non-refundable": [
            "non-refundable travel",
            "non-refundable travel booking",
            "check leave balance before booking",
            "available leave balance before travel",
            "confirm leave balance with HR before booking"
        ],

        "travel arrangements": [
            "travel arrangements",
            "travel booking",
            "holiday booking",
            "booking non-refundable travel",
            "leave balance before making travel arrangements"
        ],

        "sick leave": [
            "sick leave",
            "paid sick days",
            "medical leave",
            "sick leave entitlement",
            "number of sick leave days"
        ],

        "work from home": [
            "work from home",
            "remote work",
            "working remotely",
            "remote working policy"
        ],

        "resignation": [
            "resignation",
            "notice period",
            "written notice",
            "employee resignation policy"
        ],

        "maternity leave": [
            "maternity leave",
            "maternity benefits",
            "maternity leave policy"
        ],

        "paternity leave": [
            "paternity leave",
            "paternity benefits",
            "paternity leave policy"
        ]
    }

    expanded = [query]

    for key, terms in expansions.items():

        if key in query:

            expanded.extend(terms)

    return list(dict.fromkeys(expanded))


# ==========================================
# STORE DOCUMENT CHUNKS
# ==========================================

def store_chunks(chunks, filename):

    if not filename:
        raise ValueError("Filename cannot be empty")

    collection.delete(
        where={"filename": filename}
    )

    valid_chunks = [
        chunk for chunk in chunks
        if chunk.get("text", "").strip()
    ]

    if not valid_chunks:
        return 0

    total_stored = 0

    for start in range(
        0,
        len(valid_chunks),
        EMBEDDING_BATCH_SIZE
    ):

        batch = valid_chunks[
            start:start + EMBEDDING_BATCH_SIZE
        ]

        texts = [
            chunk["text"].strip()
            for chunk in batch
        ]

        embeddings = embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        ).tolist()

        ids = [
            uuid.uuid4().hex
            for _ in texts
        ]

        metadatas = [
            {
                "filename": filename,
                "page_number": int(
                    chunk.get("page_number", 1)
                )
            }
            for chunk in batch
        ]

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        total_stored += len(texts)

    return total_stored


# ==========================================
# DELETE DOCUMENT CHUNKS
# ==========================================

def delete_document_chunks(filename):

    if filename:

        collection.delete(
            where={"filename": filename}
        )


# ==========================================
# BM25 KEYWORD SEARCH
# ==========================================

def bm25_search(query, documents, top_k):

    if not documents:
        return []

    tokenized_documents = [
        tokenize_text(item["text"])
        for item in documents
    ]

    tokenized_query = tokenize_text(query)

    if not tokenized_query:
        return []

    bm25 = BM25Okapi(
        tokenized_documents
    )

    scores = bm25.get_scores(
        tokenized_query
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for rank, index in enumerate(
        ranked_indices[:top_k],
        start=1
    ):

        score = float(scores[index])

        if score <= 0:
            continue

        results.append({
            "document": documents[index],
            "bm25_score": score,
            "rank": rank
        })

    return results


# ==========================================
# HYBRID SEARCH + RERANKING
# ==========================================

def search_chunks(query, top_k=DEFAULT_TOP_K):

    if not query or not query.strip():
        return []

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError(
            "top_k must be a positive integer"
        )

    total_chunks = collection.count()

    if total_chunks == 0:
        print("No documents found in ChromaDB.")
        return []

    candidate_k = min(
        max(
            top_k * CANDIDATE_MULTIPLIER,
            MIN_CANDIDATES
        ),
        total_chunks
    )

    # --------------------------------------
    # STEP 1: ORIGINAL + TRANSLATED QUERY
    # --------------------------------------

    original_query = query.strip()

    english_query = translate_query_to_english(
        original_query
    )

    print("Original query:", original_query)
    print("English search query:", english_query)

    search_queries = list(
        dict.fromkeys([
            original_query,
            english_query
        ])
    )

    # --------------------------------------
    # STEP 2: LOAD STORED DOCUMENTS
    # --------------------------------------

    stored = collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []

    all_documents = []

    for text, metadata in zip(
        documents,
        metadatas
    ):

        if not text or not text.strip():
            continue

        metadata = metadata or {}

        all_documents.append({
            "text": text,
            "filename": metadata.get(
                "filename",
                "Unknown document"
            ),
            "page_number": metadata.get(
                "page_number",
                1
            )
        })

    if not all_documents:
        return []

    # --------------------------------------
    # STEP 3: RESULT COLLECTION
    # --------------------------------------

    fused_results = {}

    def document_key(item):

        return (
            item["filename"],
            item["page_number"],
            normalize_text(item["text"])
        )

    # --------------------------------------
    # STEP 4: SEMANTIC SEARCH
    # --------------------------------------

    for search_query in search_queries:

        query_embedding = embedding_model.encode(
            [search_query],
            convert_to_numpy=True,
            show_progress_bar=False
        ).tolist()

        semantic_results = collection.query(
            query_embeddings=query_embedding,
            n_results=candidate_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        semantic_documents = (
            semantic_results.get("documents") or [[]]
        )

        semantic_metadatas = (
            semantic_results.get("metadatas") or [[]]
        )

        semantic_distances = (
            semantic_results.get("distances") or [[]]
        )

        if (
            not semantic_documents
            or not semantic_documents[0]
        ):
            continue

        for rank, (text, metadata, distance) in enumerate(
            zip(
                semantic_documents[0],
                semantic_metadatas[0],
                semantic_distances[0]
            ),
            start=1
        ):

            metadata = metadata or {}

            item = {
                "text": text,
                "filename": metadata.get(
                    "filename",
                    "Unknown document"
                ),
                "page_number": metadata.get(
                    "page_number",
                    1
                ),
                "distance": (
                    float(distance)
                    if distance is not None
                    else None
                )
            }

            key = document_key(item)

            if key not in fused_results:

                fused_results[key] = {
                    **item,
                    "semantic_score": 0.0,
                    "bm25_score": 0.0
                }

            fused_results[key]["semantic_score"] = max(
                fused_results[key]["semantic_score"],
                1 / rank
            )

            current_distance = item["distance"]
            existing_distance = fused_results[key]["distance"]

            if (
                current_distance is not None
                and (
                    existing_distance is None
                    or current_distance < existing_distance
                )
            ):

                fused_results[key]["distance"] = (
                    current_distance
                )

    # --------------------------------------
    # STEP 5: BM25 + QUERY EXPANSION
    # --------------------------------------

    expanded_queries = []

    for search_query in search_queries:

        expanded_queries.extend(
            expand_query(search_query)
        )

    expanded_queries = list(
        dict.fromkeys(expanded_queries)
    )

    for expanded_query in expanded_queries:

        keyword_results = bm25_search(
            expanded_query,
            all_documents,
            candidate_k
        )

        for result in keyword_results:

            item = result["document"]
            key = document_key(item)

            if key not in fused_results:

                fused_results[key] = {
                    **item,
                    "distance": None,
                    "semantic_score": 0.0,
                    "bm25_score": 0.0
                }

            current_score = 1 / result["rank"]

            fused_results[key]["bm25_score"] = max(
                fused_results[key]["bm25_score"],
                current_score
            )

    if not fused_results:
        return []

    # --------------------------------------
    # STEP 6: HYBRID SCORING
    # --------------------------------------

    candidates = list(
        fused_results.values()
    )

    for item in candidates:

        item["hybrid_score"] = (
            SEMANTIC_WEIGHT * item["semantic_score"]
            +
            BM25_WEIGHT * item["bm25_score"]
        )

    candidates.sort(
        key=lambda item: item["hybrid_score"],
        reverse=True
    )

    # --------------------------------------
    # STEP 7: CROSS-ENCODER RERANKING
    # --------------------------------------

    # Score each candidate against both queries.
    # Keep the better score because Hindi/Hinglish
    # translation may not preserve every keyword.

    pairs = []

    for item in candidates:

        for search_query in search_queries:

            pairs.append((
                search_query,
                item["text"]
            ))

    scores = reranker.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    query_count = len(search_queries)

    for index, item in enumerate(candidates):

        candidate_scores = [
            float(scores[
                index * query_count + query_index
            ])
            for query_index in range(query_count)
        ]

        item["rerank_score"] = max(
            candidate_scores
        )

    # --------------------------------------
    # STEP 8: RANK RESULTS
    # --------------------------------------

    # Cross-encoder scores are ranking scores,
    # not probabilities. Do not reject a chunk
    # just because its score is below zero.

    candidates.sort(
        key=lambda item: (
            item["rerank_score"],
            item["hybrid_score"]
        ),
        reverse=True
    )

    # --------------------------------------
    # STEP 9: DEBUG INFORMATION
    # --------------------------------------

    print("\nRetrieval candidates:")

    for item in candidates[:10]:

        print({
            "filename": item["filename"],
            "page": item["page_number"],
            "rerank_score": round(
                item["rerank_score"], 4
            ),
            "hybrid_score": round(
                item["hybrid_score"], 4
            ),
            "text_preview": item["text"][:180]
        })

    final_results = candidates[:top_k]

    print(
        "\nRelevant chunks returned:",
        len(final_results)
    )

    # --------------------------------------
    # STEP 10: FINAL RESULTS
    # --------------------------------------

    return final_results


# ==========================================
# DATABASE STATISTICS
# ==========================================

def get_collection_stats():

    return {
        "collection_name": COLLECTION_NAME,
        "total_chunks": collection.count(),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker_model": RERANKER_MODEL_NAME,
        "search_method": (
            "Original + Multilingual Query Translation + "
            "Hybrid Semantic and BM25 Search + "
            "HR Query Expansion + Cross-Encoder Reranking"
        ),
        "rerank_threshold": None,
        "rerank_filtering": False
    }
