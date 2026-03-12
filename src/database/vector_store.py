from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

_documents = []
_embeddings = []


def save_document(document, embedding):
    """
    Guarda un documento y su embedding en memoria.
    """
    global _documents, _embeddings

    if document is None or embedding is None:
        raise ValueError("document y embedding son obligatorios.")

    _documents.append(document)
    _embeddings.append(embedding)


def search_similar(query, top_k=5, chunk_type=None):
    """
    Busca documentos similares al query.

    Parámetros:
    - query: texto de búsqueda
    - top_k: cantidad máxima de resultados
    - chunk_type: opcional, filtra por metadata['chunk_type']

    Retorna:
    - lista de dicts con:
        {
            "document": ...,
            "score": ...
        }
    """
    global _documents, _embeddings

    if not _documents or not _embeddings:
        return []

    if not query or not str(query).strip():
        return []

    from src.embeddings.embedder import get_embeddings

    filtered_docs = []
    filtered_embs = []

    for doc, emb in zip(_documents, _embeddings):
        doc_chunk_type = doc.get("metadata", {}).get("chunk_type")

        if chunk_type is None or doc_chunk_type == chunk_type:
            filtered_docs.append(doc)
            filtered_embs.append(emb)

    if not filtered_docs or not filtered_embs:
        return []

    query_embedding = np.array(get_embeddings(query), dtype=np.float32).reshape(1, -1)
    embeddings_matrix = np.array(filtered_embs, dtype=np.float32)

    similarities = cosine_similarity(query_embedding, embeddings_matrix)[0]

    top_k = min(top_k, len(filtered_docs))
    top_indices = similarities.argsort()[-top_k:][::-1]

    results = []
    for i in top_indices:
        results.append({
            "document": filtered_docs[i],
            "score": float(similarities[i])
        })

    return results


def clear_store():
    """
    Limpia todos los documentos y embeddings en memoria.
    """
    global _documents, _embeddings
    _documents = []
    _embeddings = []


def get_store_size():
    """
    Devuelve cuántos documentos hay guardados.
    """
    return len(_documents)


def list_documents():
    """
    Devuelve todos los documentos guardados.
    """
    return _documents