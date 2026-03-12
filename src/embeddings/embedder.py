from langchain_ollama import OllamaEmbeddings

_model = OllamaEmbeddings(model="nomic-embed-text")

def get_embeddings(text: str):
    return _model.embed_query(text)