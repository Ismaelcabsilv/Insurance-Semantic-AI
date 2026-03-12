from src.parser.xml_parser import parse_xml
from src.utils.document_builder import build_documents
from src.embeddings.embedder import get_embeddings
from src.database.vector_store import save_document, search_similar
from src.agent.chatbot import ask_question

XML_PATH = "data/xml_files/insurance_semantic_large.xml"


def main():
    print("1. Leyendo XML...")
    parsed_data = parse_xml(XML_PATH)
    print(f"Items extraídos del XML: {len(parsed_data)}")

    print("\n2. Construyendo chunks semánticos...")
    documents = build_documents(parsed_data, source_file=XML_PATH)
    print(f"Chunks construidos: {len(documents)}")

    for i, doc in enumerate(documents, start=1):
        print(f"\n--- Chunk {i} ---")
        print(doc["metadata"])
        print(doc["content"][:600])
        if len(doc["content"]) > 600:
            print("...")

    print("\n3. Generando embeddings y guardando chunks...")
    for i, doc in enumerate(documents, start=1):
        embedding = get_embeddings(doc["content"])
        save_document(doc, embedding)
        print(f"Chunk {i} guardado. Tamaño embedding: {len(embedding)}")

    print("\n4. Probando búsqueda semántica...")

    queries = [
        "¿Qué regla habla de inspección?",
        "¿Cuál es la program unit de emisión de póliza?",
        "¿Qué parámetros OUT devuelve CREATE_QUOTE?",
        "Muéstrame el código relacionado con RULE-001",
    ]

    for q in queries:
        print(f"\nConsulta: {q}")
        results = search_similar(q, top_k=3)
        for r in results:
            print(f"Score: {r['score']:.4f}")
            print(r["document"]["metadata"])
            print(r["document"]["content"][:500])
            print("---")

    print("\n5. Probando chatbot...")
    response = ask_question("¿Qué regla habla de inspección?")
    print("Respuesta del bot:")
    print(response)


if __name__ == "__main__":
    main()