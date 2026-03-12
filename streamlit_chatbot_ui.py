import streamlit as st
from src.parser.xml_parser import parse_xml
from src.utils.document_builder import build_documents
from src.embeddings.embedder import get_embeddings
from src.database.vector_store import save_document, clear_store, get_store_size
from src.agent.chatbot import ask_question

FIXED_XML_PATH = "data/xml_files/insurance_semantic_large.xml"
MAX_EMBED_CHARS = 1400
OVERLAP_CHARS = 150

st.set_page_config(page_title="Insurance Semantic AI", page_icon="AI", layout="wide")


def split_text(text: str, max_chars: int = MAX_EMBED_CHARS, overlap: int = OVERLAP_CHARS):
    text = (text or "").strip()
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    parts = []
    start = 0

    while start < len(text):
        end = start + max_chars
        part = text[start:end]
        parts.append(part)

        if end >= len(text):
            break

        start = end - overlap

    return parts


def prepare_documents_for_embedding(documents):
    prepared = []

    for doc in documents:
        content = doc["content"]
        metadata = dict(doc.get("metadata", {}))

        parts = split_text(content, MAX_EMBED_CHARS, OVERLAP_CHARS)

        if not parts:
            continue

        if len(parts) == 1:
            prepared.append({
                "content": parts[0],
                "metadata": metadata
            })
        else:
            total_parts = len(parts)
            for idx, part in enumerate(parts, start=1):
                part_metadata = dict(metadata)
                part_metadata["chunk_part"] = idx
                part_metadata["chunk_parts"] = total_parts

                prepared.append({
                    "content": part,
                    "metadata": part_metadata
                })

    return prepared


def load_knowledge_base(xml_path: str):
    clear_store()

    parsed_data = parse_xml(xml_path)
    documents = build_documents(parsed_data, source_file=xml_path)
    prepared_documents = prepare_documents_for_embedding(documents)

    for i, doc in enumerate(prepared_documents, start=1):
        try:
            embedding = get_embeddings(doc["content"])
            save_document(doc, embedding)
        except Exception as e:
            raise RuntimeError(
                f"Error indexando chunk {i}/{len(prepared_documents)} "
                f"(chunk_type={doc['metadata'].get('chunk_type')}): {e}"
            )

    return len(parsed_data), len(documents), len(prepared_documents)


if "loaded" not in st.session_state:
    st.session_state.loaded = False

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hola. Ya puedo ayudarte a consultar reglas, program units, parametros IN/OUT, forms y codigo relacionado del XML cargado."
        }
    ]


st.title("Insurance Semantic AI")
st.caption("Consulta semantica sobre XML, reglas de negocio, program units, forms y codigo referenciado")

with st.sidebar:
    st.header("Configuracion")
    st.write(f"XML fijo: {FIXED_XML_PATH}")
    st.write(f"Tamano maximo por chunk para embeddings: {MAX_EMBED_CHARS} caracteres")

    if st.button("Cargar / Recargar conocimiento", use_container_width=True):
        try:
            items_count, original_chunks, indexed_chunks = load_knowledge_base(FIXED_XML_PATH)
            st.session_state.loaded = True
            st.success(
                f"XML cargado correctamente. "
                f"Items: {items_count} | Chunks originales: {original_chunks} | "
                f"Chunks indexados: {indexed_chunks}"
            )
        except Exception as e:
            st.session_state.loaded = False
            st.error(f"Error al cargar el XML: {e}")

    st.divider()
    st.subheader("Estado")
    st.write(f"Base cargada: {'Si' if st.session_state.loaded else 'No'}")
    st.write(f"Documento actual: {FIXED_XML_PATH}")
    st.write(f"Documentos indexados en memoria: {get_store_size()}")

    st.divider()
    st.subheader("Preguntas sugeridas")
    st.markdown("- Que regla habla de inspeccion?")
    st.markdown("- Cual es la program unit de emision de poliza?")
    st.markdown("- Que parametros OUT devuelve CREATE_QUOTE?")
    st.markdown("- Muestrame el codigo relacionado con RULE-001")
    st.markdown("- Que formulario se usa para registrar reclamos?")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


prompt = st.chat_input("Escribe tu pregunta aqui...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not st.session_state.loaded:
            response = "Primero debes cargar el XML desde la barra lateral."
            st.markdown(response)
        else:
            try:
                with st.spinner("Analizando contexto semantico..."):
                    response = ask_question(prompt)
                st.markdown(response)
            except Exception as e:
                response = f"Ocurrio un error al procesar la pregunta: {e}"
                st.error(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
