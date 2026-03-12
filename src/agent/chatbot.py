from langchain_ollama import ChatOllama
from src.database.vector_store import search_similar

_llm = ChatOllama(model="qwen2.5-coder:7b", temperature=0)


def detect_chunk_type(question: str):
    q = question.lower().strip()

    if "pu-" in q or "unit_id" in q:
        return "program_unit"

    if "regla" in q or "rule" in q:
        return "rule"

    if (
        "program unit" in q
        or "program_unit" in q
        or "parametro" in q
        or "parametros" in q
        or "parámetro" in q
        or "parámetros" in q
        or "in/out" in q
        or "params in" in q
        or "params out" in q
        or "out devuelve" in q
        or "out" in q
        or "create_quote" in q
        or "issue_policy" in q
        or "register_claim" in q
    ):
        return "program_unit"

    if (
        "código" in q
        or "codigo" in q
        or "fragmento" in q
        or "referenciado" in q
        or "rule-" in q
        or "related code" in q
    ):
        return "embedding_projection_record"

    if "form" in q or "formulario" in q or "pantalla" in q:
        return "form"

    return None


def build_context(results, max_chars=1000):
    return "\n\n".join(
        f"[Resultado {i} | score={r['score']:.4f}]\n{r['document']['content'][:max_chars]}"
        for i, r in enumerate(results, start=1)
    )


def ask_question(question: str) -> str:
    preferred_chunk_type = detect_chunk_type(question)

    results = search_similar(question, top_k=2, chunk_type=preferred_chunk_type)

    if not results:
        results = search_similar(question, top_k=2)

    if not results:
        return "No encontré documentos relevantes para responder."

    context = build_context(results, max_chars=1000)

    prompt = f"""
Eres un asistente técnico interno de una aseguradora.

Reglas obligatorias:
- Responde solo con el contexto recuperado.
- No inventes información.
- Si preguntan por un PU-XXX, responde usando unit_id, unit_name, unit_type, module y related_form si aparecen.
- Si preguntan por una program unit, devuelve el nombre exacto.
- Si preguntan por parámetros OUT, enuméralos exactamente.
- Si preguntan por código, incluye solo el fragmento relevante.
- Si no encuentras el dato exacto, dilo claramente.

Pregunta:
{question}

Contexto recuperado:
{context}
""".strip()

    response = _llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)