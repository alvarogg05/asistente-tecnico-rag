# Asistente Técnico RAG

Sistema RAG (Retrieval-Augmented Generation) con API en FastAPI e interfaz web de chatbot para consultar documentación privada en lenguaje natural. El asistente recupera fragmentos relevantes de PDFs, construye un contexto verificable y responde citando las fuentes utilizadas.

## Características

- Extracción y limpieza de texto desde PDFs con `pdfplumber`.
- Chunking por secciones documentales y división de textos largos con `langchain-text-splitters`.
- Indexación vectorial persistente en Chroma.
- Embeddings y generación configurables con Gemini u OpenAI.
- API REST con FastAPI y cliente web ligero en HTML, CSS y JavaScript.
- Respuestas condicionadas exclusivamente al contexto recuperado para reducir alucinaciones.
- Trazabilidad de fuentes por PDF, páginas, sección y similitud.

## Arquitectura

```mermaid
flowchart LR
    A["PDFs privados"] --> B["Extracción de texto"]
    B --> C["Chunking semántico"]
    C --> D["Embeddings"]
    D --> E["Chroma vector store"]
    F["Pregunta del usuario"] --> G["Retriever"]
    E --> G
    G --> H["Prompt con contexto"]
    H --> I["Gemini u OpenAI"]
    I --> J["Respuesta con fuentes"]
```

## Estructura

```text
.
|-- src/asistente_tecnico/      # Paquete principal
|   |-- api.py                  # API FastAPI y servidor web
|   |-- rag.py                  # Pipeline RAG
|   |-- llm.py                  # Clientes Gemini/OpenAI
|   |-- indexing/               # Extracción, chunking e indexación
|   |-- cli/                    # Herramientas de consola
|   `-- web/                    # Interfaz de chatbot
|-- pdfs/                       # PDFs locales ignorados por Git
|-- out/                        # JSONL generado ignorado por Git
|-- vector_store/               # Chroma persistente ignorado por Git
|-- tests/                      # Tests unitarios ligeros
`-- README.md
```

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Edita `.env` y añade al menos la clave del proveedor que vayas a usar:

```env
GEMINI_API_KEY=...
EMBEDDING_PROVIDER=gemini
GENERATION_PROVIDER=gemini
```

También puedes usar OpenAI:

```env
OPENAI_API_KEY=...
EMBEDDING_PROVIDER=openai
GENERATION_PROVIDER=openai
```

## Uso

Coloca tus PDFs en `pdfs/` y ejecuta el pipeline:

```powershell
python extract_text.py
python chunk_text.py
python build_index.py --reset
```

Arranca la API y la interfaz web:

```powershell
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Abre [http://127.0.0.1:8000](http://127.0.0.1:8000).

Comandos alternativos:

```powershell
python query_index.py "resistencia al desgarro" --top-k 5
python ask_rag.py
python search_text.py "talla"
```

## Endpoints

- `GET /health`: estado del índice y proveedores configurados.
- `GET /sources`: PDFs indexados.
- `POST /ask`: pregunta RAG con respuesta, fuentes y modo debug opcional.

Ejemplo:

```json
{
  "question": "¿Qué tallas están disponibles?",
  "top_k": 15,
  "source_file": null,
  "debug": false
}
```

## Privacidad y seguridad

Este repositorio está preparado para ser público:

- `.env` está ignorado por Git.
- `pdfs/*.pdf` está ignorado para no publicar documentación privada.
- `out/` y `vector_store/` están ignorados porque son artefactos generados.
- Las claves se leen desde variables de entorno, nunca desde el código.

Si cambias de proveedor de embeddings, reconstruye el índice con `python build_index.py --reset`, ya que las dimensiones vectoriales pueden variar.
