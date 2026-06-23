from asistente_tecnico.indexing.chunk_text import (
    detect_section_title,
    split_pages_into_sections,
    split_section_into_chunks,
)


def test_detect_section_title_accepts_common_headings():
    assert detect_section_title("REQUISITOS TECNICOS") == "REQUISITOS TECNICOS"
    assert detect_section_title("2.1 Material principal") == "2.1 Material principal"


def test_detect_section_title_rejects_index_noise():
    assert detect_section_title("REQUISITOS ................. 12") is None


def test_split_pages_into_sections_keeps_page_range():
    pages = [
        {"source_file": "demo.pdf", "page": 1, "text": "REQUISITOS TECNICOS\nTexto inicial"},
        {"source_file": "demo.pdf", "page": 2, "text": "Texto posterior"},
    ]

    sections = split_pages_into_sections(pages)

    assert len(sections) == 1
    assert sections[0].page_start == 1
    assert sections[0].page_end == 2


def test_split_section_into_chunks_builds_traceable_id():
    pages = [{"source_file": "demo.pdf", "page": 1, "text": "REQUISITOS TECNICOS\nTexto inicial"}]
    section = split_pages_into_sections(pages)[0]

    chunks, next_index = split_section_into_chunks(section, "demo.pdf", 0)

    assert next_index == 1
    assert chunks[0]["chunk_id"] == "demo.pdf::p1-1::c0"
    assert "SOURCE=demo.pdf" in chunks[0]["text"]
