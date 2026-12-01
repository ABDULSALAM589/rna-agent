from tools.semantic_scholar import SemanticScholarClient


def test_normalize_semantic_scholar_paper():
    result = SemanticScholarClient._normalize(
        {
            "paperId": "abc",
            "title": "A method",
            "authors": [{"name": "Researcher"}],
            "year": 2025,
            "venue": "Journal",
            "externalIds": {"DOI": "10.1/example"},
            "url": "https://example.test/paper",
            "abstract": "Evidence.",
            "citationCount": 2,
            "openAccessPdf": {"url": "https://example.test/paper.pdf"},
        }
    )
    assert result.external_id == "abc"
    assert result.doi == "10.1/example"
    assert result.open_access_pdf.endswith(".pdf")

