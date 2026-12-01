from graph.routing import classify_intent


def test_comparison_routing():
    assert classify_intent("Compare DRfold and NuFold") == "paper_comparison"


def test_literature_routing():
    assert classify_intent("Find papers about RNA templates") == "literature_search"


def test_general_routing():
    assert classify_intent("What is an RNA nucleotide?") == "general_rna_question"


def test_current_field_overview_routes_to_literature():
    query = "Tell me about whats going on for RNA 3D structure prediction as of 2026?"
    assert classify_intent(query) == "literature_search"


def test_evaluation_routing_has_priority_over_comparison_language():
    assert classify_intent("Compare experiment results on the leaderboard") == "evaluation_summary"
