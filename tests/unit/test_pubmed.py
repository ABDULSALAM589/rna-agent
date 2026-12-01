from tools.pubmed import PubMedClient


def test_parse_pubmed_article():
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID>
    <DateCompleted><Year>2024</Year></DateCompleted><Article><ArticleTitle>RNA method</ArticleTitle>
    <Abstract><AbstractText Label="BACKGROUND">First.</AbstractText><AbstractText>Second.</AbstractText></Abstract>
    <AuthorList><Author><ForeName>Ada</ForeName><LastName>Lovelace</LastName></Author></AuthorList>
    <Journal><Title>RNA Journal</Title><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
    </Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/test</ArticleId></ArticleIdList>
    </PubmedData></PubmedArticle></PubmedArticleSet>"""
    result = PubMedClient.parse_articles(xml)
    assert result[0].external_id == "123"
    assert result[0].authors == ["Ada Lovelace"]
    assert result[0].abstract == "First. Second."
    assert result[0].doi == "10.1/test"
    assert result[0].year == 2023

