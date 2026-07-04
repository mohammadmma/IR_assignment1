
def extract_keywords(tfidf_documents):

    document_keywords = {}

    for doc_name, tfidf_dict in tfidf_documents.items():

        sorted_terms = sorted(
            tfidf_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )

        top_k = max(1, int(len(sorted_terms) * 0.10))

        keywords = [
            term for term, _ in sorted_terms[:top_k]
        ]

        document_keywords[doc_name] = keywords

    return document_keywords