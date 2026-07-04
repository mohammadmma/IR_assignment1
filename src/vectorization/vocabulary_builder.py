def build_dictionary(document_keywords):

    dictionary = set()

    for keywords in document_keywords.values():
        dictionary.update(keywords)

    return sorted(list(dictionary))