def build_vectors(tfidf_documents, dictionary):

    vectors = {}

    dictionary_index = {
        term: idx for idx, term in enumerate(dictionary)
    }

    vector_size = len(dictionary)

    for doc_name, tfidf_dict in tfidf_documents.items():

        vector = [0.0] * vector_size

        for term, value in tfidf_dict.items():

            if term in dictionary_index:
                idx = dictionary_index[term]
                vector[idx] = value

        vectors[doc_name] = vector

    return vectors