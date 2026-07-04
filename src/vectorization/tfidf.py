import math
from collections import Counter, defaultdict

def compute_tf(tokens):
    tf_dict = {}

    total_terms = len(tokens)
    term_counts = Counter(tokens)

    for term, count in term_counts.items():
        tf_dict[term] = count / total_terms

    return tf_dict


def compute_df(documents):
    df = defaultdict(int)

    for tokens in documents.values():
        unique_terms = set(tokens)

        for term in unique_terms:
            df[term] += 1

    return df


def compute_idf(df, total_docs):
    idf = {}

    for term, freq in df.items():
        idf[term] = math.log(total_docs / freq)

    return idf

def compute_tfidf(documents, idf):

    tfidf_documents = {}

    for doc_name, tokens in documents.items():

        tf = compute_tf(tokens)

        tfidf = {}

        for term, tf_value in tf.items():
            tfidf[term] = tf_value * idf.get(term, 0)

        tfidf_documents[doc_name] = tfidf

    return tfidf_documents