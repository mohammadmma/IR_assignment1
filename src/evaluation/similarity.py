import math

def compute_vector_norms(vectors):

    norms = {}

    for doc_name, vector in vectors.items():

        norm = 0.0

        for value in vector:

            norm += value * value

        norms[doc_name] = math.sqrt(norm)

    return norms

def cosine_similarity(vec1, vec2, norm1, norm2):

    if norm1 == 0 or norm2 == 0:
        return 0

    dot_product = 0.0

    for a, b in zip(vec1, vec2):

        dot_product += a * b

    return dot_product / (norm1 * norm2)
