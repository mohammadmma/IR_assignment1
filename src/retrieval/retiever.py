import heapq
from src.evaluation.similarity import cosine_similarity


def retrieve_documents(
    test_vectors,
    train_vectors,
    test_norms,
    train_norms,
    top_k=5
):

    results = {}

    total_tests = len(test_vectors)

    print("\nRetrieving similar documents...")

    for idx, (test_doc, test_vector) in enumerate(test_vectors.items()):

        similarities = []

        test_norm = test_norms[test_doc]
        trin_norm = train_norms[train_doc]

        for train_doc, train_vector in train_vectors.items():

            similarity = cosine_similarity(
                test_vector,
                train_vector,
                test_norm,
                trin_norm
            )

            similarities.append(
                (train_doc, similarity)
            )

        top_documents = heapq.nlargest(
            top_k,
            similarities,
            key=lambda x: x[1]
        )

        results[test_doc] = top_documents

        if (idx + 1) % 10 == 0:
            print(f"{idx + 1}/{total_tests} processed")

    return results