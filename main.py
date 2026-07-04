import os
from pathlib import Path
from src.preprocessing.preprocess import preprocess
from src.vectorization.tfidf import compute_df, compute_idf, compute_tfidf
from src.vectorization.keyword_extraction import extract_keywords
from src.vectorization.vocabulary_builder import build_dictionary
from src.vectorization.vectorizer import build_vectors
from src.evaluation.similarity import compute_vector_norms
from src.retrieval.retiever import retrieve_documents



TRAIN_PATH = Path("dataset/train")
TEST_PATH = Path("dataset/test")



def load_documents(folder_path):
    documents = {}

    files = os.listdir(folder_path)

    for filename in files:
        file_path = os.path.join(folder_path, filename)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            tokens = preprocess(text)
            documents[filename] = tokens

        except Exception as e:
            print(f"Error reading {filename}: {e}")

    return documents


train_docs = load_documents(TRAIN_PATH)

print("Train documents:", len(train_docs))




# compute df
df = compute_df(train_docs)

# compute idf
idf = compute_idf(df, len(train_docs))

print("Vocabulary size:", len(idf))

print("Number of train docs:", len(train_docs))
print(os.listdir(TRAIN_PATH)[:5])

train_tfidf = compute_tfidf(train_docs, idf)

print("TF-IDF completed")



# extract keywords
document_keywords = extract_keywords(train_tfidf)

print("Keywords extracted")


# build dictionary
dictionary = build_dictionary(document_keywords)

print("Dictionary size:", len(dictionary))


# build train vectors
train_vectors = build_vectors(
    train_tfidf,
    dictionary
)

print("Train vectors created")

# load test docs
test_docs = load_documents(TEST_PATH)

print("Test documents:", len(test_docs))


# compute tfidf for test
test_tfidf = compute_tfidf(test_docs, idf)


# build test vectors
test_vectors = build_vectors(
    test_tfidf,
    dictionary
)

print("Test vectors created")


print(len(train_vectors))
print(len(test_vectors))


train_norms = compute_vector_norms(train_vectors)

test_norms = compute_vector_norms(test_vectors)

print("Norms computed")

results = retrieve_documents(
    test_vectors,
    train_vectors,
    test_norms,
    train_norms,
    top_k=5
)

for test_doc, docs in list(results.items())[:3]:

    print("=" * 60)
    print("Test Document:", test_doc)
    print()

    for rank, (doc_name, score) in enumerate(docs, start=1):

        print(f"{rank}. {doc_name} ---> Similarity: {score:.4f}")

    print()

with open("results.txt", "w", encoding="utf-8") as f:

    for test_doc, docs in results.items():

        f.write("=" * 60 + "\n")

        f.write(f"Test Document: {test_doc}\n\n")

        for rank, (doc_name, score) in enumerate(docs, start=1):

            f.write(
                f"{rank}. {doc_name} ---> Similarity: {score:.4f}\n"
            )

        f.write("\n")

print("Results saved in results.txt")