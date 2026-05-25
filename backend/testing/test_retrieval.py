from backend.retrieval.retriever import retrieve_and_rerank

query = "What is an algorithm?"

docs = retrieve_and_rerank(query)

print("\n" + "="*80)

for i, doc in enumerate(docs, 1):

    print(f"\nRESULT {i}")
    print("-"*80)

    print("SOURCE:", doc["metadata"].get("source"))
    print("PAGE:", doc["metadata"].get("page"))
    print("SCORE:", round(doc["score"], 4))

    print("\nCONTENT:")
    print(doc["content"][:1000])