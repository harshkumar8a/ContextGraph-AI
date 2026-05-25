from backend.generation.rag_chain import ask_rag


query = "What is algorithm?"

response = ask_rag(query)

print("\n" + "=" * 80)

print("\n🤖 ANSWER:\n")
print(response["answer"])

print("\n" + "=" * 80)

print("\n📚 SOURCES:\n")
print(response["sources"])

print("\n" + "=" * 80)