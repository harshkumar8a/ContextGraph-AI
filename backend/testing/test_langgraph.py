from backend.graph.graph_builder import (
    rag_graph
)


query = "What is a data structure?"


response = rag_graph.invoke({
    "question": query
})


print("\n" + "=" * 80)

print("\n❓ QUESTION:\n")
print(response["question"])

print("\n" + "=" * 80)

print("\n📄 CONTEXT:\n")
print(response["context"])

print("\n" + "=" * 80)

print("\n🤖 ANSWER:\n")
print(response["answer"])

print("\n" + "=" * 80)

print("\n📚 SOURCES:\n")
print(response["sources"])