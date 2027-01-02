import chromadb
from sentence_transformers import SentenceTransformer

print("Loading RAG model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./travel_db")

collection = client.get_or_create_collection(
    name="travel_knowledge"
)

travel_data = [
    "Goa is famous for Baga Beach, Calangute Beach and Fort Aguada.",
    "Manali attractions include Solang Valley, Hadimba Temple and Mall Road.",
    "Kerala is famous for Munnar, Alleppey Backwaters and Kochi.",
    "Jaipur attractions include Hawa Mahal, Amber Fort and City Palace.",
    "Mumbai attractions include Gateway of India, Marine Drive and Juhu Beach.",
    "Shimla attractions include Mall Road, Kufri and The Ridge.",
    "Goa is suitable for beach holidays and water sports.",
    "Manali is suitable for mountain trips and adventure activities.",
    "Kerala is known for backwaters, hill stations and nature tourism.",
    "Jaipur is famous for forts, palaces and historical tourism."
]

if collection.count() == 0:
    embeddings = model.encode(travel_data).tolist()

    collection.add(
        documents=travel_data,
        embeddings=embeddings,
        ids=[str(i) for i in range(len(travel_data))]
    )

def search_travel_info(question):
    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=3
    )

    return results["documents"][0]


if __name__ == "__main__":
    while True:
        question = input("\nAsk travel question: ")

        if question.lower() == "exit":
            break

        results = search_travel_info(question)

        print("\nRetrieved Travel Information:")

        for result in results:
            print("-", result)