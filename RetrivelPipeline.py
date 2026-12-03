#Overall Architecture
#USER QUESTION -> Convert Question to Embedding -> Search ChromaDB -> Retrieve Top N Relevant Chunks -> Build Context -> Send Context + Question to LLM -> Generate Answer

#Reload ChromaDB
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_ibm import WatsonxLLM

client = chromadb.PersistentClient(
    path="./invoice_db"
)

collection = client.get_collection(
    name="invoice_collection"
)

#Load Embedding Model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

#Get User Question
user_question = input("Ask your question: ")

#Generate Query Embedding
query_embedding = model.encode(
    user_question,
    convert_to_numpy=True
).tolist()

#Search ChromaDB
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

#View Results
#print(results)

#Display Metadata
for metadata in results["metadatas"][0]:
    print("File:", metadata["file_name"])
    print("Invoice:", metadata["invoice_id"])
    print("Amount:", metadata["total_amount"])
    
#Build Context from Retrieved Chunks
retrieved_docs = results["documents"][0]
context = "\n\n".join(retrieved_docs)
print(context)

#Load LLM
llm = WatsonxLLM(
    model_id="meta-llama/llama-3-3-70b-instruct",
    url="https://eu-de.ml.cloud.ibm.com",
    apikey="ZOVq5CLGjS4U5zaprFljSdf64JdMZYRwLH6i14qqfWwn",
    project_id="d6a39f03-4227-433b-889d-7bf74769c708"
)

#Create Prompt
prompt = f"""
You are an invoice assistant.

Answer the question using ONLY the provided invoice information.

Context:
{context}

Question:
{user_question}
"""

#Send to LLM
response = llm.invoke(prompt)

print(response)