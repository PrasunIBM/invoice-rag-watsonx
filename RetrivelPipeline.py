#Overall Architecture
#USER QUESTION -> Convert Question to Embedding -> Search ChromaDB -> Retrieve Top N Relevant Chunks -> Build Context -> Send Context + Question to LLM -> Generate Answer

#Reload ChromaDB
import chromadb
import re
import os
from sentence_transformers import SentenceTransformer
from langchain_ibm import WatsonxLLM
from dotenv import load_dotenv


#Load Environment Variables
load_dotenv()
WATSONX_URL = os.getenv("WATSONX_URL")
WATSONX_APIKEY = os.getenv("WATSONX_APIKEY")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")
WATSONX_MODEL = os.getenv("WATSONX_MODEL")

params = {
    "max_new_tokens": 300,
    "temperature": 0
}

client = chromadb.PersistentClient(
    path="./invoice_db"
)

collection = client.get_collection(
    name="invoice_collection"
)

all_docs = collection.get()

# print("\nInvoices stored in ChromaDB:\n")

# invoice_set = set()

# for md in all_docs["metadatas"]:
#     invoice_set.add(md.get("invoice_id", ""))

# for inv in sorted(invoice_set):
#     print(inv)

#Load Embedding Model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

#Get User Question
user_question = input("Ask your question: ")

invoice_match = re.search(
    r'\d{2}-[A-Z0-9]+-\d{2}',
    user_question.upper()
)

if invoice_match:

    invoice_number = invoice_match.group()

    print(f"Searching Exact Invoice: {invoice_number}")

    results = collection.get(
        where={"invoice_id": invoice_number}
    )
        
    if len(results["metadatas"]) == 0:
        print(f"Invoice {invoice_number} not found in ChromaDB")
        exit()

    metadata_list = results["metadatas"]
    document_list = results["documents"]

else:

    print("Using Semantic Search")

    query_embedding = model.encode(
        user_question,
        convert_to_numpy=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    
    metadata_list = results["metadatas"][0]
    document_list = results["documents"][0]

#Display Metadata
for metadata in results["metadatas"]:
    print("File:", metadata["file_name"])
    print("Invoice:", metadata["invoice_id"])
    print("Customer:", metadata["customer"])
    print("Customer PO:", metadata["customer_po"])
    print("Payment Terms:", metadata["payment_terms"])
    print("Total Amount:", metadata["invoice_total"])
        
#Build Context from Retrieved Chunks
retrieved_docs = results["documents"][0]
context = "\n\n".join(retrieved_docs)

#Load LLM
llm = WatsonxLLM(
    model_id=WATSONX_MODEL,
    url=WATSONX_URL,
    apikey=WATSONX_APIKEY,
    project_id=WATSONX_PROJECT_ID,
    params=params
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