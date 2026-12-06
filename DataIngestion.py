from pdf2image import convert_from_path
import os
from PyPDF2 import PdfReader
import pytesseract
import re
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from sentence_transformers import SentenceTransformer


# Tesseract path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Poppler bin path
poppler_path = "C:/Users/PRASUNGHOSHAL/Downloads/Release-26.09.0-0/poppler-26.09.0/Library/bin"

# Folder containing invoices
INVOICE_FOLDER = "C:/Prasun/Project/Invoice Processing/Invoices"

# Output Excel file
OUTPUT_FILE = "C:/Prasun/Project/Invoice Processing/Invoice_Report.xlsx"

# Create Text Splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " ", ""]
)

# Load Embedding Model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Create ChromaDB Collection
client = chromadb.PersistentClient(
    path="./invoice_db"
)

collection = client.get_or_create_collection(
    name="invoice_collection"
)

def extract_invoice_data(all_text):

    data = {}

    invoice_matches = re.findall(
        r'\d{2}-[A-Z0-9]+-\d{2}',
        all_text
        )

    customer_matches = re.findall(
    r'\d{2}-\d{6}-\d{2,3}',
    all_text
    )

    po_matches = re.findall(
    r'\d+\([A-Z0-9]+\)|\d{8,}',
    all_text
    )

    terms_match = re.search(
    r'NET\d+',
    all_text,
    re.IGNORECASE
    )

    amount_matches = re.findall(
    r'\$([\d,]+\.\d{2})',
    all_text
    )

    data["Invoice Id"] = invoice_matches[0] if invoice_matches else ""
    data["Customer No"] = customer_matches[0] if customer_matches else ""
    data["Customer PO"] = po_matches[0] if po_matches else ""
    data["Payment Terms"] = terms_match.group(0) if terms_match else ""
    data["Total Amount"] = amount_matches[-1] if amount_matches else ""

    return data

# Store all invoice records
invoice_records = []

# Loop through all PDFs
for file_name in os.listdir(INVOICE_FOLDER):

    if file_name.lower().endswith(".pdf"):

        pdf_file = os.path.join(INVOICE_FOLDER, file_name)

        try:

            # Convert PDF to images
            images = convert_from_path(
                pdf_file,
                poppler_path=poppler_path
            )

            all_text = ""

            # OCR each page
            for page_no, image in enumerate(images, start=1):

                text = pytesseract.image_to_string(image)
                all_text += text + "\n"
                
            # Extract invoice data
            invoice_data = extract_invoice_data(all_text)

            # Add file name
            invoice_data["File Name"] = file_name

            invoice_records.append(invoice_data)
            
            # Create chunks for this invoice
            chunks = text_splitter.split_text(all_text)

            # Generate embeddings
            embeddings = model.encode(
                chunks,
                convert_to_numpy=True
            )

            # Store in ChromaDB
            for i, chunk in enumerate(chunks):

                collection.add(
                    ids=[f"{file_name}_{i}"],
                    documents=[chunk],
                    embeddings=[embeddings[i].tolist()],
                    metadatas=[{
                        "file_name": file_name,
                        "invoice_id": invoice_data["Invoice Id"],
                        "customer": invoice_data["Customer No"],
                        "customer_po": invoice_data["Customer PO"],
                        "payment_terms": invoice_data["Payment Terms"],
                        "invoice_total": invoice_data["Total Amount"],
                        "chunk_id": i
                    }]
                )
        except Exception as e:

            print(f"Error processing {file_name}: {e}")

# Create DataFrame
df = pd.DataFrame(invoice_records)

# Reorder columns
df = df[
    [
        "File Name",
        "Invoice Id",
        "Customer No",
        "Customer PO",
        "Payment Terms",
        "Total Amount"
    ]
]
    
# Export to Excel
#df = pd.DataFrame([invoice_data])
df.to_excel(OUTPUT_FILE, index=False)

#Create chunking (10% overlap) & embeddings from all_text using an embedding model langchain in pyhton

# #Create Chunks with 10% Overlap
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=100,  # 10% overlap
#     separators=["\n\n", "\n", ".", " ", ""]
# )

# chunks = text_splitter.split_text(all_text)

# print("Total Chunks:", len(chunks))

# for i, chunk in enumerate(chunks):
#     print(f"\nChunk {i+1}")
#     print(chunk[:200])
    
# #Load Embedding Model
# from sentence_transformers import SentenceTransformer

# model = SentenceTransformer(
#     'sentence-transformers/all-MiniLM-L6-v2'
# )

# #Generate Embeddings
# embeddings = model.encode(
#     chunks,
#     convert_to_numpy=True
# )

# #Store Chunk + Embedding Metadata
# chunk_records = []

# for i, chunk in enumerate(chunks):

#     chunk_records.append({
#         "chunk_id": i,
#         "text": chunk,
#         "embedding": embeddings[i]
#     })
    
# #Create ChromaDB Collection
# client = chromadb.PersistentClient(path="./invoice_db")

# collection = client.get_or_create_collection(
#     name="invoice_collection"
# )

# #Store Chunks, Embeddings, and Metadata
# for record in chunk_records:
    
#     print("Chunk Records Starts :\n")
#     print(
#     file_name,
#     invoice_data["Invoice Id"]
#     )
#     print("Chunk Records Ends :\n")
    
#     collection.add(
#         ids=[f"{file_name}_{record['chunk_id']}"],

#         documents=[record["text"]],

#         embeddings=[record["embedding"].tolist()],

#         metadatas=[{
#             "file_name": file_name,
#             "invoice_id": invoice_data["Invoice Id"],
#             "customer": invoice_data["Customer No"],
#             "customer_po": invoice_data["Customer PO"],
#             "payment_terms": invoice_data["Payment Terms"],
#             "invoice_total": invoice_data["Total Amount"],
#             "chunk_id": record["chunk_id"]
#         }]
#     )

# print("Chunks stored successfully.")

#Verify what is stored
results = collection.get()
#print(results)

invoice_ids = set()

for md in results["metadatas"]:
    invoice_ids.add(md["invoice_id"])

print("\nInvoices in ChromaDB:")

for invoice in sorted(invoice_ids):
    print(invoice)