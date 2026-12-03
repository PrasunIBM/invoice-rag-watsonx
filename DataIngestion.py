
# from pypdf import PdfReader

# def read_single_pdf(file_path):
#     reader = PdfReader(file_path)
#     x=reader.pages[0].extract_text(extraction_mode='layout')
#     print(x)
    
#     full_text = []
    
#     for page in reader.pages:
#         #text = page.extract_text()
#         text = page.get_contents()
#         print(text)
#         if text:
#             full_text.append(text)
            
#     return "\n".join(full_text)

# # Example usage
# pdf_text = read_single_pdf("C:/Prasun/Project/Invoice Processing/Invoices/Build a RAG agent with LangGraph, Python, and watsonx.ai.pdf")
# print(pdf_text)

# from PyPDF2 import PdfReader  # Or: from pypdf import PdfReader

# # Load the PDF file
# #reader = PdfReader("C:/Prasun/Project/Invoice Processing/Invoices/Build a RAG agent with LangGraph, Python, and watsonx.ai.pdf")
# reader = PdfReader("C:/Prasun/Personal/MyCV/Prasun_Ghoshal_Resume_v0_4.pdf")

# # Get total number of pages
# print(f"Total pages: {len(reader.pages)}")

# # Loop through all pages and extract text
# for page_num, page in enumerate(reader.pages):
#     print(f"--- Page {page_num + 1} ---")
#     print(page.extract_text())

from pdf2image import convert_from_path
import os
from PyPDF2 import PdfReader
import pytesseract
import re
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb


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

#pdf_file = "C:/Prasun/Project/Invoice Processing/Invoices/7SIGMA1.pdf"

def extract_invoice_data(all_text):

    data = {}

    invoice_no = re.search(
        r'(?:Invoice\s*(?:No|Number|ID|#))[:\s]*([A-Za-z0-9\-\/]+)',
        all_text,
        re.IGNORECASE
    )
    
    order_no = re.search(
        r'(?:Order\s*No)[:\s]*([0-9\/\-]+)',
        all_text,
        re.IGNORECASE
    )
    
    total_amount = re.search(
        r'(?:Total|Grand\s*Total)[:₹$\s]*([\d,]+\.\d{2})',
        all_text,
        re.IGNORECASE
    )
    
    data["Invoice Id"] = invoice_no.group(1) if invoice_no else ""
    data["Order No"] = order_no.group(1) if order_no else ""
    data["Total Amount"] = total_amount.group(1) if total_amount else ""

    return data

# Store all invoice records
invoice_records = []

# Loop through all PDFs
for file_name in os.listdir(INVOICE_FOLDER):

    if file_name.lower().endswith(".pdf"):

        pdf_file = os.path.join(INVOICE_FOLDER, file_name)

        #print(f"Processing: {file_name}")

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

        except Exception as e:

            print(f"Error processing {file_name}: {e}")


# Create DataFrame
df = pd.DataFrame(invoice_records)

# Reorder columns
df = df[
    [
        "File Name",
        "Invoice Id",
        "Order No",
        "Total Amount"
    ]
]
    
# invoice_data = extract_invoice_data(all_text)

# print("Invoice Id:", invoice_data["Invoice Id"])
# print("Order No:", invoice_data["Order No"])
# print("Total Amount:", invoice_data["Total Amount"])

# #print(invoice_data)

# Export to Excel
#df = pd.DataFrame([invoice_data])
df.to_excel(OUTPUT_FILE, index=False)

#print(f"\nExcel report created: {OUTPUT_FILE}")
#print(f"Total invoices processed: {len(df)}")

#Create chunking (10% overlap) & embeddings from all_text using an embedding model langchain in pyhton

#Create Chunks with 10% Overlap
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,  # 10% overlap
    separators=["\n\n", "\n", ".", " ", ""]
)

chunks = text_splitter.split_text(all_text)

print("Total Chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}")
    print(chunk[:200])
    
#Load Embedding Model
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    'sentence-transformers/all-MiniLM-L6-v2'
)

#Generate Embeddings
embeddings = model.encode(
    chunks,
    convert_to_numpy=True
)

#print("Number of Chunks:", len(chunks))
#print("Embedding Shape:", embeddings.shape)

#Store Chunk + Embedding Metadata
chunk_records = []

for i, chunk in enumerate(chunks):

    chunk_records.append({
        "chunk_id": i,
        "text": chunk,
        "embedding": embeddings[i]
    })
    
#Create ChromaDB Collection
client = chromadb.PersistentClient(path="./invoice_db")

collection = client.get_or_create_collection(
    name="invoice_collection"
)

#Store Chunks, Embeddings, and Metadata
for record in chunk_records:

    collection.add(
        ids=[f"{file_name}_{record['chunk_id']}"],

        documents=[record["text"]],

        embeddings=[record["embedding"].tolist()],

        metadatas=[{
            "file_name": file_name,
            "invoice_id": invoice_data["Invoice Id"],
            "order_no": invoice_data["Order No"],
            "total_amount": invoice_data["Total Amount"],
            "chunk_id": record["chunk_id"]
        }]
    )

print("Chunks stored successfully.")

#Verify what is stored
results = collection.get()

print("Records:", len(results["ids"]))
print(results)  
    