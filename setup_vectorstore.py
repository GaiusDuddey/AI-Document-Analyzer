import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()
os.environ["HUGGINGFACEHUB_API_TOKEN"] 

PDF_PATH = "data/documents/sample.pdf"  # Place your PDF here
DB_FAISS_PATH = "faiss_index"

def create_vector_db():
    # 1. Load PDF Document
    if not os.path.exists(PDF_PATH):
        print(f"ERROR: Place a PDF document at {PDF_PATH} first.")
        return
        
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    # 2. Split Text into Chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=100
    )
    texts = text_splitter.split_documents(documents)

    # 3. Create Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'} 
    )

    # 4. Create and Save FAISS Vector Store
    print("Creating FAISS index...")
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    print("FAISS index created and saved successfully.")

if __name__ == "__main__":
    create_vector_db()