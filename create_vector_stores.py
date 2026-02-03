import os
from getpass import getpass
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS

def create_and_save_index(folder_path, save_path, embeddings):
    """Loads PDFs from a folder, creates a FAISS index, and saves it to disk."""
    if not os.path.isdir(folder_path):
        print(f"⚠️  WARNING: Directory not found: {folder_path}. Skipping.")
        return

    all_pages = []
    print(f"   -> Loading PDFs from {folder_path}...")
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith('.pdf'):
            file_path = os.path.join(folder_path, filename)
            try:
                loader = PyPDFLoader(file_path)
                all_pages.extend(loader.load())
            except Exception as e:
                print(f"      - ❌ Error loading {filename}: {e}")
    
    if not all_pages:
        print(f"   -> No PDFs found in {folder_path}. Skipping.")
        return

    print("   -> Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(all_pages)

    print("   -> Creating FAISS vector store...")
    vector_store = FAISS.from_documents(split_docs, embeddings)

    print(f"   -> Saving index to {save_path}...")
    vector_store.save_local(save_path)
    print(f"   -> ✅ Index saved successfully for {os.path.basename(folder_path)}.")


def main():
    """Main function to run the pre-processing for all law categories."""
    print("--- Starting Legal Document Pre-processing ---")

    # Get API key securely
    try:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
             api_key = getpass("Please enter your Google API Key: ")
    except Exception as e:
        print(f"Could not read API key. Error: {e}")
        return

    # Initialize the embedding model
    print("\n-> Initializing embedding model...")
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    except Exception as e:
        print(f"❌ Failed to initialize embedding model: {e}")
        return
    print("-> Embedding model ready.")

    # Define paths
    pdf_folders = {
        "Central Motor Vehicle Rules": "data/Central Motor Vehicle Rules",
        "Consumer Act (E-Commerce)": "data/Consumer Act",
        "Property Rights (Model Tenancy Act)": "data/Property Rights"
    }
    
    index_save_dir = "faiss_indexes"
    os.makedirs(index_save_dir, exist_ok=True)

    # Process each law category
    for law_name, pdf_folder in pdf_folders.items():
        print(f"\n--- Processing: {law_name} ---")
        save_path = os.path.join(index_save_dir, law_name.replace(" ", "_").replace("(", "").replace(")", "").lower())
        create_and_save_index(pdf_folder, save_path, embeddings)

    print("\n--- ✅ All documents have been processed and indexed successfully! ---")
    print("You can now run the Streamlit app.")

if __name__ == "__main__":
    main()
