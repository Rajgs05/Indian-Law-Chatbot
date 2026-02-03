import streamlit as st
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# --- SECURITY WARNING ---
# This app contains a hard-coded API key. Do not share this file publicly.
API_KEY = "AIzaSyAPn81lonC8uWj1CGQtZyIzxncOdccp0D0"

# --- UI Configuration ---
st.set_page_config(
    page_title="Indian Law Chatbot",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Title and Creator Credit ---
st.title(" Indian Law Chatbot ")
st.markdown("<p style='text-align: right; color: grey;'>Made by Raj Gholap</p>", unsafe_allow_html=True)
st.markdown("---")

# --- Optimized Backend Logic (Caching for Performance) ---

@st.cache_resource(show_spinner="Loading legal knowledge base...")
def load_rag_chain(law_name):
    """
    Loads the pre-built FAISS index from disk and sets up the RAG chain.
    The API key is now passed directly from the global variable.
    """
    # 1. Define index paths
    index_name = law_name.replace(" ", "_").replace("(", "").replace(")", "").lower()
    index_path = os.path.join("faiss_indexes", index_name)

    if not os.path.isdir(index_path):
        st.error(f"Index not found for '{law_name}'. Please run the 'create_vector_stores.py' script first.")
        st.stop()
        
    # 2. Initialize embedding model
    try:
        embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=API_KEY)
    except Exception as e:
        st.error(f"Failed to initialize embedding model: {e}")
        st.stop()

    # 3. Load the pre-built vector store
    try:
        vector_store = FAISS.load_local(index_path, embedding_model, allow_dangerous_deserialization=True)
    except Exception as e:
        st.error(f"Failed to load the vector store for '{law_name}'. Error: {e}")
        st.stop()

    # 4. Create the RAG chain
    prompt_template = """
    You are a helpful legal assistant. Your task is to provide accurate answers to questions based *only* on the provided legal text context.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    INSTRUCTIONS:
    1. Analyze the context thoroughly.
    2. Formulate your answer based exclusively on the information found within the context.
    3. If the context does not contain the answer, state clearly: "The provided legal text does not contain information on this topic."
    4. Do not use any external knowledge or make assumptions.
    5. Quote relevant sections or rules from the context if possible, including the source document name and page number.

    ANSWER:
    """
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key=API_KEY, temperature=0.7)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    return qa_chain

# --- Sidebar for Law Selection (API key input is now removed) ---
with st.sidebar:
    st.header("Configuration")
    selected_law = st.radio(
        "Choose a Legal Area:",
        ("Central Motor Vehicle Rules", "Consumer Act (E-Commerce)", "Property Rights (Model Tenancy Act)"),
        key="law_selection"
    )

# --- Main Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_law" not in st.session_state:
    st.session_state.current_law = None

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about the selected law..."):
    with st.chat_message("user"):
        st.markdown(prompt)

    if st.session_state.current_law != selected_law:
        st.session_state.messages = [] # Clear history on law change
        st.session_state.current_law = selected_law
        st.toast(f"Switched to {selected_law}")

    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # The API key is no longer passed from the sidebar
                qa_chain = load_rag_chain(selected_law)
                response = qa_chain.invoke({"query": prompt})
                answer = response["result"]

                source_pages = set()
                for doc in response["source_documents"]:
                    page = doc.metadata.get('page', 'N/A')
                    source_file = os.path.basename(doc.metadata.get('source', 'Unknown'))
                    if page != 'N/A':
                        source_pages.add(f"{source_file} (page {page + 1})")
                
                sources_text = "\n\n*Sources:* " + ", ".join(sorted(source_pages)) if source_pages else ""
                full_response = answer + sources_text
                
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})

            except Exception as e:
                error_message = f"An error occurred: {str(e)}"
                st.error(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})

