import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import ConversationalRetrievalChain 
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace # FIX: Use ChatHuggingFace wrapper
from langchain_classic.memory import ConversationBufferMemory 
# --- Configuration ---
load_dotenv()
DB_FAISS_PATH = "faiss_index"
st.set_page_config(page_title="AI Document Analyzer", layout="wide")

def get_rag_chain():
    # 1. Load Embeddings Model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'} 
    )

    # 2. Load FAISS Vector Store
    if not os.path.exists(DB_FAISS_PATH):
        st.error(f"Vector store not found at '{DB_FAISS_PATH}'. Run setup_vectorstore.py first.")
        return None
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # 3. Load Base LLM and Wrap as Chat Model
    # FIX: Remove endpoint_url to satisfy Pydantic validation. Repo_id is sufficient.
    repo_id = "HuggingFaceH4/zephyr-7b-beta" 
    base_llm = HuggingFaceEndpoint(
        repo_id=repo_id, 
        # endpoint_url=f"https://api-inference.huggingface.co/models/{repo_id}", <--- DELETE THIS LINE
        temperature=0.1,
        max_new_tokens=512,
        huggingfacehub_api_token=os.environ["HUGGINGFACEHUB_API_TOKEN"]
    )
    
    # Wrap the base LLM with the Chat abstraction
    llm = ChatHuggingFace(llm=base_llm) 

    # 4. Create Conversational RAG Chain
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True
    )
    
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm, # Pass the wrapped ChatHuggingFace object
        retriever=retriever,
        memory=memory
    )
    return chain

def main():
    st.title("📄 AI Document Analyzer (RAG Chatbot)")

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # Initialize RAG chain only once
    if st.session_state.conversation is None:
        with st.spinner("Initializing RAG chain..."):
            st.session_state.conversation = get_rag_chain()
            if st.session_state.conversation:
                st.success("RAG System Ready!")

    # Chat UI Logic
    if st.session_state.conversation:
        user_question = st.text_input("Ask a question about your document:", key="user_input")

        if user_question:
            with st.spinner("Generating response..."):
                response = st.session_state.conversation.invoke({"question": user_question})
                st.session_state.chat_history.append({"user": user_question, "ai": response["answer"]})
            
            # Display chat history (newest first)
            for message in reversed(st.session_state.chat_history):
                with st.chat_message("user"):
                    st.write(message["user"])
                with st.chat_message("assistant"):
                    st.write(message["ai"])

if __name__ == '__main__':
    main()