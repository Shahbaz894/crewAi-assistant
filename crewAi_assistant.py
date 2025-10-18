from crewai import LLM, Agent, Crew, Process, Task
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource  # Import this even if not directly used
import os
from dotenv import load_dotenv

load_dotenv()

import fitz  # PyMuPDF for PDF handling
import nltk  # For sentence splitting
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

api_key = os.getenv("HUGGINGFACE_API_KEY")

# --- PDF Processing Functions ---

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text("text")  # Use "text" for plain text extraction
    return text

nltk.download('punkt', quiet=True)
def chunk_text(text, chunk_size=1500, chunk_overlap=150):
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= chunk_size:
            current_chunk += sentence + " "  # Add space after each sentence
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + " "
    chunks.append(current_chunk.strip())  # Add the last chunk
    return chunks

embedding_model = SentenceTransformer('all-mpnet-base-v2')

def get_embeddings(chunks):
    return embedding_model.encode(chunks)

def create_faiss_index(embeddings):
    d = embeddings.shape[1]
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, int(np.sqrt(len(embeddings))))
    index.train(embeddings)
    index.add(embeddings)
    return index

def search_faiss_index(index, query_embedding, top_k=3):
    D, I = index.search(query_embedding, top_k)
    return D, I

# --- CrewAI Integration ---

# Load PDF and create chunks/embeddings/FAISS index *outside* the Crew
pdf_path = "knowledge\The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND (1).pdf"  # Make sure the PDF is in the same directory
text = extract_text_from_pdf(pdf_path)
chunks = chunk_text(text)
embeddings = np.array(get_embeddings(chunks)).astype('float32')
faiss_index = create_faiss_index(embeddings)

def get_relevant_chunks(question):
    query_embedding = np.array(embedding_model.encode(question)).reshape(1, -1).astype('float32')
    _, I = search_faiss_index(faiss_index, query_embedding)
    relevant_chunks = [chunks[i] for i in I[0]]
    return relevant_chunks

llm = LLM(model="mistralai/Mistral-Small-24B-Base-2501", temperature=0, api_key=api_key)  # Correct: Hugging Face model and API key

agent = Agent(
    role='Medical paper search',
    goal="Accurately answer medical questions based on the provided documents.",
    backstory="You are a highly trained medical professional...",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# Task (Corrected - Proper string formatting and context inclusion)
task = Task(
    description="""Answer the following medical question based on the provided medical encyclopedia: {question}

    Context:
    {relevant_chunks}""",  # Corrected the description
    expected_output="A comprehensive and informative answer...",
    agent=agent,
)

crew = Crew(
    agents=[agent],
    tasks=[task],
    verbose=True,
    process=Process.sequential,
)

question = "What is chest cancer? Suggest medicine for it."
relevant_chunks = get_relevant_chunks(question)

# Format relevant chunks for the prompt (join with newlines)
formatted_chunks = "\n".join(relevant_chunks)

result = crew.kickoff(inputs={"question": question, "relevant_chunks": formatted_chunks})  # Pass formatted chunks

print(result)