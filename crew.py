from crewai import LLM, Agent, Crew, Process, Task
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource
import os
from dotenv import load_dotenv
import fitz
import nltk
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import logging

# Configure logging (optional, but highly recommended for debugging)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

load_dotenv()

api_key = os.getenv("HUGGINGFACE_API_KEY")

# --- PDF Processing Functions ---

def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file using PyMuPDF."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text("text")
        logging.info(f"Successfully extracted text from {pdf_path}")
        return text
    except Exception as e:
        logging.error(f"Error extracting text from {pdf_path}: {e}")
        return None  # Or raise the exception if you want to stop execution

nltk.download('punkt', quiet=True)
def chunk_text(text, chunk_size=1500, chunk_overlap=150):
    """Chunks text into smaller pieces, considering sentence boundaries."""
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= chunk_size:
            current_chunk += sentence + " "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + " "
    chunks.append(current_chunk.strip())
    logging.info(f"Created {len(chunks)} chunks from the text.")
    return chunks

embedding_model = SentenceTransformer('all-mpnet-base-v2')

def get_embeddings(chunks):
    """Generates embeddings for a list of text chunks."""
    embeddings = embedding_model.encode(chunks)
    logging.info(f"Generated embeddings for {len(chunks)} chunks.")
    return np.array(embeddings).astype('float32') # Convert to float32 for FAISS

def create_faiss_index(embeddings):
    """Creates a FAISS index for efficient similarity search."""
    d = embeddings.shape[1]
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, int(np.sqrt(len(embeddings))))
    index.train(embeddings)
    index.add(embeddings)
    logging.info("Created FAISS index.")
    return index

def search_faiss_index(index, query_embedding, top_k=3):
    """Searches the FAISS index for the most similar embeddings."""
    D, I = index.search(query_embedding, top_k)
    return D, I

# --- CrewAI Integration ---

# Load PDF and create chunks/embeddings/FAISS index *outside* the Crew
pdf_path = "knowledge/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND (1).pdf"
text = extract_text_from_pdf(pdf_path)

if text is None:  # Handle the case where PDF extraction failed
    logging.error("PDF text extraction failed. Exiting.")
    exit()

chunks = chunk_text(text)
embeddings = get_embeddings(chunks)
faiss_index = create_faiss_index(embeddings)

def get_relevant_chunks(question):
    """Retrieves the most relevant chunks for a given question."""
    query_embedding = np.array(embedding_model.encode(question)).reshape(1, -1).astype('float32')
    _, I = search_faiss_index(faiss_index, query_embedding)
    relevant_chunks = [chunks[i] for i in I[0]]
    logging.info(f"Retrieved {len(relevant_chunks)} relevant chunks.")
    return relevant_chunks

# llm = LLM(model="mistralai/Mistral-Small-24B-Base-2501", temperature=0, api_key=api_key)
llm = LLM(model="mistralai/Mistral-Small-24B-Base-2501", provider="mistral", temperature=0, api_key=api_key)
agent = Agent(
    role='Medical paper search',
    goal="Accurately answer medical questions based on the provided documents.",
    backstory="You are a highly trained medical professional...",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

task = Task(
    description="""Answer the following medical question based on the provided medical encyclopedia: {question}

    Context:
    {relevant_chunks}""",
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

formatted_chunks = "\n".join(relevant_chunks)

logging.info("Starting Crew kickoff...")  # Log before the kickoff
result = crew.kickoff(inputs={"question": question, "relevant_chunks": formatted_chunks})

logging.info("Crew kickoff finished.") # Log after the kickoff

print(result)