import os
import re
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

class PolicyRAGSystem:
    def __init__(self, config=None):
        """
        Initializes the RAG system with configuration settings.
        
        Parameters:
        config (object): Configuration object with settings. Uses default if not provided.
        """
        # Set configuration (defaults if none provided)
        self.config = config or self.DefaultConfig()
        
        # Load sentence embedding model
        self.model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        
        # Initialize index and storage
        self.index = None          # FAISS vector index
        self.chunks = []           # Text chunks from documents
        self.metadata = []         # Source metadata for each chunk
        
    class DefaultConfig:
        """
        Default configuration settings for the RAG system.
        These can be overridden by passing a custom config object.
        """
        PDF_FOLDER = "data/docs"             # Location of policy PDFs
        MAX_CHUNK_SIZE = 150                  # Maximum characters per text chunk
        MIN_CHUNK_SIZE = 30                   # Minimum characters per text chunk
        EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Sentence embedding model
        TOP_K_RESULTS = 5                     # Number of top matches to consider
        SIMILARITY_THRESHOLD = 0.4            # Minimum cosine similarity for valid answer
        MAX_ANSWER_LENGTH = 250               # Maximum characters in response
        UNKNOWN_RESPONSE = "I don't know."    # Default response for unknown queries
    
    def load_pdfs(self):
        """
        Processes all PDF files in the configured folder.
        Extracts text and chunks it for embedding.
        """
        # Verify PDF folder exists
        if not os.path.exists(self.config.PDF_FOLDER):
            print(f"Warning: PDF folder not found at {self.config.PDF_FOLDER}")
            return
            
        # Process each PDF file
        for filename in os.listdir(self.config.PDF_FOLDER):
            if filename.endswith('.pdf'):
                filepath = os.path.join(self.config.PDF_FOLDER, filename)
                self._process_pdf(filepath)
    
    def _process_pdf(self, filepath):
        """
        Processes a single PDF file: extracts text and chunks it.
        
        Parameters:
        filepath (str): Full path to the PDF file
        """
        try:
            with open(filepath, 'rb') as f:
                # Initialize PDF reader
                reader = PdfReader(f)
                filename = os.path.basename(filepath)
                
                # Process each page
                for page_num, page in enumerate(reader.pages):
                    # Extract text from page
                    text = page.extract_text()
                    
                    if text:
                        # Split text into manageable chunks
                        self._chunk_text(text, filename, page_num + 1)
        except Exception as e:
            print(f"Error processing {filepath}: {str(e)}")
    
    def _chunk_text(self, text, doc_id, page_num):
        """
        Splits text into semantic chunks while preserving context.
        
        Parameters:
        text (str): Raw text extracted from PDF
        doc_id (str): Source document filename
        page_num (int): Page number in source document
        """
        # Clean text: remove extra whitespace and newlines
        clean_text = re.sub(r'\s+', ' ', text).strip()
        
        # Split into sentences while preserving punctuation
        sentences = re.split(r'(?<=[.!?]) +', clean_text)
        
        # Filter out empty sentences
        valid_sentences = [s.strip() for s in sentences if s.strip()]
        
        current_chunk = ""
        for sentence in valid_sentences:
            # Initialize current chunk if empty
            if not current_chunk:
                current_chunk = sentence
                continue
                
            # Check if adding sentence would exceed max size
            if len(current_chunk) + len(sentence) < self.config.MAX_CHUNK_SIZE:
                current_chunk += " " + sentence
            else:
                # Save chunk if it meets minimum size
                if len(current_chunk) >= self.config.MIN_CHUNK_SIZE:
                    self._add_chunk(current_chunk, doc_id, page_num)
                current_chunk = sentence
        
        # Add final chunk if valid
        if current_chunk and len(current_chunk) >= self.config.MIN_CHUNK_SIZE:
            self._add_chunk(current_chunk, doc_id, page_num)
    
    def _add_chunk(self, text, doc_id, page_num):
        """
        Stores a text chunk with its metadata.
        
        Parameters:
        text (str): Text content
        doc_id (str): Source document filename
        page_num (int): Page number in source document
        """
        self.chunks.append(text)
        self.metadata.append({
            'doc_id': doc_id,  # Source PDF filename
            'page': page_num    # Page number in source
        })
    
    def build_index(self):
        """
        Builds the FAISS vector index from document chunks.
        Must be called after loading PDFs.
        """
        # Check if we have chunks to process
        if not self.chunks:
            raise ValueError("No documents loaded")
            
        # Generate embeddings for all text chunks
        # Embeddings convert text to numerical vectors
        embeddings = self.model.encode(self.chunks)
        
        # Normalize vectors for cosine similarity calculation
        # This transforms vectors to unit length (magnitude 1)
        faiss.normalize_L2(embeddings)
        
        # Create FAISS index for efficient similarity search
        # IndexFlatIP = Index using Inner Product (cosine similarity)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        
        # Add embeddings to index
        self.index.add(embeddings.astype('float32'))
    
    def retrieve_answer(self, question):
        """
        Finds the best answer for a question using semantic search.
        
        Parameters:
        question (str): User's natural language question
        
        Returns:
        dict: Contains 'answer' text and 'doc_id' source
        """
        # Check if index is ready
        if not self.index or self.index.ntotal == 0:
            return {
                "answer": "System not initialized",
                "doc_id": None
            }
            
        # Convert question to embedding vector
        # This transforms the question to same space as document chunks
        query_embed = self.model.encode([question])
        
        # Normalize question vector for cosine similarity
        faiss.normalize_L2(query_embed)
        
        # Perform similarity search in FAISS index
        # Returns top K matches (K = TOP_K_RESULTS)
        similarities, indices = self.index.search(
            query_embed.astype('float32'), 
            self.config.TOP_K_RESULTS
        )
        
        # Check each result in order of similarity
        for i in range(len(similarities[0])):
            # Accept match if above similarity threshold (0.4)
            if similarities[0][i] >= self.config.SIMILARITY_THRESHOLD:
                # Return the best matching chunk
                return {
                    # Truncate answer if needed
                    "answer": self.chunks[indices[0][i]][:self.config.MAX_ANSWER_LENGTH],
                    # Source document filename
                    "doc_id": self.metadata[indices[0][i]]['doc_id']
                }
        
        # No matches above threshold
        return {
            "answer": self.config.UNKNOWN_RESPONSE,
            "doc_id": None
        }