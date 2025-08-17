class Config:
    # Document processing
    PDF_FOLDER = "data/docs"
    MAX_CHUNK_SIZE = 150
    MIN_CHUNK_SIZE = 30
    
    # Embedding model
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    
    # Retrieval settings
    TOP_K_RESULTS = 5
    SIMILARITY_THRESHOLD = 0.4
    
    # Response settings
    MAX_ANSWER_LENGTH = 250
    UNKNOWN_RESPONSE = "I don't know."