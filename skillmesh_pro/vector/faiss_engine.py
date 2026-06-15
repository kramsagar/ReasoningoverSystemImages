
import faiss,pickle
from sentence_transformers import SentenceTransformer

class VectorEngine:
    def __init__(self):
        self.model=SentenceTransformer('all-MiniLM-L6-v2')
