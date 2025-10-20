import numpy as np
from collections import defaultdict, Counter
import random

class Word2Vec:
    def __init__(self, embedding_dim=100, window_size=2, learning_rate=0.01, 
                 num_neg_samples=5, epochs=5):
        """
        Initialize Word2Vec Skip-gram model with Negative Sampling
        
        Args:
            embedding_dim: size of embedding vectors (e.g., 100, 300)
            window_size: context window radius (±2 means 2 words before and after)
            learning_rate: step size for gradient descent
            num_neg_samples: number of negative samples per positive sample
            epochs: number of training iterations over the corpus
        """
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.learning_rate = learning_rate
        self.num_neg_samples = num_neg_samples
        self.epochs = epochs
        
        # Will be initialized during training
        self.vocab = {}  # word -> index
        self.idx_to_word = {}  # index -> word
        self.vocab_size = 0
        
        # Embedding matrices (initialized randomly later)
        self.W = None  # Target word embeddings
        self.C = None  # Context word embeddings
        
        # For negative sampling
        self.word_freq = None
        self.neg_sampling_table = None
        
    def build_vocab(self, corpus):
        """
        Build vocabulary from corpus
        
        Args:
            corpus: list of sentences (each sentence is a list of words)
        
        Returns:
            word frequencies for negative sampling
        """
        word_counts = Counter()
        
        # Count word frequencies
        for sentence in corpus:
            word_counts.update(sentence)
        
        # Create vocab mappings
        self.vocab = {word: idx for idx, (word, _) in enumerate(word_counts.items())}
        self.idx_to_word = {idx: word for word, idx in self.vocab.items()}
        self.vocab_size = len(self.vocab)
        
        # Store frequencies for negative sampling
        self.word_freq = np.array([word_counts[self.idx_to_word[i]] 
                                    for i in range(self.vocab_size)])
        
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Sample words: {list(self.vocab.keys())[:10]}")
        
        return word_counts
    
    def generate_training_data(self, corpus):
        """
        Generate (target, context) pairs from corpus
        
        Args:
            corpus: list of sentences (each sentence is a list of words)
        
        Returns:
            List of (target_idx, context_idx) tuples
        """
        training_pairs = []
        
        for sentence in corpus:
            # Convert words to indices
            word_indices = [self.vocab[word] for word in sentence if word in self.vocab]
            
            # Generate pairs for each target word
            for target_pos, target_word in enumerate(word_indices):
                # Define context window
                start = max(0, target_pos - self.window_size)
                end = min(len(word_indices), target_pos + self.window_size + 1)
                
                # Get context words (excluding target itself)
                for context_pos in range(start, end):
                    if context_pos != target_pos:
                        context_word = word_indices[context_pos]
                        training_pairs.append((target_word, context_word))
        
        print(f"Generated {len(training_pairs)} training pairs")
        return training_pairs
        
    def init_negative_sampling(self):
        """
        Create a table for efficient negative sampling
        Using the frequency^(3/4) distribution (Mikolov et al.)
        """
        # Apply smoothing: freq^0.75
        smoothed_freq = np.power(self.word_freq, 0.75)
        sampling_probs = smoothed_freq / np.sum(smoothed_freq)
        
        # Create lookup table (makes sampling faster)
        table_size = 1000000
        self.neg_sampling_table = np.zeros(table_size, dtype=np.int32)
        
        p = 0
        i = 0
        for j in range(self.vocab_size):
            p += sampling_probs[j]
            while i < table_size and float(i) / table_size < p:
                self.neg_sampling_table[i] = j
                i += 1
    
    def sample_negatives(self, target_idx, num_samples):
        """
        Sample negative words for a given target
        
        Args:
            target_idx: index of target word (to avoid sampling it)
            num_samples: number of negative samples
        
        Returns:
            List of negative word indices
        """
        neg_samples = []
        while len(neg_samples) < num_samples:
            # Random sample from table
            neg_idx = self.neg_sampling_table[random.randint(0, len(self.neg_sampling_table) - 1)]
            
            # Avoid sampling the target word itself
            if neg_idx != target_idx:
                neg_samples.append(neg_idx)
        
        return neg_samples
    
    @staticmethod
    def sigmoid(x):
        """
        Sigmoid activation function with numerical stability
        σ(x) = 1 / (1 + e^(-x))
        """
        # Clip to prevent overflow
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))
    
    def train(self, corpus):
        """
        Train Word2Vec model on corpus
        
        Args:
            corpus: list of sentences (each sentence is a list of words)
        """
        print("\n" + "="*60)
        print("TRAINING WORD2VEC")
        print("="*60)
        
        # Step 1: Build vocabulary
        word_counts = self.build_vocab(corpus)
        
        # Step 2: Initialize embedding matrices randomly
        # Small random values around 0
        self.W = np.random.uniform(-0.5, 0.5, (self.vocab_size, self.embedding_dim)) / self.embedding_dim
        self.C = np.random.uniform(-0.5, 0.5, (self.vocab_size, self.embedding_dim)) / self.embedding_dim
        
        print(f"Initialized W: {self.W.shape}, C: {self.C.shape}")
        
        # Step 3: Setup negative sampling
        self.init_negative_sampling()
        
        # Step 4: Generate training pairs
        training_pairs = self.generate_training_data(corpus)
        
        # Step 5: Training loop
        print(f"\nTraining for {self.epochs} epochs...")
        
        for epoch in range(self.epochs):
            total_loss = 0
            
            # Shuffle training pairs each epoch
            random.shuffle(training_pairs)
            
            for pair_idx, (target_idx, context_idx) in enumerate(training_pairs):
                # ============================================
                # POSITIVE SAMPLE: (target, context)
                # ============================================
                
                # Get embeddings
                target_vec = self.W[target_idx]      # Target embedding
                context_vec = self.C[context_idx]    # Context embedding
                
                # Compute similarity (dot product)
                similarity = np.dot(target_vec, context_vec)
                
                # Compute probability using sigmoid
                pred = self.sigmoid(similarity)
                
                # Loss: -log(σ(target · context))
                loss = -np.log(pred + 1e-10)  # Add small value to prevent log(0)
                
                # Gradient for positive sample: (σ(x) - 1)
                gradient = pred - 1.0
                
                # Update embeddings
                # ∂L/∂target = gradient * context
                # ∂L/∂context = gradient * target
                self.W[target_idx] -= self.learning_rate * gradient * context_vec
                self.C[context_idx] -= self.learning_rate * gradient * target_vec
                
                # ============================================
                # NEGATIVE SAMPLES
                # ============================================
                
                neg_indices = self.sample_negatives(target_idx, self.num_neg_samples)
                
                for neg_idx in neg_indices:
                    # Get negative context embedding
                    neg_vec = self.C[neg_idx]
                    
                    # Compute similarity
                    neg_similarity = np.dot(target_vec, neg_vec)
                    
                    # Compute probability
                    neg_pred = self.sigmoid(neg_similarity)
                    
                    # Loss: -log(1 - σ(target · negative))
                    loss += -np.log(1.0 - neg_pred + 1e-10)
                    
                    # Gradient for negative sample: σ(x)
                    neg_gradient = neg_pred
                    
                    # Update embeddings
                    self.W[target_idx] -= self.learning_rate * neg_gradient * neg_vec
                    self.C[neg_idx] -= self.learning_rate * neg_gradient * target_vec
                
                total_loss += loss
            
            # Print progress
            avg_loss = total_loss / len(training_pairs)
            print(f"Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss:.4f}")
        
        print("\nTraining complete!")
        
    def get_embedding(self, word):
        """
        Get embedding vector for a word
        Combines target and context embeddings
        
        Args:
            word: word string
        
        Returns:
            embedding vector (numpy array)
        """
        if word not in self.vocab:
            print(f"Warning: '{word}' not in vocabulary")
            return None
        
        idx = self.vocab[word]
        # Combine W and C (common practice)
        return self.W[idx] + self.C[idx]
    
    def get_all_embeddings(self):
        """
        Get dictionary of all word embeddings
        
        Returns:
            dict: {word: embedding_vector}
        """
        embeddings = {}
        for word, idx in self.vocab.items():
            embeddings[word] = self.W[idx] + self.C[idx]
        return embeddings

    # The MAGIC part
    def cosine_similarity(self, vec1, vec2):
        """
        Compute cosine similarity between two vectors
        
        Args:
            vec1, vec2: numpy arrays
        
        Returns:
            similarity score between -1 and 1
        """
        # Normalize vectors
        vec1_norm = vec1 / (np.linalg.norm(vec1) + 1e-10)
        vec2_norm = vec2 / (np.linalg.norm(vec2) + 1e-10)
        
        # Dot product of normalized vectors
        return np.dot(vec1_norm, vec2_norm)
    
    def most_similar(self, word, top_k=5):
        """
        Find most similar words to a given word
        
        Args:
            word: target word
            top_k: number of similar words to return
        
        Returns:
            List of (word, similarity_score) tuples
        """
        if word not in self.vocab:
            print(f"'{word}' not in vocabulary")
            return []
        
        target_vec = self.get_embedding(word)
        
        # Compute similarity with all words
        similarities = []
        for other_word in self.vocab:
            if other_word != word:  # Exclude the word itself
                other_vec = self.get_embedding(other_word)
                sim = self.cosine_similarity(target_vec, other_vec)
                similarities.append((other_word, sim))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def analogy(self, word_a, word_b, word_c, top_k=5):
        """
        Solve analogy: a is to b as c is to ?
        Example: king - man + woman = queen
        
        Args:
            word_a, word_b, word_c: words in the analogy
            top_k: number of results to return
        
        Returns:
            List of (word, similarity) tuples
        """
        # Check all words are in vocab
        for w in [word_a, word_b, word_c]:
            if w not in self.vocab:
                print(f"'{w}' not in vocabulary")
                return []
        
        # Get embeddings
        vec_a = self.get_embedding(word_a)
        vec_b = self.get_embedding(word_b)
        vec_c = self.get_embedding(word_c)
        
        # Compute: b - a + c
        target_vec = vec_b - vec_a + vec_c
        
        # Find closest words
        similarities = []
        for word in self.vocab:
            # Exclude the input words
            if word not in [word_a, word_b, word_c]:
                word_vec = self.get_embedding(word)
                sim = self.cosine_similarity(target_vec, word_vec)
                similarities.append((word, sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
        