import numpy as np
from tokenizer import BPETokenizer
from embeddings import Word2Vec

def main_with_tokenizer():
    # Example training corpus
    training_text = """
    hug hug hug hug hug hug hug hug hug hug
    pug pug pug pug pug
    pun pun pun pun pun pun pun pun pun pun pun pun
    bun bun bun bun
    hugs hugs hugs hugs hugs
    """
    
    # Create and train tokenizer
    tokenizer = BPETokenizer(num_merges=10)
    tokenizer.train(training_text)
    
    # Test encoding
    test_sentences = [
        "hug",
        "hugs", 
        "pug",
        "thug",  # New word!
        "unhug"  # New word!
    ]
    
    print("\n" + "="*50)
    print("TESTING TOKENIZER")
    print("="*50)
    
    for sentence in test_sentences:
        tokens = tokenizer.encode(sentence)
        decoded = tokenizer.decode(tokens)
        print(f"\nOriginal: '{sentence}'")
        print(f"Tokens: {tokens}")
        print(f"Decoded: '{decoded}'")

def simple_embeddings_training():
    # Simple corpus
    corpus = [
        ["king", "queen", "man", "woman"],
        ["king", "rules", "kingdom"],
        ["queen", "rules", "kingdom"],
        ["man", "strong"],
        ["woman", "strong"],
        ["king", "man", "royal"],
        ["queen", "woman", "royal"],
    ] * 10  # Repeat for more training data
    
    # Create and train model
    w2v = Word2Vec(
        embedding_dim=50,
        window_size=2,
        learning_rate=0.025,
        num_neg_samples=5,
        epochs=10
    )
    
    w2v.train(corpus)
    
    # Test: get embeddings
    king_vec = w2v.get_embedding("king")
    print(f"\nKing embedding (first 10 dims): {king_vec[:10]}")

def main_with_embeddings():
    print("\n" + "="*60)
    print("PART 2: WORD EMBEDDINGS (Word2Vec)")
    print("="*60)
    
    # Create a richer corpus for better analogies
    corpus = [
        # Gender relationships
        ["king", "man", "royal", "ruler"],
        ["queen", "woman", "royal", "ruler"],
        ["king", "queen", "kingdom"],
        ["man", "woman", "person"],
        ["boy", "girl", "child"],
        ["he", "she", "person"],
        
        # Family relationships
        ["father", "man", "parent"],
        ["mother", "woman", "parent"],
        ["son", "boy", "child"],
        ["daughter", "girl", "child"],
        
        # Adjectives
        ["king", "powerful", "strong"],
        ["queen", "powerful", "strong"],
        ["man", "strong", "brave"],
        ["woman", "strong", "brave"],
        
        # Actions
        ["king", "rules", "kingdom"],
        ["queen", "rules", "kingdom"],
        ["father", "protects", "family"],
        ["mother", "protects", "family"],
    ] * 20 
    
    # Create and train model
    print("\nInitializing Word2Vec model...")
    w2v = Word2Vec(
        embedding_dim=100,      # Larger dimension for better quality
        window_size=3,          # Wider context window
        learning_rate=0.025,
        num_neg_samples=5,
        epochs=20               # More epochs for convergence
    )
    
    w2v.train(corpus)
    
    # ============================================
    # EMBEDDING MAGIC PART 1: Word Similarity
    # ============================================
    print("\n" + "="*60)
    print("🔍 FINDING SIMILAR WORDS")
    print("="*60)
    
    test_words = ["king", "man", "royal", "strong"]
    
    for word in test_words:
        if word in w2v.vocab:
            print(f"\nMost similar to '{word}':")
            similar = w2v.most_similar(word, top_k=3)
            for sim_word, score in similar:
                print(f"  {sim_word:15s} (similarity: {score:.4f})")
    
    # ============================================
    # EMBEDDING MAGIC PART 2: Analogies
    # ============================================
    print("\n" + "="*60)
    print("✨ WORD ANALOGIES (The Magic!)")
    print("="*60)
    
    analogies = [
        ("king", "man", "woman"),      # king - man + woman = queen?
        ("father", "man", "woman"),    # father - man + woman = mother?
        ("boy", "man", "woman"),       # boy - man + woman = girl?
        ("king", "queen", "man"),      # king - queen + man = ?
    ]
    
    for a, b, c in analogies:
        if all(w in w2v.vocab for w in [a, b, c]):
            print(f"\n'{a}' - '{b}' + '{c}' = ?")
            results = w2v.analogy(a, b, c, top_k=3)
            for word, score in results:
                print(f"  {word:15s} (score: {score:.4f})")
    
    # ============================================
    # EMBEDDING MAGIC PART 3: Vector Arithmetic
    # ============================================
    print("\n" + "="*60)
    print("🧮 VECTOR ARITHMETIC")
    print("="*60)
    
    # Show the actual vectors
    if "king" in w2v.vocab and "man" in w2v.vocab:
        king_vec = w2v.get_embedding("king")
        man_vec = w2v.get_embedding("man")
        woman_vec = w2v.get_embedding("woman")
        
        print(f"\nVector magnitudes:")
        print(f"  ||king||  = {np.linalg.norm(king_vec):.4f}")
        print(f"  ||man||   = {np.linalg.norm(man_vec):.4f}")
        print(f"  ||woman|| = {np.linalg.norm(woman_vec):.4f}")
        
        print(f"\nCosine similarities:")
        print(f"  cos(king, queen)  = {w2v.cosine_similarity(king_vec, w2v.get_embedding('queen')):.4f}")
        print(f"  cos(king, man)    = {w2v.cosine_similarity(king_vec, man_vec):.4f}")
        print(f"  cos(man, woman)   = {w2v.cosine_similarity(man_vec, woman_vec):.4f}")

if __name__ == "__main__":
    main_with_embeddings()
