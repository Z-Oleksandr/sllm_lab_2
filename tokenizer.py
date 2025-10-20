from collections import defaultdict, Counter

class BPETokenizer:
    def __init__(self, num_merges=100):
        """Initialize BPE tokenizer

        Args:
            num_merges (int, optional): How many merge operation to perform. Defaults to 100.
        """
        self.num_merges = num_merges
        self.vocab = {}
        self.merges = []
        
    def get_stats(self, word_freqs):
        """Count frequenct of adjacent symbol pairs

        Args:
            word_freqs (_type_): dict of {word: frequency}
            Returns: dict of {(symbol1, symbol2): frequency}
        """
        pairs = defaultdict(int)

        for word, freq in word_freqs.items():
            symbols = word.split()
            
            # Count all adjacent pairs
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
                
        return pairs
    
    def merge_pair(self, pair, word_freqs):
        """Merge the most frequent pair in all words

        Args:
            pair (_type_): tuple of (symblo1, symbol2) to merge
            word_freqs (_type_): dict of {word: frequency}
            Returns: new word_freqs with pair merged
        """
        new_word_freqs = {}
        
        # Create the bigram pattern to find
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word, freq in word_freqs.items():
            # Replace the pair with merged version
            new_word = word.replace(bigram, replacement)
            new_word_freqs[new_word] = freq
            
        return new_word_freqs
    
    def train(self, text):
        """Train BPE on a text corpus

        Args:
            text (_type_): string of training text
        """
        
        # Step 1: Preprocess - split into words and add space marker
        # We use </w> to mark word boundaries
        words = text.lower().split()
        
        # Step 2: Initialize with character-level splits
        # Each word becomes: "h u g </w>" with its frequency
        word_freqs = Counter(words)
        
        # Split each word into characters with end-of-word marker
        word_freqs = {
            ' '.join(list(word) + ['</w>']): freq
            for word, freq in word_freqs.items()
        }
        
        print(f"Initial vocavulary (character level):")
        print(f"Example words: {list(word_freqs.keys())[:5]}\n")
        
        # Step 3: Iteratively merge most frequent pairs
        for i in range(self.num_merges):
            # Count all pairs
            pairs = self.get_stats(word_freqs)
            
            if not pairs:
                break
            
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            
            # Merge this pair in all words
            word_freqs = self.merge_pair(best_pair, word_freqs)
            
            # Record this merge
            self.merges.append(best_pair)
            
            # Print progress
            if i < 10 or i % 10 == 0:
                print(f"Merge {i + 1}: {best_pair[0]} + {best_pair[1]} "
                      f"-> {''.join(best_pair)} (freq: {pairs[best_pair]})")
                
            # Build final vocabulary
            self.vocab = set()
            for word in word_freqs.keys():
                self.vocab.update(word.split())
                
            print(f"\nFinal vocabulary size: {len(self.vocab)}")
            print(f"Sample tokens: {list(self.vocab)[:20]}")
            
    def encode(self, text):
        """Tokenize new text using learned merges

        Args:
            text (string): string to tokenize
            Returns: list of tokens
        """
        # Split into words
        words = text.lower().split()
        
        all_tokens = []
        
        for word in words:
            # Start with character-level split + end marker
            word_tokens = list(word) + ['</w>']
            
            # Apply learned merges in order
            for pair in self.merges:
                i = 0
                while i < len(word_tokens) - 1:
                    if (word_tokens[i], word_tokens[i+1]) == pair:
                        # Merge this pair
                        word_tokens = (
                            word_tokens[:i] + 
                            [''.join(pair)] + 
                            word_tokens[i+2:]
                        )
                        # Don't increment i - check same position again
                        # in case the merge creates a new mergeable pair
                    else:
                        i += 1
            
            all_tokens.extend(word_tokens)
        
        return all_tokens
    
    def decode(self, tokens):
        """Convert tokens back to text

        Args:
            tokens (_type_): list of token string
            Returns: original text
        """
        text= ''.join(tokens)

        # Remove end-of-word markes and add spaces
        text = text.replace('</w>', ' ')
        return text.strip()
    