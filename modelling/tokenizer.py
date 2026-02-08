from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import GPT2Tokenizer
import os
import json

def train_and_load_tokenizer(data, vocab_size=50000):
    # 1. Initialize tokenizer
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # 2. Train the tokenizer
    # We create an iterator over our cleaned data
    iterator = (item['de'] + " " + item['en'] for item in data)
    
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, 
        special_tokens=["<|endoftext|>", "[PAD]", "[BOS]", "[EOS]", "[UNK]"]
    )
    tokenizer.train_from_iterator(iterator, trainer)

    # 3. Save vocab and merges to load into GPT2Tokenizer
    # GPT2Tokenizer expects vocab.json and merges.txt
    if not os.path.exists("tokenizer_files"):
        os.makedirs("tokenizer_files")
        
    tokenizer.model.save("tokenizer_files")
    
    # 4. Load as GPT2Tokenizer
    # Note: GPT2Tokenizer uses <|endoftext|> as BOS/EOS by default, we map them manually
    gpt_tokenizer = GPT2Tokenizer(
        vocab_file="tokenizer_files/vocab.json",
        merges_file="tokenizer_files/merges.txt",
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]"
    )
    
    return gpt_tokenizer