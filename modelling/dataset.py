import re
import torch
from torch.utils.data import Dataset
from datasets import load_dataset

# Defined whitelist from instructions
WHITELIST = set("abcdefghijklmnopqrstuvwxyz ÄÖÜäöüß ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?()[]{}:;-&$@#%£€/\\|_+*¥")

def clean_sentence(text):
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'http\S+', '', text)
    text = "".join([c for c in text if c in WHITELIST or c.isspace()])
    text = text.lower()
    
    # Remove excess whitespace
    return " ".join(text.split())

def filter_dataset(dataset_split, min_len=5, max_len=64, max_ratio=1.5):
    cleaned_data = []
    
    for example in dataset_split:
        src = clean_sentence(example['translation']['de'])
        tgt = clean_sentence(example['translation']['en'])
        
        src_len = len(src.split())
        tgt_len = len(tgt.split())
        
        # Length check
        if not (min_len <= src_len <= max_len) or not (min_len <= tgt_len <= max_len):
            continue
            
        # Aspect ratio check (avoid cases where one sentence is vastly longer than the other)
        if src_len / tgt_len > max_ratio or tgt_len / src_len > max_ratio:
            continue
            
        cleaned_data.append({'de': src, 'en': tgt})
        
    return cleaned_data

class TranslationDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=64):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        src_text = item['de']
        tgt_text = item['en']

        # 1. Tokenize ONLY the text (no special tokens yet)
        src_encoding = self.tokenizer(src_text, truncation=True, max_length=self.max_length - 2, return_tensors="pt")
        tgt_encoding = self.tokenizer(tgt_text, truncation=True, max_length=self.max_length - 2, return_tensors="pt")
        
        # 2. Get IDs
        src_ids = src_encoding['input_ids'].squeeze(0)
        tgt_ids = tgt_encoding['input_ids'].squeeze(0)
        
        # 3. Manually add [BOS] and [EOS]
        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id
        
        src_tensor = torch.cat([torch.tensor([bos_id]), src_ids, torch.tensor([eos_id])])
        tgt_tensor = torch.cat([torch.tensor([bos_id]), tgt_ids, torch.tensor([eos_id])])
        
        # 4. Pad manually 
        pad_id = self.tokenizer.pad_token_id
        
        def pad_tensor(t, length, value):
            if len(t) < length:
                return torch.cat([t, torch.full((length - len(t),), value, dtype=torch.long)])
            return t[:length]

        return {
            'src': pad_tensor(src_tensor, self.max_length, pad_id),
            'tgt': pad_tensor(tgt_tensor, self.max_length, pad_id)
        }