import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import logging
from transformers import AutoTokenizer
import numpy as np
import csv

logger = logging.getLogger(__name__)

class NoiseDataset(Dataset):
    def __init__(self, file_path, tokenizer_path, max_length=256):

        with open(file_path, "r", encoding="utf-8") as f:
            # Read the first 2KB to sample the file structure
            sample = f.read(2048)

        # Use csv.Sniffer to guess the delimiter
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\\t ")
            delimiter = dialect.delimiter
        except csv.Error:
            # Fallback heuristic if Sniffer is unsure
            if "," in sample:
                delimiter = ","
            elif " " in sample:
                delimiter = " "
            else: # "\t" in sample:
                delimiter = "\t"

        print(f"[{file_path}] Detected delimiter: {repr(delimiter)}")

        try:
            self.df = pd.read_csv(file_path,  sep=delimiter,  # Explicitly match your file's space delimiter
            quotechar='"',  # Protect spaces inside quotes
           # header=None,
            engine="python")  # Use Python engine for robust whitespace/quote parsing)
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        except pd.errors.EmptyDataError:
            raise ValueError(f"Dataset file is empty: {file_path}")
        except pd.errors.ParserError as e:
            raise ValueError(f"Could not parse CSV file: {e}")
        
        self.texts = self.df['text'].values
        self.noisy_labels = self.df['label'].values
        self.clean_labels = self.df['gt'].values

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.max_length = max_length

        self.num_classes = len(np.unique(self.clean_labels))
        self.noise_rate = (self.noisy_labels != self.clean_labels).mean()

        logger.info(f"Dataset loaded from {file_path}")
        logger.info(f"Total samples: {len(self.df)}")
        logger.info(f"Number of classes: {self.num_classes}")
        logger.info(f"Noise rate: {self.noise_rate:.2%}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.texts[idx]
        noisy_label = self.noisy_labels[idx]
        clean_label = self.clean_labels[idx]
        #group = self.groups[idx]

        # tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'noisy_label': torch.tensor(noisy_label, dtype=torch.long),
            'clean_label': torch.tensor(clean_label, dtype=torch.long),
            #'group': group,
            'text': text,
            'sample_id': idx
        }

def create_dataloader(file_path, tokenizer_path, batch_size, max_length=256, shuffle=True):

    dataset = NoiseDataset(file_path, tokenizer_path, max_length)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True
    )
    
    return dataloader#, dataset
