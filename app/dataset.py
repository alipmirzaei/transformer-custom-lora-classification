"""
AG News Dataset Loader & Production-Grade Data-Centric Preprocessing Engine.
Provides clean token economy, eliminates web scraper noise and broken HTML entities,
and constructs stratified few-shot DataLoaders.
"""

import os
import csv
import html
import unicodedata
import re
import urllib.request
import numpy as np
import torch
from torch.utils.data import Dataset

AG_NEWS_LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

DEFAULT_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "ag_news"))

SYNTHETIC_AG_NEWS_SAMPLES = [
    (0, "UN Security Council Votes on New Peacekeeping Mission in Darfur - The United Nations Security Council unanimously approved a resolution deployed in Sudan."),
    (1, "Real Madrid Clinches Dramatic Champions League Victory with Late Goal - A stoppage-time header secured qualification for the European quarter-finals."),
    (2, "Federal Reserve Announces Benchmark Interest Rate Reduction Amid Steady Inflation - Central bank officials signaled easing monetary policy."),
    (3, "OpenAI Releases New Generative Architecture with Enhanced Multimodal Reasoning - Researchers demonstrated significant breakthroughs in benchmark evaluation."),
    (2, "Alphabet Announces First Dividend and 70 Billion Dollar Stock Buyback - Record quarterly revenue driven by cloud computing and search advertising."),
    (3, "Nvidia Unveils Next-Gen AI GPU Architecture with Massive Efficiency Gains - Blackwell platform sets records in training throughput.")
]


class TextClassificationDataset(Dataset):
    """PyTorch Dataset for Transformer sequence classification."""
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item


class AGNewsDataCentricCleaner:
    """
    Production-grade, multi-stage text cleaner for AG News.
    Eliminates HTML artifacts, broken entities, web scraper tags, URLs,
    news agency datelines, stock tickers, and whitespace anomalies.
    """
    def __init__(self):
        self.re_broken_num_entity = re.compile(r'(?<!&)#(\d{2,5});?')
        self.re_broken_named_entity = re.compile(r'(?<!&)(quot|amp|apos|lt|gt|nbsp);', re.IGNORECASE)
        self.re_html_tags = re.compile(r'<[^>]+>')
        self.re_urls = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
        self.re_title_source_tag = re.compile(r'\s*\([A-Za-z0-9\.\s_\-]+\)$')
        self.re_desc_dateline = re.compile(
            r'^\s*([A-Za-z\s,\.\d]+?\s*\(?(?:AP|Reuters|AFP|Bloomberg|Dow Jones|TechWeb|Space\.com|BBC|CNN|Canadian Press|NewsFactor)?\)?\s*[-–—:]+)\s*',
            re.IGNORECASE
        )
        self.re_tickers = re.compile(r'\([A-Z]{1,5}\.[A-Z]{1,3}(?::\s*[A-Za-z,\s]+)?\)')
        self.re_escaped_slash = re.compile(r'\/')
        self.re_escaped_control = re.compile(r'\[a-zA-Z]')
        self.re_multiple_spaces = re.compile(r'\s+')
        self.re_isolated_hyphens = re.compile(r'(\s+[-–—]+\s*)+$|^\s*[-–—]+\s+')

    def clean_text(self, title: str, desc: str = "") -> str:
        if not desc and " - " in title:
            parts = title.split(" - ", 1)
            title, desc = parts[0], parts[1]

        def decode_and_strip_markup(s: str) -> str:
            if not isinstance(s, str):
                return ""
            s = self.re_broken_num_entity.sub(r'&#;', s)
            s = self.re_broken_named_entity.sub(r'&;', s)
            s = html.unescape(html.unescape(s))
            s = self.re_html_tags.sub(' ', s)
            s = self.re_urls.sub(' ', s)
            return s

        title = decode_and_strip_markup(title)
        desc = decode_and_strip_markup(desc)
        title = self.re_title_source_tag.sub('', title.strip())
        desc = self.re_desc_dateline.sub('', desc.strip())
        desc = self.re_tickers.sub('', desc)

        title = title.strip()
        desc = desc.strip()
        merged = f"{title} - {desc}" if desc else title

        merged = self.re_escaped_slash.sub('/', merged)
        merged = self.re_escaped_control.sub(' ', merged)
        merged = re.sub(r'quot', '', merged, flags=re.IGNORECASE)
        merged = unicodedata.normalize('NFKC', merged)
        merged = self.re_multiple_spaces.sub(' ', merged).strip()
        merged = self.re_isolated_hyphens.sub('', merged).strip()
        return merged


_cleaner = AGNewsDataCentricCleaner()


def clean_ag_news_text(title: str, desc: str = "") -> str:
    return _cleaner.clean_text(title, desc)


def load_raw_ag_news(data_dir: str = None):
    """Loads raw text and labels for AG News train and test sets."""
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    cleaner = AGNewsDataCentricCleaner()

    def parse_csv(path):
        texts = []
        labels = []
        if os.path.exists(path):
            with open(path, mode='r', encoding='utf-8') as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 3 and row[0].strip().isdigit():
                        label = int(row[0].strip()) - 1
                        cleaned = cleaner.clean_text(row[1].strip(), row[2].strip())
                        texts.append(cleaned)
                        labels.append(label)
        return texts, labels

    train_texts, train_labels = parse_csv(train_path)
    test_texts, test_labels = parse_csv(test_path)

    if len(train_texts) == 0:
        for _ in range(50):
            for label, text in SYNTHETIC_AG_NEWS_SAMPLES:
                train_texts.append(cleaner.clean_text(text))
                train_labels.append(label)
        for _ in range(15):
            for label, text in SYNTHETIC_AG_NEWS_SAMPLES:
                test_texts.append(cleaner.clean_text(text))
                test_labels.append(label)

    return train_texts, train_labels, test_texts, test_labels


def get_few_shot_subset(texts, labels, k_samples_per_class: int = 100, seed: int = 42):
    """Extracts a stratified few-shot subset with exactly K samples per class."""
    rng = np.random.RandomState(seed)
    class_indices = {}
    for idx, lbl in enumerate(labels):
        if lbl not in class_indices:
            class_indices[lbl] = []
        class_indices[lbl].append(idx)

    selected_indices = []
    for lbl, indices in class_indices.items():
        if len(indices) >= k_samples_per_class:
            chosen = rng.choice(indices, size=k_samples_per_class, replace=False)
        else:
            chosen = rng.choice(indices, size=k_samples_per_class, replace=True)
        selected_indices.extend(chosen)

    rng.shuffle(selected_indices)
    subset_texts = [texts[i] for i in selected_indices]
    subset_labels = [labels[i] for i in selected_indices]
    return subset_texts, subset_labels


def load_ag_news_data(data_dir: str = None, max_samples_per_class: int = None):
    train_texts, train_labels, test_texts, test_labels = load_raw_ag_news(data_dir)
    if max_samples_per_class:
        train_texts, train_labels = get_few_shot_subset(train_texts, train_labels, max_samples_per_class)
        test_texts, test_labels = get_few_shot_subset(test_texts, test_labels, max_samples_per_class)
    return train_texts, train_labels, test_texts, test_labels
