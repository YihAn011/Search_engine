# utils.py
import re
import hashlib
from bs4 import BeautifulSoup
from nltk.stem.porter import PorterStemmer

stemmer = PorterStemmer()

def tokenize(text):
    return re.findall(r'\w+', text.lower())

def stem_tokens(tokens):
    return [stemmer.stem(token) for token in tokens]

def md5_hash(text):
    return hashlib.md5(text.encode('utf-8')).hexdigest()

def extract_tokens_from_html(html):
    soup = BeautifulSoup(html, 'html.parser')
    tokens_with_info = []
    position = 0

    normal_text = soup.get_text(separator=" ")
    tokens = tokenize(normal_text)
    for token in tokens:
        tokens_with_info.append((token, position, 1.0))
        position += 1

    if soup.title and soup.title.string:
        title_text = soup.title.string
        title_tokens = tokenize(title_text)
        for token in title_tokens:
            tokens_with_info.append((token, position, 3.0))
            position += 1

    for tag in soup.find_all(['h1', 'h2', 'h3']):
        text = tag.get_text()
        heading_tokens = tokenize(text)
        for token in heading_tokens:
            tokens_with_info.append((token, position, 2.0))
            position += 1

    for tag in soup.find_all(['b', 'strong']):
        text = tag.get_text()
        bold_tokens = tokenize(text)
        for token in bold_tokens:
            tokens_with_info.append((token, position, 1.5))
            position += 1

    anchor_info = []
    for a in soup.find_all('a'):
        href = a.get('href')
        if href:
            text = a.get_text()
            a_tokens = tokenize(text)
            for token in a_tokens:
                anchor_info.append((token, href, 1.5, position))
                position += 1

    return tokens_with_info, anchor_info

def generate_ngrams(tokens, n):
    ngrams = []
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i+n])
        ngrams.append(ngram)
    return ngrams

def is_html_content(content):
    return '<html' in content.lower()
