import os
import json
from collections import defaultdict
from bs4 import BeautifulSoup
from utils import tokenize, stem_tokens, md5_hash, extract_tokens_from_html, generate_ngrams, is_html_content

class Indexer:
    def __init__(self, corpus_dir, index_file='index.json', ngram_file='ngram_index.json',
                 doc_info_file='doc_info.json', graph_file='graph.json'):
        self.corpus_dir = corpus_dir
        self.index = {}  
        self.ngram_index = {'bigrams': {}, 'trigrams': {}}
        self.doc_info = {} 
        self.graph = {}  
        self.index_file = index_file
        self.ngram_file = ngram_file
        self.doc_info_file = doc_info_file
        self.graph_file = graph_file
        self.doc_id_counter = 0
        self.content_hashes = {}  
        self.url_to_doc_id = {}  
        self.duplicate_counter = 0  

    def build_index(self):
        max_duplicates = 1000
        for root, dirs, files in os.walk(self.corpus_dir):
            for file in files:
                if file.endswith('.json'):
                    if self.duplicate_counter >= max_duplicates:
                        print(f"重复文件数量已超过 {max_duplicates}，提前终止索引过程。")
                        return
                    file_path = os.path.join(root, file)
                    self.process_file(file_path)

    def process_file(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return

        url = data.get('url', '')
        content = data.get('content', '')
        if not content:
            return

        content_hash = md5_hash(content)
        if content_hash in self.content_hashes:
            print(f"Duplicate detected for file {file_path}; skipping.")
            self.duplicate_counter += 1
            return
        else:
            self.content_hashes[content_hash] = self.doc_id_counter

        soup = BeautifulSoup(content, 'html.parser')
        doc_entry = {
            'url': url,
            'file_path': file_path,
            'title': self.extract_title(content),
            'content_length': len(content),
            'is_html': is_html_content(content)
        }
        tokens_text = tokenize(soup.get_text())
        tag_count = len(soup.find_all())
        token_count = len(tokens_text)
        if token_count > 0:
            doc_entry['html_tag_density'] = tag_count / token_count
        else:
            doc_entry['html_tag_density'] = 0.0

        lower_url = url.lower()
        if "classes" in lower_url or "course" in lower_url:
            doc_entry['page_type'] = 'academic'
        else:
            doc_entry['page_type'] = 'other'


        doc_id = self.doc_id_counter
        self.doc_id_counter += 1
        self.doc_info[doc_id] = doc_entry
        self.url_to_doc_id[url] = doc_id
        self.graph[doc_id] = set()

        tokens_with_info, anchor_info = extract_tokens_from_html(content)
        all_tokens = []
        for token, pos, weight in tokens_with_info:
            stemmed = stem_tokens([token])[0]
            all_tokens.append(stemmed)
            if stemmed not in self.index:
                self.index[stemmed] = {}
            if doc_id not in self.index[stemmed]:
                self.index[stemmed][doc_id] = {'freq': 0, 'positions': [], 'weight_sum': 0.0}
            self.index[stemmed][doc_id]['freq'] += 1
            self.index[stemmed][doc_id]['positions'].append(pos)
            self.index[stemmed][doc_id]['weight_sum'] += weight

        for n, key in [(2, 'bigrams'), (3, 'trigrams')]:
            ngrams = generate_ngrams(all_tokens, n)
            for ngram in ngrams:
                if ngram not in self.ngram_index[key]:
                    self.ngram_index[key][ngram] = {}
                if doc_id not in self.ngram_index[key][ngram]:
                    self.ngram_index[key][ngram][doc_id] = 0
                self.ngram_index[key][ngram][doc_id] += 1

        for token, href, weight, pos in anchor_info:
            stemmed = stem_tokens([token])[0]
            target_doc_id = self.url_to_doc_id.get(href)
            if target_doc_id is not None:
                if stemmed not in self.index:
                    self.index[stemmed] = {}
                if target_doc_id not in self.index[stemmed]:
                    self.index[stemmed][target_doc_id] = {'freq': 0, 'positions': [], 'weight_sum': 0.0}
                self.index[stemmed][target_doc_id]['freq'] += 1
                self.index[stemmed][target_doc_id]['positions'].append(pos)
                self.index[stemmed][target_doc_id]['weight_sum'] += (weight * 1.5)

            if href in self.url_to_doc_id:
                target_doc_id = self.url_to_doc_id[href]
                self.graph[doc_id].add(target_doc_id)

    def extract_title(self, html):
        soup = BeautifulSoup(html, 'html.parser')
        if soup.title and soup.title.string:
            return soup.title.string.strip()
        return ""

    def compute_page_rank(self, iterations=20, damping=0.85):
        N = len(self.graph)
        if N == 0:
            return
        pr = {doc_id: 1.0 / N for doc_id in self.graph}
        for i in range(iterations):
            new_pr = {}
            for doc_id in self.graph:
                rank_sum = 0.0
                for src, targets in self.graph.items():
                    if doc_id in targets and len(targets) > 0:
                        rank_sum += pr[src] / len(targets)
                new_pr[doc_id] = (1 - damping) / N + damping * rank_sum
            pr = new_pr
        for doc_id in self.doc_info:
            self.doc_info[doc_id]['pagerank'] = pr.get(doc_id, 0.0)

    def compute_hits(self, iterations=20):
        auth = {doc_id: 1.0 for doc_id in self.graph}
        hub = {doc_id: 1.0 for doc_id in self.graph}
        for i in range(iterations):
            new_auth = {doc_id: 0.0 for doc_id in self.graph}
            for src, targets in self.graph.items():
                for target in targets:
                    new_auth[target] += hub[src]
            norm = sum(new_auth.values()) or 1.0
            for doc_id in new_auth:
                new_auth[doc_id] /= norm
            auth = new_auth

            new_hub = {}
            for doc_id in self.graph:
                new_hub[doc_id] = sum(auth[target] for target in self.graph[doc_id])
            norm = sum(new_hub.values()) or 1.0
            for doc_id in new_hub:
                new_hub[doc_id] /= norm
            hub = new_hub
        for doc_id in self.doc_info:
            self.doc_info[doc_id]['authority'] = auth.get(doc_id, 0.0)
            self.doc_info[doc_id]['hub'] = hub.get(doc_id, 0.0)

    def save_indexes(self):
        with open(self.index_file, 'w', encoding='utf-8') as f:
            json.dump(self.index, f)

        ngram_index_serializable = {}
        for ngram_type, index in self.ngram_index.items():
            ngram_index_serializable[ngram_type] = {str(ngram): freq for ngram, freq in index.items()}
        with open(self.ngram_file, 'w', encoding='utf-8') as f:
            json.dump(ngram_index_serializable, f)

        with open(self.doc_info_file, 'w', encoding='utf-8') as f:
            json.dump(self.doc_info, f)

        graph_serializable = {str(k): list(v) for k, v in self.graph.items()}
        with open(self.graph_file, 'w', encoding='utf-8') as f:
            json.dump(graph_serializable, f)

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python indexer.py <corpus_directory>")
    else:
        corpus_dir = sys.argv[1]
        idx = Indexer(corpus_dir)
        print("Building index...")
        idx.build_index()
        print("Computing PageRank and HITS scores...")
        idx.compute_page_rank()
        idx.compute_hits()
        idx.save_indexes()
        print(f"Indexed {len(idx.doc_info)} documents.")
