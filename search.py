import json
import math
from collections import defaultdict
from utils import tokenize, stem_tokens, generate_ngrams

class SearchEngine:
    def __init__(self, index_file='index.json', ngram_file='ngram_index.json',
                 doc_info_file='doc_info.json'):
        print("Loading indexes...")
        with open(index_file, 'r', encoding='utf-8') as f:
            self.index = json.load(f)
        with open(ngram_file, 'r', encoding='utf-8') as f:
            self.ngram_index = json.load(f)
        with open(doc_info_file, 'r', encoding='utf-8') as f:
            self.doc_info = json.load(f)
        self.N = len(self.doc_info)
        print("Indexes loaded!")

    def search(self, query):
        query_tokens = tokenize(query)
        query_stems = stem_tokens(query_tokens)

        index_subset = {}
        candidate_docs = set()
        for term in query_stems:
            if term in self.index:
                index_subset[term] = self.index[term]
                candidate_docs.update(self.index[term].keys())
        if not candidate_docs:
            return []

        ngram_boost = defaultdict(float)
        if len(query_stems) >= 2:
            bigram = str(tuple(query_stems[:2]))
            if bigram in self.ngram_index.get('bigrams', {}):
                for doc_id, freq in self.ngram_index['bigrams'][bigram].items():
                    if freq > 2:
                        ngram_boost[doc_id] += 2.0
        if len(query_stems) >= 3:
            trigram = str(tuple(query_stems[:3]))
            if trigram in self.ngram_index.get('trigrams', {}):
                for doc_id, freq in self.ngram_index['trigrams'][trigram].items():
                    if freq > 2:
                        ngram_boost[doc_id] += 3.0

        scores = defaultdict(float)
        for term in query_stems:
            if term not in index_subset:
                continue
            postings = index_subset[term]
            df = len(postings)
            idf = math.log((self.N + 1) / (df + 1)) + 1
            for doc_id, doc_post in postings.items():
                tf = doc_post.get('freq', 0)
                content_length = self.doc_info.get(doc_id, {}).get('content_length', 0)
                penalty = 0.8 if content_length > 5000 else 1.0
                scores[doc_id] += tf * idf * penalty
                scores[doc_id] += doc_post.get('weight_sum', 0.0) * 0.1

        for doc_id in candidate_docs:
            scores[doc_id] += self.compute_additional_score(doc_id)
            scores[doc_id] += ngram_boost.get(doc_id, 0.0)
            doc_meta = self.doc_info.get(doc_id, {})
            pagerank = float(doc_meta.get('pagerank', 0.0))
            authority = float(doc_meta.get('authority', 0.0))
            scores[doc_id] += 0.8 * math.log1p(pagerank * 100)
            scores[doc_id] += 0.3 * math.log1p(authority * 100)

        ranked_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        results = []
        for doc_id, score in ranked_docs[:10]:
            meta = self.doc_info.get(doc_id, {})
            result = {
                'doc_id': doc_id,
                'url': meta.get('url', ''),
                'title': meta.get('title', ''),
                'score': score,
                'summary': self.get_snippet(meta.get('file_path', ''))
            }
            results.append(result)
        return results

    def compute_additional_score(self, doc_id):
        doc_meta = self.doc_info.get(doc_id, {})
        score = 0.0
        if not doc_meta.get('is_html', False):
            score -= 10.0
        else:
            score += 5.0

        content_length = doc_meta.get('content_length', 0)
        if content_length < 500:
            score -= 3.0
        else:
            score += math.log(content_length, 10)

        density = doc_meta.get('html_tag_density', 0.0)
        if 0.05 < density < 0.3:
            score += 2.0
        elif density >= 0.3:
            score -= 2.0
        else:
            score -= 2.0

        url = doc_meta.get('url', '').lower()
        if "classes" in url or "course" in url or "ics.uci.edu" in url:
            score += 3.0

        return score

    def get_snippet(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = f.read(5000) 
            return self.summarize_placeholder(data)
        except Exception as e:
            return ""

    def summarize_placeholder(self, text):
        sentences = text.split('.')
        if len(sentences) >= 2:
            first = sentences[0].strip()
            second = sentences[1].strip()
            return f"{first}. {second}."
        else:
            return text[:200].replace('\n', ' ')
