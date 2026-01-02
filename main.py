import sys
from indexer import Indexer
from search import SearchEngine

def print_usage():
    print("Usage:")
    print("  python main.py index <corpus_directory>   # To build the index")
    print("  python main.py search                     # To search via command line")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(1)
    mode = sys.argv[1]
    if mode == "index":
        if len(sys.argv) != 3:
            print("Please specify the corpus directory.")
            sys.exit(1)
        corpus_dir = sys.argv[2]
        idx = Indexer(corpus_dir)
        print("Building index...")
        idx.build_index()
        idx.save_indexes()
        print(f"Indexed {len(idx.doc_info)} documents.")
    elif mode == "search":
        engine = SearchEngine()
        print("Enter your query (or type 'exit' to quit):")
        while True:
            query = input("Query: ")
            if query.lower() == 'exit':
                break
            results = engine.search(query)
            if results:
                for res in results:
                    print(f"URL: {res['url']}")
                    print(f"Title: {res['title']}")
                    print(f"Score: {res['score']}")
                    print(f"Snippet: {res['snippet']}")
                    print("-" * 50)
            else:
                print("No results found.")
    else:
        print_usage()
