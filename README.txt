
Files:
-----------
• utils.py       - Utility functions 
• indexer.py     - Indexer that processes JSON files from the corpus directory.
• search.py      - Search engine that loads the indexes and processes queries.
• gui.py         - Flask web application for search.
• main.py        - Command-line interface for indexing and searching.
• templates/     - Folder containing HTML templates for the web GUI.
• README.txt     - This file.
• TEST.txt       - Contains test queries and comments.

Usage:
-----------
1. Indexing:
   Run the indexer with:
     python main.py index <path_to_corpus_directory>
   This creates the following files: index.json, ngram_index.json, doc_info.json, graph.json

2. Command-Line Search:
   Run:
     python main.py search
   Then enter your query at the prompt.

3. Web Interface:
   Run:
     python gui.py
   Then open your browser at http://127.0.0.1:5000/

Notes:
-----------
• Ensure you have installed required packages:
     pip install nltk beautifulsoup4 flask


