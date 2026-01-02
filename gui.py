from flask import Flask, render_template, request
from search import SearchEngine

app = Flask(__name__)
search_engine = SearchEngine()

@app.route('/', methods=['GET'])
def home():
    return render_template('search.html')

@app.route('/search', methods=['POST'])
def search():
    query = request.form.get('query', '')
    results = []
    if query:
        results = search_engine.search(query)
    return render_template('results.html', query=query, results=results)

if __name__ == '__main__':
    app.run(debug=True)
