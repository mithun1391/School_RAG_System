from flask import Flask, render_template, request, jsonify
from rag import PolicyRAGSystem
from config import Config

app = Flask(__name__)
config = Config()
rag = PolicyRAGSystem(config)

# Initialize system
rag.load_pdfs()
rag.build_index()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def handle_query():
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({"error": "Missing question"}), 400
            
        response = rag.retrieve_answer(question)
        return jsonify({
            "question": question,
            "answer": response['answer'],
            "doc_id": response['doc_id']
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)