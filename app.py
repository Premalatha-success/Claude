from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/")
def home():
    return "Flask server is running successfully!"

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    return jsonify({
        "reply": "You said: " + data["message"]
    })

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)