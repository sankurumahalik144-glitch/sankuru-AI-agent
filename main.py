
import os
from flask import Flask, request, jsonify
from openai import OpenAI

app = Flask(__name__)

# AI configuration
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5.5")
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key) if api_key else None

SYSTEM_PROMPT = """
You are Sankuru AI Agent, a helpful personal AI assistant.

Your tasks:
1. Understand user instructions.
2. Help with YouTube automation.
3. Generate video titles and descriptions.
4. Help organize Google Sheets data.
5. Help prepare Gmail replies.
6. Research and explain information.
7. Communicate clearly and safely.

Never claim that an external task is completed
unless it has actually been completed.
Never expose passwords or API keys.
"""


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "agent": "Sankuru AI Agent",
        "status": "running",
        "version": "1.0"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "ai_connected": client is not None
    })


@app.route("/chat", methods=["POST"])
def chat():
    if client is None:
        return jsonify({
            "error": "OpenAI API key is not configured."
        }), 503

    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "")

    if not isinstance(user_message, str) or not user_message.strip():
        return jsonify({
            "error": "Please provide a valid message."
        }), 400

    try:
        response = client.responses.create(
            model=MODEL_NAME,
            instructions=SYSTEM_PROMPT,
            input=user_message.strip()
        )

        return jsonify({
            "agent": "Sankuru AI Agent",
            "reply": response.output_text
        })

    except Exception:
        app.logger.exception("AI request failed")
        return jsonify({
            "error": "AI service is temporarily unavailable."
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000"))
    )
