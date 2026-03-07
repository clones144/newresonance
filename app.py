import os
import time
import math
import uuid
import sqlite3
from datetime import datetime

from flask import Flask, render_template_string, request, session, jsonify
from openai import OpenAI
from dotenv import load_dotenv
import tiktoken

# ─────────────────────────────────────────
# ENV + OPENAI CLIENT
# ─────────────────────────────────────────
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)

# ─────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.urandom(24)

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
MODEL_NAME = "gpt-4.1-mini"   # adjust if desired
BASE_TPS = 20.0               # base "tokens per second" for pacing
REFLECTION_FACTOR = 0.65      # strength of user-tempo influence
DB_PATH = os.path.join(os.path.dirname(__file__), "resonance_chat.db")

# ─────────────────────────────────────────
# TOKENIZER SETUP
# ─────────────────────────────────────────
try:
    enc = tiktoken.encoding_for_model(MODEL_NAME)
except Exception:
    enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Accurate GPT token counting."""
    if not text:
        return 0
    return len(enc.encode(text))


# ─────────────────────────────────────────
# SQLITE SETUP
# ─────────────────────────────────────────
def init_db():
    """Initialize SQLite database and create tables if they don't exist."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            user_prompt TEXT,
            assistant_response TEXT,
            t_user REAL,
            token_count INTEGER,
            delay REAL,
            temperature REAL,
            model_name TEXT
        );
        """
    )

    conn.commit()
    conn.close()


def log_interaction(
    session_id: str,
    user_prompt: str,
    assistant_response: str,
    t_user: float,
    token_count: int,
    delay: float,
    temperature: float,
):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO interactions (
            session_id, timestamp, user_prompt, assistant_response,
            t_user, token_count, delay, temperature, model_name
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            session_id,
            datetime.utcnow().isoformat(timespec="seconds"),
            user_prompt,
            assistant_response,
            float(t_user),
            int(token_count),
            float(delay),
            float(temperature),
            MODEL_NAME,
        ),
    )

    conn.commit()
    conn.close()


# ─────────────────────────────────────────
# RESONANCE MAPPINGS
# ─────────────────────────────────────────
def compute_temperature(T_user: float) -> float:
    if T_user < 2:
        return 0.3
    elif T_user < 10:
        return 0.6
    else:
        return 1.0


def compute_resonant_delay(T_user: float, token_count: int) -> float:
    curved = math.log1p(max(T_user, 0.0)) * REFLECTION_FACTOR
    proportional = token_count / BASE_TPS if token_count > 0 else 0.0
    total = max(curved, proportional)
    return max(0.0, total - 0.4)


# ─────────────────────────────────────────
# SESSION SETUP
# ─────────────────────────────────────────
@app.before_request
def make_session_permanent():
    session.permanent = True
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())


# ─────────────────────────────────────────
# MAIN CHAT ROUTE
# ─────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def chat():
    if "last_response_time" not in session:
        session["last_response_time"] = time.time()
    if "conversation_history" not in session:
        session["conversation_history"] = []

    if request.method == "POST":
        user_prompt = request.form.get("prompt", "").strip()
        now = time.time()

        T_user = now - session.get("last_response_time", now)
        if T_user < 0:
            T_user = 0.0

        if user_prompt:
            session["conversation_history"].append(
                {"role": "user", "content": user_prompt}
            )

        temperature = compute_temperature(T_user)

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=session["conversation_history"],
                temperature=temperature,
            )
            llm_text = response.choices[0].message.content
            token_count = count_tokens(llm_text)
            sleep_time = compute_resonant_delay(T_user, token_count)

            time.sleep(sleep_time)

            session["conversation_history"].append(
                {"role": "assistant", "content": llm_text}
            )
            session["last_response_time"] = time.time()

            log_interaction(
                session_id=session["session_id"],
                user_prompt=user_prompt,
                assistant_response=llm_text,
                t_user=T_user,
                token_count=token_count,
                delay=sleep_time,
                temperature=temperature,
            )

            diagnostics = {
                "user_reflection_time": f"{T_user:.2f} s",
                "calculated_delay": f"{sleep_time:.2f} s",
                "estimated_tokens": token_count,
                "temperature_used": temperature,
                "base_tps": BASE_TPS,
                "reflection_factor": REFLECTION_FACTOR,
            }

            return jsonify(response=llm_text, diagnostics=diagnostics)

        except Exception as e:
            session["last_response_time"] = time.time()
            return jsonify(response=f"Error: {e}", diagnostics={}), 500

    return render_template_string(HTML_TEMPLATE)


# ─────────────────────────────────────────
# HTML TEMPLATE (INLINE)
# ─────────────────────────────────────────
HTML_TEMPLATE = """
<!doctype html>
<title>Cognitive Resonance Chat</title>
<h1>🧠 Resonant LLM Pacing Experiment</h1>
<div id="chat-window"
     style="border: 1px solid #ccc; height: 300px; overflow-y: scroll;
            padding: 10px; margin-bottom: 10px; font-family: sans-serif;">
  <b>System:</b> Welcome! Try typing a slow, reflective prompt and then a fast, short one.<br>
</div>

<form id="prompt-form">
  <textarea id="prompt-input" name="prompt" rows="3" cols="60"
            placeholder="Type your prompt here..."></textarea><br>
  <button type="submit">Send Prompt</button>
</form>

<div id="diagnostics"
     style="margin-top: 20px; font-family: monospace; font-size: 0.8em; color: #555;"></div>

<script>
const chatWindow = document.getElementById('chat-window');
const promptForm = document.getElementById('prompt-form');
const promptInput = document.getElementById('prompt-input');
const diagnosticsDiv = document.getElementById('diagnostics');

promptForm.addEventListener('submit', function(e) {
  e.preventDefault();
  const prompt = promptInput.value.trim();
  if (!prompt) return;

  chatWindow.innerHTML += `<b>You:</b> ${prompt.replace(/\\n/g,'<br>')}<br>`;
  chatWindow.scrollTop = chatWindow.scrollHeight;
  promptInput.value = '';

  chatWindow.innerHTML += `<i id="waiting-msg"><b>System:</b> Calculating resonant pace...</i><br>`;
  chatWindow.scrollTop = chatWindow.scrollHeight;

  fetch('/', {
    method: 'POST',
    headers: {'Content-Type':'application/x-www-form-urlencoded'},
    body: new URLSearchParams({'prompt': prompt})
  })
  .then(response => response.json())
  .then(data => {
    const waitingMsg = document.getElementById('waiting-msg');
    if (waitingMsg) waitingMsg.remove();

    chatWindow.innerHTML += `<b>System:</b> ${data.response.replace(/\\n/g,'<br>')}<br>`;
    chatWindow.scrollTop = chatWindow.scrollHeight;

    diagnosticsDiv.innerHTML = `
      --- DIAGNOSTICS ---<br>
      User Reflection Time: ${data.diagnostics.user_reflection_time}<br>
      Resonant Delay: ${data.diagnostics.calculated_delay}<br>
      Estimated Tokens: ${data.diagnostics.estimated_tokens}<br>
      Temperature: ${data.diagnostics.temperature_used}<br>
      Base TPS: ${data.diagnostics.base_tps}<br>
      Reflection Factor: ${data.diagnostics.reflection_factor}<br>
    `;
  })
  .catch(err => {
    const waitingMsg = document.getElementById('waiting-msg');
    if (waitingMsg) waitingMsg.remove();
    chatWindow.innerHTML += `<b>Error:</b> Could not connect.<br>`;
  });
});
</script>
"""

# ─────────────────────────────────────────
# MAIN ENTRYPOINT (DB INIT MOVED HERE)
# ─────────────────────────────────────────
if __name__ == "__main__":
    if not OPENAI_API_KEY:
        print("ERROR: Missing OPENAI_API_KEY")
    else:
        init_db()  # Initialize SQLite schema at startup
        app.run(debug=True, host="0.0.0.0", port=7777)

