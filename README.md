# 📧 AI Email Assistant

A Streamlit-based AI Email Assistant powered by **Groq (`ChatGroq`)**, **LangChain**, and **LangGraph** with a **Human-in-the-Loop (HITL)** approval workflow before any email is sent over Gmail SMTP.

## Features

- **Conversational Email Drafting:** Drafts professional emails in chat without sending them prematurely.
- **Human-in-the-Loop Approval:** Interrupts `send_email` tool calls via `HumanInTheLoopMiddleware` so you can review before delivery.
- **Approve, Edit, or Reject:** Modify recipient, subject, or body in the UI before sending, or reject the send action.
- **Conversation Threading:** Tracks per-session state with `thread_id` and `InMemorySaver`, with a one-click **New Conversation** reset.
- **Flexible Secret Loading:** Reads credentials from Streamlit Cloud `st.secrets` first, falling back to local environment variables (`.env`).

## Tech Stack

- **UI:** Streamlit
- **Agent & Tooling:** `langchain>=1.5.2`, `langchain-core`
- **Graph & Checkpointing:** `langgraph` (`InMemorySaver`, `Command`)
- **LLM Provider:** `langchain-groq` (`openai/gpt-oss-20b`)
- **Config & Mail:** `python-dotenv`, Python `smtplib` + `email.message.EmailMessage`

## Project Structure

```text
email-ai-assistant/
├── app.py                # Main Streamlit application (your code)
├── requirements.txt      # Python dependencies
├── .gitignore            # Ignores .venv, __pycache__, .env, etc.
└── README.md             # Project documentation
```

## Prerequisites

1. **Python 3.10+** (3.12 recommended).
2. **Groq API Key** from [Groq Console](https://console.groq.com/).
3. **Gmail App Password** (requires 2-Step Verification enabled on your Google Account; regular Gmail passwords will not work with SMTP).

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Example `requirements.txt`:

```text
streamlit
langchain>=1.5.2
langchain-groq
langgraph
python-dotenv
```

## Configuration

### Local Development (`.env`)

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
GMAIL_ADDRESS=your_email@gmail.com
GMAIL_APP_PASSWORD=your_16_char_gmail_app_password
```

### Streamlit Cloud (`.streamlit/secrets.toml`)

```toml
GROQ_API_KEY = "your_groq_api_key_here"
GMAIL_ADDRESS = "your_email@gmail.com"
GMAIL_APP_PASSWORD = "your_16_char_gmail_app_password"
```

## Running the App

```bash
streamlit run app.py
```

## How It Works

1. You ask the assistant to draft or send an email in `st.chat_input`.
2. `create_email_agent()` builds a cached LangChain agent with the `send_email` tool, `HumanInTheLoopMiddleware`, and `InMemorySaver`.
3. When the model invokes `send_email`, LangGraph pauses execution and surfaces an interrupt payload (`__interrupt__`).
4. The UI renders **Review Email Before Sending** with editable fields and three actions:
   - **Approve & Send** → resumes with `{"type": "approve"}`
   - **Reject** → resumes with `{"type": "reject", ...}`
   - **Save Edits & Send** → resumes with `{"type": "edit", "edited_action": ...}`

## Notes & Known Caveats

- **Session state before `st.rerun()`:** In Section 12, `st.session_state.pending_action = pending_action` is set before `st.rerun()`, which works as long as `get_pending_action(result)` matches the exact `__interrupt__` structure returned by your installed `langgraph` version.
- **Ephemeral checkpoints:** `InMemorySaver` resets on server restart or process reload; swap in a persistent checkpointer (such as Postgres) if you need durable resume across restarts.
- **Model availability:** Verify `openai/gpt-oss-20b` remains enabled on your Groq account, or update the model name in `create_email_agent()`.
