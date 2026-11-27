import os
import re
import uuid
import smtplib
import streamlit as st

from dotenv import load_dotenv
from email.message import EmailMessage

from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

load_dotenv()

st.set_page_config(
    page_title="AI Email Assistant",
    page_icon="📧",
    layout="centered"
)

st.title("📧 AI Email Assistant")
st.caption("Generate, review and send emails with human approval.")

# =====================================================
# 2. LOAD API KEYS AND GMAIL CREDENTIALS
# =====================================================

def get_secret(name):

    # First try Streamlit Cloud secrets
    try:
        value = st.secrets[name]
        if value:
            return str(value)
    except Exception:
        pass

    # Otherwise try local environment variables
    return os.getenv(name, "")

GROQ_API_KEY       = get_secret("GROQ_API_KEY")
GMAIL_ADDRESS      = get_secret("GMAIL_ADDRESS")
GMAIL_APP_PASSWORD = get_secret("GMAIL_APP_PASSWORD")

# =====================================================
# 3. GMAIL EMAIL SENDING FUNCTION
# =====================================================

def send_email_function(to_email, subject, body):

    if not GMAIL_ADDRESS or not GMAIL_APP_PASSWORD:
        raise ValueError("Gmail credentials are not configured.")

    email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

    if not re.match(email_pattern, to_email):
        raise ValueError("Invalid recipient email address.")

    message            =  EmailMessage()

    message["From"]    =  GMAIL_ADDRESS
    message["To"]      =  to_email
    message["Subject"] =  subject

    message.set_content(body)

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:

        server.starttls()

        server.login(
            GMAIL_ADDRESS,
            GMAIL_APP_PASSWORD
        )

        server.send_message(message)

    return f"Email sent successfully to {to_email}"

# =====================================================
# 4. CREATE SEND EMAIL TOOL
# =====================================================

from langchain_core.tools import tool

@tool
def send_email(to_email: str, subject: str, body: str) -> str:
    """
    Send an email using Gmail SMTP.

    This tool requires human approval before execution.

    Args:
        to_email: Recipient email address.
        subject: Email subject.
        body: Complete email body.
    """

    return send_email_function(
        to_email=to_email,
        subject=subject,
        body=body
    )

# =====================================================
# 5. CREATE GROQ LLM AND PROTECTED AGENT
# =====================================================

@st.cache_resource
def create_email_agent():

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing.")

    os.environ["GROQ_API_KEY"] = GROQ_API_KEY

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        max_tokens=700
    )

    email_middleware = HumanInTheLoopMiddleware(
        interrupt_on={
            "send_email": {
                "allowed_decisions": [
                    "approve",
                    "edit",
                    "reject"
                ]
            }
        }
    )

    checkpointer = InMemorySaver()

    agent = create_agent(
        model=llm,

        tools=[send_email],

        system_prompt="""
        You are a professional AI Email Assistant.

        Help users write professional emails.

        Rules:
        1. If the user asks to draft or write an email,
           prepare a clear email draft in your response.
        2. Do not send an email unless the user explicitly
           asks to send it.
        3. If the user asks to send an email, collect the
           recipient, subject and complete body.
        4. Use the send_email tool for sending.
        5. Never claim an email was sent unless the tool
           reports success.
        6. Never invent a recipient email address.
        7. Only call send_email once for a single requested
           email.
        """,

        middleware=[email_middleware],

        checkpointer=checkpointer
    )

    return agent

# =====================================================
# 6. HELPER: CONVERT INTERRUPT DATA TO DICTIONARY
# =====================================================

def to_dict(value):

    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump()

    if hasattr(value, "dict"):
        return value.dict()

    return {}

def get_pending_action(result):

    interrupts = result.get("__interrupt__", [])

    if not interrupts:
        return None

    interrupt_value = to_dict(interrupts[0].value)

    action_requests = interrupt_value.get(
        "action_requests", []
    )

    if not action_requests:
        return None

    return to_dict(action_requests[0])

# =====================================================
# 7. HELPER: GET LAST AI RESPONSE
# =====================================================

def get_last_ai_message(result):

    messages = result.get("messages", [])

    for message in reversed(messages):

        if getattr(message, "type", "") == "ai":

            content = message.content

            if isinstance(content, str):
                return content

            return str(content)

    return "Your request has been processed."

# =====================================================
# 8. INITIALIZE STREAMLIT SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "pending_action" not in st.session_state:
    st.session_state.pending_action = None

if "agent" not in st.session_state:
    st.session_state.agent = None

# =====================================================
# 9. CREATE AGENT
# =====================================================

try:

    if st.session_state.agent is None:
        st.session_state.agent = create_email_agent()

    agent = st.session_state.agent

except Exception as error:

    st.error(f"Application setup error: {error}")
    st.stop()


config = {
    "configurable": {
        "thread_id": st.session_state.thread_id
    }
}

# =====================================================
# 10. DISPLAY CHAT HISTORY
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
         st.markdown(message["content"])

# =====================================================
# 11. DISPLAY PENDING HUMAN REVIEW
# =====================================================

pending = st.session_state.pending_action

if pending:

    st.divider()

    st.subheader("🔍 Review Email Before Sending")

    args = pending.get("args", {})

    st.warning(
        "The email has not been sent. "
        "Check the recipient, subject and body carefully."
    )

    edited_recipient = st.text_input(
      "Recipient email",
       value=args.get("to_email", ""),
       key="review_recipient"
    ) 

    st.write("**Subject**")

    edited_subject = st.text_input(
        "Edit subject",
        value=args.get("subject", ""),
        key="review_subject"
    )

    st.write("**Email Body**")

    edited_body = st.text_area(
        "Edit email body",
        value=args.get("body", ""),
        height=220,
        key="review_body"
    )

    col1, col2 = st.columns(2)

    # ---------------------------------------------
    # APPROVE
    # ---------------------------------------------

    with col1:

        if st.button(
            "✅ Approve & Send",
            use_container_width=True
        ):

            try:

                with st.spinner("Sending email..."):

                    result = agent.invoke(
                        Command(
                            resume={
                                "decisions": [
                                    {"type": "approve"}
                                ]
                            }
                        ),
                        config=config
                    )

                response_text = get_last_ai_message(result)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text
                })

                st.session_state.pending_action = None

                st.rerun()

            except Exception as error:

                st.error(f"Email sending failed: {error}")


    # ---------------------------------------------
    # REJECT
    # ---------------------------------------------

    with col2:

        if st.button(
            "❌ Reject",
            use_container_width=True
        ):

            try:

                result = agent.invoke(
                    Command(
                        resume={
                            "decisions": [
                                {
                                    "type": "reject",
                                    "message": (
                                        "The user rejected this email. "
                                        "Do not retry sending it."
                                    )
                                }
                            ]
                        }
                    ),
                    config=config
                )

                response_text = get_last_ai_message(result)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text
                })

                st.session_state.pending_action = None

                st.rerun()

            except Exception as error:

                st.error(f"Rejection failed: {error}")


    # ---------------------------------------------
    # EDIT AND SEND
    # ---------------------------------------------

    if st.button(
        "✏️ Save Edits & Send",
        use_container_width=True
    ):

        if not edited_subject.strip() or not edited_body.strip():

            st.error("Subject and body cannot be empty.")

        else:

            try:

                edited_action = {
                    "name": pending["name"],
                    "args": {
                        **args,
                        "to_email": edited_recipient,
                        "subject": edited_subject,
                        "body": edited_body
                    }
                }

                with st.spinner("Sending edited email..."):

                    result = agent.invoke(
                        Command(
                            resume={
                                "decisions": [
                                    {
                                        "type": "edit",
                                        "edited_action": edited_action
                                    }
                                ]
                            }
                        ),
                        config=config
                    )

                response_text = get_last_ai_message(result)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text
                })

                st.session_state.pending_action = None

                st.rerun()

            except Exception as error:

                st.error(f"Edited email sending failed: {error}")


# =====================================================
# 12. CHAT INPUT
# =====================================================

if not st.session_state.pending_action:

    user_prompt = st.chat_input(
        "Write or send an email..."
    )

    if user_prompt:

        st.session_state.messages.append({
            "role": "user",
            "content": user_prompt
        })

        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):

            try:

                with st.spinner("AI is processing your request..."):

                    result = agent.invoke(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": user_prompt
                                }
                            ]
                        },
                        config=config
                    )

                pending_action = get_pending_action(result)

                if pending_action:

                    st.session_state.pending_action = pending_action

                    st.info(
                        "The agent requested permission to send an email. "
                        "Review the details below."
                    )

                else:

                    response_text = get_last_ai_message(result)

                    st.markdown(response_text)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response_text
                    })

                st.rerun()

            except Exception as error:

                st.error(f"Something went wrong: {error}")


# =====================================================
# 13. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("📧 Email Assistant")

    st.write("Powered by Groq, LangChain and LangGraph.")

    st.divider()

    st.write("**Conversation ID**")
    st.caption(st.session_state.thread_id)

    if st.button("🗑️ New Conversation", use_container_width=True):

        st.session_state.messages = []
        st.session_state.pending_action = None
        st.session_state.thread_id = str(uuid.uuid4())

        st.rerun()

    st.divider()

    st.caption(
        "All email sending operations require "
        "human approval."
    )


