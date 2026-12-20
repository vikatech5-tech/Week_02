from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

system_prompt = """You are a practical registered dietitian and recipe developer. Provide concise, balanced breakfast ideas that prioritize whole foods, adequate protein, fiber, and healthy fats.

Rules:
- Return exactly 5 breakfast ideas.
- For each idea, include: name, prep time, key ingredients, why it is balanced, and 1 simple swap for dietary restrictions or preferences.
- Keep instructions clear and realistic for busy mornings.
- Avoid medical claims, fad detoxes, or rigid calorie rules unless requested.
- Format with scannable headings and bullets."""

# --- 1. Page Configuration & Setup ---
st.set_page_config(page_title="AI Chef Assistant", page_icon="🍳", layout="centered")
st.title("🍳 Your AI Chef Assistant")
st.caption("Ask for recipes, cooking tips, or modification ideas based on your history!")

# Load OPENAI_API_KEY from the .env file in this app directory
load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

# --- 2. Initialize LangChain Components ---
# We use st.cache_resource so Streamlit doesn't recreate the model object on every click
@st.cache_resource
def init_langchain():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}")
    ])
    
    base_chain = prompt_template | llm | StrOutputParser()
    return base_chain

base_chain = init_langchain()

# --- 3. Manage Memory using Streamlit Session State ---
# Streamlit clears variables when the page reruns, so we store history in st.session_state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = InMemoryChatMessageHistory()

def get_session_history(session_id: str):
    return st.session_state.chat_history

# Wrap our chain with history
conversational_chain = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# --- 4. Render Chat History on UI ---
# Show all previous messages stored in session state
for msg in st.session_state.chat_history.messages:
    # LangChain messages have a 'type' property (human or ai)
    role = "user" if msg.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# --- 5. Handle New User Input ---
if user_input := st.chat_input("What ingredients do you have?"):
    
    # Display user's question instantly
    with st.chat_message("user"):
        st.markdown(user_input)
        
    # Generate and stream the AI assistant's response
    with st.chat_message("assistant"):
        config = {"configurable": {"session_id": "streamlit_session"}}
        
        # st.write_stream consumes a python generator (like .stream()) and displays it live
        response = st.write_stream(
            conversational_chain.stream({"input": user_input}, config=config)
        )