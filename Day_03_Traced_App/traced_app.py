import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
# import os
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)

prompts = [
    "What is Generative AI, and how does it create new content? Explain in 2 sentences.",
    "Explain the difference between Machine Learning and Deep Learning with real-world examples.",
    "Explain how Retrieval-Augmented Generation (RAG) works, including its architecture, vector databases, and workflow. Provide a real-world example.",
]
for i, prompt in enumerate(prompts, start=1):
    print(f"Question {i}: {prompt}")
    response = llm.invoke(prompt)
    print(f"Answer {i}: {response.content}")
    
