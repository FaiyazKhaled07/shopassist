import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load GROQ_API_KEY and GROQ_MODEL from the .env file
load_dotenv()

model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
llm = ChatGroq(model=model_name, temperature=0)

response = llm.invoke("In one sentence, what does a customer support agent do?")

print("Model:", model_name)
print("Answer:", response.content)
print("Token usage:", response.usage_metadata)