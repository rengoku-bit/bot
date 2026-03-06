import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# 1. Setup your Key
# Create a file named .env and put: GOOGLE_API_KEY=your_key_here
load_dotenv() 

# 2. Initialize the Google Brain
# Gemini-2.0-Flash is great for chatbots
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
)

# 3. Define the Orchestrator logic
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI built with Google Gemini."),
    ("human", "{user_input}"),
])

# 4. Create the Chain (The Orchestration)
chain = prompt | llm

# 5. Run the bot
response = chain.invoke({"user_input": "Why is Google Gemini better than others?"})

print("--- Gemini's Response ---")
print(response.content)