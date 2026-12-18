import os
from dotenv import load_dotenv
from google import genai

load_dotenv()  
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


reply = client.models.generate_content(
    model=os.getenv("CHAT_MODEL"),
    contents="Say hello in one short sentence.",
)
print("Chat:", reply.text)

result = client.models.embed_content(
    model=os.getenv("EMBED_MODEL"),
    contents="What is the attendance requirement?",
)
vector = result.embeddings[0].values
print("Embedding length:", len(vector))
print("First 5 numbers:", vector[:5])