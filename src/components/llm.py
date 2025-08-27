from langchain_google_genai import ChatGoogleGenerativeAI
from src.core.config import settings

def get_llm():
    """
    Initializes and returns the ChatGoogleGenerativeAI model.
    """
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=0.1,
        convert_system_message_to_human=True
    )