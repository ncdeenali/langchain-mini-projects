from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain.tools import tool

# Loading Ollama model
llm = OllamaLLM(model = 'mistral')

@tool
def summarize_text(paragraph: str) -> str:
    """
    Summarizes a paragraph of text into 1 to 2 sentences.
    """
    prompt = PromptTemplate.from_template('Summarize this: {text}')
    chain = prompt | llm
    return chain.invoke({'text': paragraph})

