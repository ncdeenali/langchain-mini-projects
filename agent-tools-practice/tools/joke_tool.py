from langchain.tools import tool
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model = 'mistral')

@tool
def tell_joke(input: str) -> str:
    """
    Tell a bad, cringey joke to entertain a bored user.
    """
    prompt = (
        "If user is bored or asks for a joke, tell a really bad, cringey joke."
        "Something that would make someone roll their eyes but still laugh at how silly the joke is"
    )

    return llm.invoke(prompt)
