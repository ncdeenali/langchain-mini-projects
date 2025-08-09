from langchain.tools import tool
from ddgs import DDGS
from bs4 import BeautifulSoup
from readability import Document
import requests
from langchain_ollama import OllamaLLM
from Tools.summarize_tool import summarize_text

# Loading Ollama model
llm = OllamaLLM(model = 'mistral')

@tool
def web_scrape(query: str) -> str:
    """
    Search the web based on a query.
    Scrape the *top* results, and summarize it.
    """
    try:
        with DDGS() as ddgs: # starting a ddgs session to search
            results = ddgs.text(query, max_results = 5) # searches 1 result (experimentation)
            top = None
            query_keywords = query.lower().split()
            
            def score(r):
                text = (r.get('title', '') + r.get('body', '')).lower()
                return sum(word in text for word in query_keywords)
            
            # Ranking best sources
            ranked = sorted(
                [r for r in results if score(r) >= 2 and r.get('href')],
                key = score,
                reverse = True # picking the BEST match
            )

            top = next((r for r in ranked if r.get('href')), None)
            if not top:
                return "Sorry, couldn't find a relevant result."
                        
        url = top['href'] # grabs actual link of result

        # Scraping page
        result = requests.get(
            url, # sends request to link 
            timeout = 10, # waits max 10s
            headers = {"User-Agent": "Mozilla/5.0"} # treats link as browser
        )

        # Using readability to extract main content
        doc = Document(result.text)
        main_html = doc.summary()
        main_text = BeautifulSoup(main_html, "html.parser").get_text()

        # Cleaning text to return
        clean_text = "\n".join(line.strip() for line in main_text.splitlines() if line.strip())
        summary_text = summarize_text.func(clean_text[:3000])
        return summary_text
    
    except Exception as e:
        return f'Error: {e}'


