import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_ollama import OllamaLLM
from langchain.agents import initialize_agent, AgentExecutor, AgentType
from langchain_core.prompts import ChatPromptTemplate
from Tools.reverse_tool import reverse_text
from Tools.summarize_tool import summarize_text
from Tools.joke_tool import tell_joke
from Tools.scrape_tool import web_scrape

# Loading Ollama model
llm = OllamaLLM(model = 'mistral')

# Registering *list* of tools
tools = [reverse_text, summarize_text, tell_joke, web_scrape]

# # Prompt for agent
# prompt = ChatPromptTemplate.from_messages([
#     ("system", 
#      "You are a helpful assistant. You can use tools to answer the user's requests. "
#      "If the user asks something that matches a tool's function, call the appropriate tool."),
#     ("user", "{input}"),
#      ("ai", "{agent_scratchpad}") # history of tool calls and their output
# ])

# Creating agent
executor = initialize_agent(
    llm = llm,
    tools = tools,
    agent = AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose = True,
    handle_parsing_errors = True
)

# Running loop!
print('\n🧠 Agent is ready. Ask it to reverse or summarize. (type "q" to quit)\n')
while True:
    user_input = input('You: ')
    if user_input.lower() == 'q':
        print('Bot: Thanks for chatting, goodbye!\n')
        break

    result = executor.invoke({'input': user_input})
    print(f'Bot: {result["output"]}')
