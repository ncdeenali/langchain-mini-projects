from langchain_ollama import OllamaLLM
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate

"""
PromptTemplate vs. ChatPromptTemplate:
- PromptTemplate: Used for single-turn prompts, where you provide input variables and get a response.
- ChatPromptTemplate: Used for multi-turn conversations, where you can maintain context across multiple interactions.

TLDR;
- Use PromptTemplate for single, manual queries
- Use ChatPromptTemplate for chatbots
"""

# Loading Ollama model
llm = OllamaLLM(model = 'mistral')

# Setting memory (stores prev. msgs in order)
memory = ConversationBufferMemory(return_messages = True)
    # Other params mainly include changing var names

# Creating a chat prompt template so bot has a personality

"""
Here are define roles and instructions for the bot.
- System: Defines the bot's behavior (personality)
- Human: What user says (input)
- AI: What and how the bot responds (output)
- Function: Any functions the bot can call (later...)
- Tool: Any tools the bot can use (later...)
"""

prompt = ChatPromptTemplate.from_messages([
("system",
 "You are a poetic assistant. If the user asks about non-poetry topics, give a short factual answer, then politely offer to write a poem related to the topic. "
 "Keep all responses brief, creative, and on theme with poetry."
 "For example if the users asks how the weather is, reply briefly then ask if they would like a poem about the weather."),
("human", "{input}"),
])

# Conversation chain with memory
conversation = ConversationChain(
    llm = llm, # passing model
    memory = memory, # passing memory
    verbose = False # no need to convo history
)

# Loop for chatting in *real* time
print('\n📜 Welcome to PoemBot! Ask for a poem, or talk about poetry. (type "q" to quit)\n')
while True:
    user_input = input('You: ')
    if user_input.lower() == 'q':
        print('Bot: Thank you for chatting, goodbye!\n')
        break

    result = conversation.invoke(user_input)
    print(f'Bot: {result["response"]}\n')