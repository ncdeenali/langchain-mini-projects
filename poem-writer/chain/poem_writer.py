from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Loading Ollama model
llm = OllamaLLM(model = 'mistral')

# Creating a single prompt template
prompt = PromptTemplate(
    input_variables = ['topic'],
    partial_variables = {
        'tone': 'mysterious',
        'stanza': '3',
        'lines': '4'},
    template = """
    Write me poem about {topic} that is {tone} in tone.
    Make it exaclty {stanza} stanzas with {lines} lines per stanza.
    Do not include any titles or headings. Separate stanzas with a single line break.
    """
    # Prompt has 3 variables: topic, tone, & style
    # Only providing the tone and style beforehand (prefilling)
)

# Parser = returns output as *plain* string (text)
output_parser = StrOutputParser()

# Chaining prompt > model > parser
chain = prompt | llm | output_parser
    # Take output of prompt, pass it to llm, then parse llm's output as text

# Running chain with the specific topic
print('\nCurating requested poem...\n')
response = chain.invoke({'topic': 'daggers and roses'})
print(f'Here is the poem!\n\n{response}\n') # Output of the chain
