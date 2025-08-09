# Importing libs
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama
import streamlit as st

# System prompt
sysprompt = """
You are a smart and professional email assistant for a fintech company.
Given a short customer message, you will:
    1. Determine the most appropriate department to handle it.
    2. Rewrite the message into a polite and professional email tailored to that department.
    3. Generate a formal, relevant subject line for the email.

Departments to choose from:
    - Customer Support
    - Technical Team
    - Partnerships
    - Fraud Department
    - Legal
    - HR

Only respond using this format (in Markdown syntax):
## Recipient  
<one department name>

## Email Headline  
<short subject headline>

## Email Body  
<formal professional email>
"""

# Prompt template
email_prompt = ChatPromptTemplate.from_messages([
    ("system", sysprompt),
    ("user", "{user_message}")
])

# Streamlit UI
st.title("Email Assistant for Fintech Customers")
input_text = st.text_area("Dear customer, please enter your problem here: ", height = 100)

# Chain setup
llm = Ollama(model = 'mistral')
email_chain = email_prompt | llm | StrOutputParser()

# Execute the chain with user input
if st.button("Generate Email"):
    if input_text.strip():
        with st.spinner("Generating email..."):
            # Invoke the chain with user input
            try:
                response = email_chain.invoke({"user_message": input_text})
                st.subheader("Generated Email: ")
                st.write(response)
            except Exception as e:
                st.error(f"Error generating email: {e}")
    else:
        st.warning("Please enter your problem to generate an email.")