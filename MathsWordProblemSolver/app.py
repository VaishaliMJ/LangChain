"""-----------------------------------------------------------------------------------------
    Problem Statement   :   This Streamlit based app finds the solution for mathematics 
                            word problem using Langchain
                            
    Name                :   Vaishali M. Jorwekar
    
    Date                :   29 Nov 2026
-----------------------------------------------------------------------------------------"""
import streamlit as st
from langchain_ollama import ChatOllama
#from langchain.prompts import PromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_classic.agents import Tool,AgentType, initialize_agent
from langchain_classic.chains import LLMMathChain,LLMChain
import numexpr
from langchain_core.tools import tool
from langchain.agents import create_agent
#from langchain_classic.agents import create_react_agent, AgentExecutor

#####################################################################################
#   Function Name   :   generateResponse
#   Input Params    :   question,assistantAgent
#   Output Params   :   None
#   Description     :   Generate response for the question using the assistant agent
#   Name            :   Vaishali M.Jorwekar
#   Date            :   29 Nov 2026
#####################################################################################
def generateResponse(question,assistantAgent):
    stCallBack=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
    
    
    response = assistantAgent.invoke({
    "messages": [
        {"role": "user", "content": question}
    ]
    }, config={"callbacks": [stCallBack]})  
            
    st.session_state.messages.append({"role":"assistant",
                                      "content":response["messages"][-1].content}
                                     )
    st.write("*************Response *********** ")
    st.success(response["messages"][-1].content)
    
    
#####################################################################################
#   Function Name   :   initializeSessionVariables
#   Input Params    :   None
#   Output Params   :   None
#   Description     :   Function to initialize session variables
#   Name            :   Vaishali M.Jorwekar
#   Date            :   29 Nov 2026
#####################################################################################
def initializeSessionVariables():
    if "messages" not in st.session_state:
        st.session_state["messages"]=[{"role":"assistant",
                                       "content":"Hi, I am Maths Word Problem solver Chatbot."}
                                      ]
    
    for msg in st.session_state["messages"]:
        st.chat_message(msg["role"]).write(msg["content"])
    
    
    
###############################################################################
#   Function        :   getLLMModel
#   Input Params    :   None
#   Output Params   :   None
#   Description     :   Load the LLM model using Ollama
#   Author          :   Vaishali M Jorwekar
#   Date            :   29 Nov 2026
###############################################################################
def getLLMModel():
    llm=ChatOllama(model="llama3.1:latest",
                   temperature=0)    
    return llm          
###############################################################################
#   Function        :   initialiseTool
#   Input Params    :   llm
#   Output Params   :   None
#   Description     :   Initialise the tools for the Streamlit application
#   Author          :   Vaishali M Jorwekar
#   Date            :   29 Nov 2026
###############################################################################
def initialiseTool(llm):
    
    
    
    wikipediaWrapper=WikipediaAPIWrapper()
    wikipediaTool=Tool(name="Wikipedia",
                         func=wikipediaWrapper.run,
                         description="A tool for searching the internet to find information using Wikipedia ")
    
    
    

   #math_chain=LLMMathChain.from_llm(llm=llm,verbose=True)
    #################################################################
    
    def calculator(expression: str) -> str:
        try:
            result = eval(expression)
            return str(result)
        except Exception as e:
            return f"Calculation error: {e}"


        
    #################################################################        
    calculatorTool=Tool(
        name="Calculator",
        func=calculator,
        description="""Use this tool only when mathematical calculations are required.

                    Performs mathematical calculations.
                    Rules:
                    -   In your answers, clearly detail the steps involved and give the 
                        final answer.
                    IMPORTANT:
                    - Call this tool only when a calculation is needed.
                    - Do not call it again for the same expression.
                    - In your answers, clearly detail the steps involved .
                    - Use the returned result directly.
                    - Do not verify the result by calling this tool again.
                    - After receiving the result, proceed to Final Answer.
                    
                    """
                )

    prompt=getPromptTemplate()
    #   Initialize the LLM chain
    chain=LLMChain(llm=llm,prompt=prompt,verbose=True)
    #chain=prompt | llm
    reasoningTool=Tool(name="Reasoning Tool",
                       func=chain.invoke,
                       description="A tool for answering logic based / reasoning questions.")
    return wikipediaTool,calculatorTool,reasoningTool
###############################################################################
#   Function        :   getPromptTemplate
#   Input Params    :   None
#   Output Params   :   None
#   Description     :   Get the prompt template for the Streamlit application
#   Author          :   Vaishali M Jorwekar
#   Date            :   29 Nov 2026
###############################################################################
def getPromptTemplate():
    prompt="""You are a reasoning agent tasked with solving 
                the user's logic-based questions. Logically arrive at the solution, and be 
                factual. In your answers, clearly detail the steps involved and give the 
                final answer. Provide the response in bullet points. 
                Question  {question} Answer:
            """
            
    promptTemplate=PromptTemplate(input_variables=["question"],
                                  template=prompt)
    return promptTemplate
###############################################################################
#   Function        :   createPromptTemplate
#   Input Params    :   None
#   Output Params   :   None
#   Description     :   Get the prompt template for the Streamlit application
#   Author          :   Vaishali M Jorwekar
#   Date            :   29 Nov 2026
###############################################################################
def createPromptTemplate():
    prompt = """
                    You are a helpful AI assistant.
                    Use this tool only when mathematical calculations are required.

                    Performs mathematical calculations.
                    Important:
                    -   In your answers, clearly detail the steps involved and give the 
                        final answer.
                        Rules:
                        - Use tools only when necessary.
                        - Do not repeat identical calculations.
                        - Use calculator results directly.
                        - Avoid unnecessary tool calls.
                        - Provide a final answer when sufficient information is available.
                        
                        """
   
    
    return prompt


#####################################################################################
#   Function Name   :   main
#   Input Params    :   None
#   Output Params   :   None
#   Description     :   Main Function to start the app
#   Name            :   Vaishali M.Jorwekar
#   Date            :   29 Nov 2026
#####################################################################################
def main():
    st.title("Maths Word Problem Solver")
    
     #   Load the LLM model 
    llm=getLLMModel()
    initializeSessionVariables()
    #   Initialise tools
    wikipediaTool,calculatorTool,reasoningTool=initialiseTool(llm)
    
    prompt=createPromptTemplate()
    assistantAgent=create_agent(
        model=llm,
        tools=[wikipediaTool,calculatorTool,reasoningTool],
        system_prompt=prompt
    )
    
    question=st.text_area(label="Maths Word Problem",placeholder="Type question here")

    if st.button("Find Answer"):
        if question:
            with st.spinner("Waiting for answer"):
                st.session_state.messages.append({"role":"user",
                                                  "content":question}
                                                 )
                st.chat_message("user").write(question)

                generateResponse(question,assistantAgent)
        else:
            st.warning("Please enter the question....")        

#####################################################################################

#####################################################################################
#   Starter
#####################################################################################
if __name__=="__main__":
    main()
