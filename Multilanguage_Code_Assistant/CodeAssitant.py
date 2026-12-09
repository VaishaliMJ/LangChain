'''
-------------------------------------------------------------------------------------------
Program Statement   : Multilanguage Code Assistant

File Name           : CodeAssitant.py

Name                : Vaishali M. Jorwekar

Description         : This program is a Multilanguage Code Assistant that provides code assistance 
                      in multiple programming languages. 
-------------------------------------------------------------------------------------------
'''
#   Importing Required Libraries
import os
import gradio as gr
import requests
import json

history=[]
##################################################################################################
#   Function Name   :   generateResponse
#   Input Params    :   prompt
#   Output Params   :   None
#   Description     :   Generate Response from the Code Assistant API
#   Name            :   Vaishali M. Jorwekar
#   Date            :   9 Dec 2026
##################################################################################################
def generateResponse(prompt):
    url="http://localhost:11434/api/generate"
    header = {"Content-Type": "application/json"}
    history.append(prompt)
    finalPrompt="\n\n******************************\n\n".join(history)
    
    
    data={
        "model":"CodeAssistant",
        "prompt":finalPrompt,
        "stream":False
        
    }
    response= requests.post(url, 
                            headers=header, 
                            data=json.dumps(data))
    
    if response.status_code == 200:
        response=response.text
        data=json.loads(response)
        
        actual_response=data['response']
        return actual_response
    else:
        print("error:",response.text)
    
##################################################################################################
#   Function Name   :   main
#   Input Params    :   None
#   Output Params   :   None
#   Description     :   main function
#   Name            :   Vaishali M. Jorwekar
#   Date            :   9 Dec 2026
##################################################################################################
def main():
   
    interface=gr.Interface(fn=generateResponse,
                           inputs=gr.Textbox(label="Enter your code related query",
                                             placeholder="Enter your code related query",
                                             lines=5),
                           outputs=gr.Textbox(label="Code Assistant Response",
                                              placeholder="Code Assistant Response",
                                              lines=10),
                           title="Multilanguage Code Assistant",
                           description="This is a Multilanguage Code Assistant that provides code assistance in multiple programming languages."
    )
    interface.launch()

##########################################################################################
#   Start of the Code Assistant Program

##########################################################################################
if __name__ == "__main__":
    main()