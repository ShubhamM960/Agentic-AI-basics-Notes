import os
import json
from openai import OpenAI
from typing import Dict, Any, List

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

def get_weather(location : str , unit :str = 'celcius')-> Dict[Str, Any] :
    ''' Get the weather infromation of the location and and determine in it given unit  '''
    mock_weather ={
        "New York" :{"temperature ": 22, "condition": "Sunny"},
        "London" :{"temperature ": 18, "condition": "Cloudy"},
        "Berlin" : {"temperature ": 25, "condition": "Sunny"},
        "Tokyo" : {"temperature ": 23, "condition": "Rainy"}
    }
    
    weather = mock_weather.get(location, {"temperature ": "Not defined", "condition": "unknow"})
    
    return json.dump(weather)
    
tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information based on the location ",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "name of the city, e.g. : 'New york' , 'London' "},
                    "unit" : {"type": "string", "description": "unit of the temperature , e.g. : 'celcius' "},
                },
                "required": ["location"]
            },
        },
    }
]

AVAILABLE_FUNCTIONS = {
    "get_weather": get_weather,
    "calculate": calculate, # it is not there but i entered 
}

def run_model(user_message : Dict[str, Any] , function : list[str] ) -> str :
    
    sys_msg = ''' You are a agent that forcaset the weather baed on the location provided.
    Do not provide or predict weather. Based the information available you are allowed to use that . 
    
    Generate the weather report as below format :
    City : London
    weather : Cloudy
    '''
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_message},
    ]
    
    response = client.chat.completions.create(
                model="gpt-4o",
                messages = messages,
                tools= tools_schema,
                tool_choice="auto",
            )
    response_message = response.choices[0].message
    new_messages = []
    if response_message.tool_calls:
        tool_calls = response_message.tool_calls
        for tool in tool_calls:
            function_name = tool.function.name
            function_args = json.loads(tool.function.arguments)
            function_to_call = AVAILABLE_FUNCTIONS.get(function_name)
            
            
            fun_response  = function_to_call(**function_args)

            # Append the tool result as a NEW message
            new_messages.append({
                    "role": "tool",
                    "tool_call_id": tool.id,
                    "name": function_name,
                    "content": fun_response
                })
            
    response_new = response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=new_messages,
                )
    
    

run_model("Provide me weather of New York city")


run_model("Help me weather of Anthem")       
    