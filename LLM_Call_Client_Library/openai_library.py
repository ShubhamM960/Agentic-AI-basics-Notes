from openai import OpenAI
import anthropic
import google.genai as genai
import os

api_key = os.getenv('OPENAI_API_KEY')
client = OpenAI(api_key=api_key)

try:
    response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature= 0.5,
            messages=[
                {"role": "system", "content": "Helping agent help to generate response."},
                {"role": "user", "content": 'Questions'}
            ],
            
        )
        # Best Practice: Safely access nested attributes
    content = response.choices[0].message.content
except Exception as e:
    print(f"error is : {e}")
    
####======================================================
##############  Open Router.   ##################
#####===================================================== 
model_name="meta-llama/llama-3.1-70b-instruct"

api_key = userdata.get('OPENROUTER_API_KEY') # for Colab
api_key = os.environ.get('OPENAI_API_KEY')  #for Python

if not api_key:
    print("Error: OPENROUTER_API_KEY not found in Colab Secrets.") 

    # We use the standard OpenAI library, but point it to OpenRouter's gateway
client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

try:
    response = client.chat.completions.create(
    model=model_name,
    messages=[
        {"role": "user", "content": 'questions'}
            ]
    )
    content=  response.choices[0].message.content
except Exception as e:
    print(f"OpenRouter API Error: {str(e)}") 