######### Provider embeddings #########

###client = OpenAI(api_key = )
##  client.embeddings.create(input , embdeddingModel)
## Creaet embeddings of the documents 
## Create embeddigs of the questions
## cosine_similarity() --> to seach the questions_embeddings in document_embeddings


import json
import time
import numpy as np
import os
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from dotenv import load_dotenv

# Initialize client
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

###Create embeddings of the document content
with open('<filepath>', 'r') as f:
    tickets = json.load(f)

doc_info = [f"{t['title']}. {t['description']}" for t in tickets]
doc_res = client.embeddings.create(input=doc_info, model='text-embedding-3-small')
doc_embeddings = np.array([data.embedding for data in doc_res.data])

## Create embeddings for the question and use the same model for embeddings
query = "Database is running very slowly"  # Changed from original
ques_res = client.embeddings.create(input=[query], model='text-embedding-3-small')
query_embedding = np.array([ques_res.data[0].embedding])


similarities = cosine_similarity(query_embedding, doc_embeddings)[0]

k= 5
top_indices = np.argsort(similarities)[::-1][:k] # represent the best matching embeddings indexes after sorting - and get the top 5 match


count = 0
threshold = 0.5
for rank, idx in enumerate(top_indices, 1):
    ticket = tickets[idx]
    score = similarities[idx]
        
        # THE SOLUTION: Skip results below threshold
    if score < threshold:
            continue
        
    count += 1
    print(f"#{rank} [{score:.4f}] {ticket['title']}")
    
if count == 0:
    print("No relevant tickets found above threshold.")
else:
    print(f"\n→ {count} tickets above threshold")