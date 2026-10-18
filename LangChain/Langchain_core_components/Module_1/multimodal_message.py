#multimodal message means :  the ability to work with data that comes in different forms, such as text, audio, images, and video. 

#Discover to Langchain website for more



##########################    E.g.: -1 : IMAGE FILE UPLOAD AND BASE64   #########################
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from ipywidgets import FileUpload
from IPython.display import display
import base64

uploader = FileUpload(accept='.png', multiple=False)
display(uploader)

# Get the first (and only) uploaded file dict
uploaded_file = uploader.value[0]

# This is a memoryview
content_mv = uploaded_file["content"]

# Convert memoryview -> bytes
img_bytes = bytes(content_mv)  # or content_mv.tobytes()

# Now base64 encode
img_b64 = base64.b64encode(img_bytes).decode("utf-8")

agent = create_agent(
    model = 'openai:gpt-5.5',
    system_prompt="You are an multitasking agent, best in image and audio reading work.",
)

multimodal_question = HumanMessage(content=[
    {"type": "text", "text": "Tell me about this capital"},
    {"type": "image", "base64": img_b64, "mime_type": "image/png"}
])

response = agent.invoke(
    {"messages": [multimodal_question]}
)

print(response['messages'][-1].content)





##########################    E.g.: -2 : AUDIO FILE AND BASE64   #########################

import sounddevice as sd
from scipy.io.wavfile import write
import base64
import io
import time
from tqdm import tqdm

# Recording settings
duration = 5  # seconds
sample_rate = 44100

print("Recording...")
audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
# Progress bar for the duration
for _ in tqdm(range(duration * 10)):   # update 10× per second
    time.sleep(0.1)
sd.wait()
print("Done.")

# Write WAV to an in-memory buffer
buf = io.BytesIO()
write(buf, sample_rate, audio)
wav_bytes = buf.getvalue()

aud_b64 = base64.b64encode(wav_bytes).decode("utf-8")


audio_agent = create_agent(
    model='gpt-audio',
)

multimodal_question = HumanMessage(content=[
    {"type": "text", "text": "Tell me about this audio file"},
    {"type": "audio", "base64": aud_b64, "mime_type": "audio/wav"}
])

response = audio_agent.invoke(
    {"messages": [multimodal_question]}
)

print(response['messages'][-1].content)