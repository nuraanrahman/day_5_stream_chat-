import os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)  # Load environment variables from .env file

app = FastAPI(
    description="A simple chat application demonstrating streaming responses with OpenAI's API.",
    title="Streaming Chat API",
)
client = (OpenAI(api_key=os.getenv("OPENAI_API_KEY")))  # API key is read from environment variable OPENAI_API_KEY


class ChatRequest(BaseModel):
    message:  str = Field(..., description="The user's message to the chatbot.", gt=1,lt=1000)


# ── STEP 2: Non-streaming baseline ────────────────────────────────────────────
# Full response arrives all at once. You wait, then everything appears.

@app.post("/chat")
def chat(request: ChatRequest):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": request.message}],
    )
    return {"response": response.choices[0].message.content}


# ── STEP 3: Streaming route ────────────────────────────────────────────────────
# Tokens are yielded as Server-Sent Events the moment the model produces them.

@app.post("/chat-stream")
def chat_stream(request: ChatRequest):
    async def stream_response():
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": request.message}],
            stream=True,
        )
        for chunk in response:
            content = chunk.choices[0].delta.content
            if content is not None:
                yield f"data: {content}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream_response(), media_type="text/event-stream")
