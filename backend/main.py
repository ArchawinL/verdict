import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

app = FastAPI()


class DefinitionReq(BaseModel):
    phrase :str
    # This field should be for "big" context. Yet to decide whether the chroma retriever should be passed. 
    retriever: Chroma.as_retriever 


@app.get("/")
async def root():
    return {"message":"Verdict Running ✅"}

@app.post("/define")
async def define(def_request: DefinitionReq):

    phrase = def_request.phrase
    retriever = def_request.retriever

    # Model is local to our server
    model = OllamaLLM(model="llama3.2")

    # Could store in text file instead
    template = """
    You are an expert in the english language and defining terms in a way that helps ESL speakers.
    Your response MUST be a single, concise sentence. Do not include any introductory or concluding phrases.
    Provide 1 to 3 examples.

    Here are relevant materials containing the context of the word: {context}

    Here is the phrase to help define: {phrase}

    DEFINITION:
    """


    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | model

    term = ""

    contexts = retriever.invoke(phrase)
    result = chain.invoke({"context": contexts, "phrase": phrase})

