
from fastapi import FastAPI
from rag.graph_rag import impact

app=FastAPI()

@app.get("/impact/{node}")
def get_impact(node:str):
    return {"node":node,"impacts":impact(node)}
