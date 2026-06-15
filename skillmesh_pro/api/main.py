
from fastapi import FastAPI
from graph.graph_engine import GraphEngine

app=FastAPI()
g=GraphEngine()

@app.get('/impact/{node}')
def impact(node:str):
    return {'impacts':g.impact(node)}
