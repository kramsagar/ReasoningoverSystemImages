
import json, networkx as nx

g=json.load(open("knowledge/graph.json"))
G=nx.DiGraph()

for e in g["edges"]:
    G.add_edge(e[0],e[1])

def impact(node):
    return list(nx.descendants(G,node))
