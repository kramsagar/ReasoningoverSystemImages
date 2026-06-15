
import json,networkx as nx
class GraphEngine:
    def __init__(self,path='knowledge/graph.json'):
        g=json.load(open(path))
        self.G=nx.DiGraph()
        for e in g['edges']:
            self.G.add_edge(e[0],e[1])
    def impact(self,node):
        return list(nx.descendants(self.G,node))
