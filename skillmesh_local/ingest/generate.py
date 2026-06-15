
import json

skill='''# Sample Architecture

Falcon calls Risk Service.
Falcon calls Payment Service.
'''

graph={
 "nodes":["Falcon","Risk Service","Payment Service"],
 "edges":[["Falcon","Risk Service"],["Falcon","Payment Service"]]
}

open("knowledge/skill.md","w").write(skill)
json.dump(graph,open("knowledge/graph.json","w"),indent=2)
print("Generated skill.md and graph.json")
