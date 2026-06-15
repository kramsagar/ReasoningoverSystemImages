
import json
from ingest.copilot_client import analyze_image

def generate(image_path):
    data=analyze_image(image_path)
    open('knowledge/skill.md','w').write(data['skill_md'])
    json.dump(data['graph_json'],open('knowledge/graph.json','w'),indent=2)
