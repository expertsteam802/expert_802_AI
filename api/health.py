"""Simple health endpoint."""
import json
from http.server import BaseHTTPRequestHandler

class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"ok": True, "name": "Expert 802", "platform": "ExpertsTeam DevStudio", "creator": "ChrisExpert", "language": "English", "engine": "expert802-cognitive-core"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
