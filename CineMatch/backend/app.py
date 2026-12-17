import json
import re
import subprocess
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

PROJECT_DIR = Path(__file__).resolve().parent.parent
ENGINE = PROJECT_DIR / "build" / "uni_movie"
MOVIES_FILE = PROJECT_DIR / "Miniproject/data/processed/movies.tsv"

HOST = "127.0.0.1"
PORT = 8080


def find_movie(title):
    """Find a movie by exact title, then partial title."""
    title = title.strip().casefold()
    movies = []

    with open(MOVIES_FILE, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.rstrip("\r\n").split("\t", 2)

            if len(parts) != 3:
                continue

            movie_id, movie_title, document = parts
            movies.append((movie_id, movie_title, document))

    for movie in movies:
        if movie[1].casefold() == title:
            return movie

    matches = [
        movie for movie in movies
        if title in movie[1].casefold()
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        raise ValueError(
            "Multiple movies match. Enter a more specific title."
        )

    raise ValueError("Movie title not found in the dataset.")


def search_movies(query, excluded_id=None):
    """Run the existing C++ recommendation engine."""
    process = subprocess.run(
        [str(ENGINE), "--search"],
        input=query + "\nexit\n",
        capture_output=True,
        text=True,
        cwd=PROJECT_DIR,
        timeout=60
    )

    if process.returncode != 0:
        raise RuntimeError(
            process.stderr.strip() or "C++ search engine failed."
        )

    pattern = (
        r"^\s*\d+\.\s+(.+?)\n"
        r"Movie ID:\s*(\S+)\n"
        r"Angular Distance:\s*([0-9.eE+-]+)"
    )

    matches = re.findall(pattern, process.stdout, re.MULTILINE)

    results = []

    for title, movie_id, distance in matches:
        if excluded_id is not None and movie_id == excluded_id:
            continue

        results.append({
            "title": title.strip(),
            "id": movie_id,
            "distance": float(distance)
        })

    return results


class CineMatchHandler(BaseHTTPRequestHandler):

    def send_json(self, status, data):
        response = json.dumps(data).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()

        self.wfile.write(response)

    def do_OPTIONS(self):
        self.send_json(200, {"message": "OK"})

    def do_GET(self):
        if self.path == "/":
            self.send_json(200, {
                "message": "CineMatch API is running."
            })
        else:
            self.send_json(404, {"error": "Endpoint not found."})

    def do_POST(self):
        if self.path != "/api/recommend":
            self.send_json(404, {"error": "Endpoint not found."})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))

            if length <= 0 or length > 10000:
                self.send_json(400, {"error": "Invalid request size."})
                return

            body = self.rfile.read(length)
            data = json.loads(body.decode("utf-8"))

            mode = data.get("mode", "")
            query = data.get("query", "").strip()

            if not query:
                self.send_json(400, {"error": "Please enter a search query."})
                return

            if len(query) > 500:
                self.send_json(400, {"error": "Query is too long."})
                return

            excluded_id = None

            if mode == "description":
                search_query = query

            elif mode == "title":
                movie_id, movie_title, document = find_movie(query)

                # Use the selected movie's complete document.
                search_query = movie_title + " " + document
                excluded_id = movie_id

            else:
                self.send_json(400, {
                    "error": "Mode must be description or title."
                })
                return

            results = search_movies(search_query, excluded_id)

            self.send_json(200, {"results": results})

        except ValueError as error:
            self.send_json(400, {"error": str(error)})

        except subprocess.TimeoutExpired:
            self.send_json(504, {"error": "Recommendation search timed out."})

        except Exception as error:
            print("Backend error:", error)
            self.send_json(500, {"error": "Internal server error."})


if __name__ == "__main__":
    if not ENGINE.exists():
        raise FileNotFoundError("C++ executable not found. Build uni_movie first.")

    if not MOVIES_FILE.exists():
        raise FileNotFoundError("Movie dataset not found.")

    server = HTTPServer((HOST, PORT), CineMatchHandler)

    print(f"CineMatch API running at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCineMatch API stopped.")
        server.server_close()
