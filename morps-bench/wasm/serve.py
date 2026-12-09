"""Serve www/ with the two headers that make a page cross-origin isolated
(COOP same-origin, COEP require-corp), without which the browser withholds
SharedArrayBuffer and the threaded module cannot start; and under keys/
the key directories the command keeps (`morps-bench` in the system's
temporary directory). Local use only."""
import http.server
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "www")
KEYS = os.path.join(tempfile.gettempdir(), "morps-bench")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def translate_path(self, path):
        # wasm-bindgen-rayon's worker helper imports the package directory,
        # as a bundler would resolve it: answer with the entry module.
        name = os.path.basename(path.split("?")[0])
        if path.startswith("/keys/") and name.endswith(".keys"):
            return os.path.join(KEYS, name)
        p = super().translate_path(path)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "morps_bench_wasm.js")):
            return os.path.join(p, "morps_bench_wasm.js")
        return p


Handler.extensions_map[".js"] = "text/javascript"
Handler.extensions_map[".wasm"] = "application/wasm"

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
    print(f"http://localhost:{port}/")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
