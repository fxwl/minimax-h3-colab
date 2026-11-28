"""Exercise streaming using a real stdlib HTTP server and no GPU."""
import http.client
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "toybox"))
from http_media import send_file, parse_range, UnsatisfiableRange


class StreamingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "sample.mp4"
        self.data = bytes(range(256)) * 8192
        self.path.write_bytes(self.data)
        file = self.path

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                send_file(self, file)

            do_HEAD = do_GET

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def request(self, method="GET", headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, "/", headers=headers or {})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def test_full_and_head(self):
        status, headers, data = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(data, self.data)
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        status, headers, data = self.request("HEAD")
        self.assertEqual(status, 200)
        self.assertEqual(int(headers["Content-Length"]), len(self.data))
        self.assertEqual(data, b"")

    def test_ranges(self):
        for value, expected in [("bytes=0-99", self.data[:100]),
                                ("bytes=100-", self.data[100:]),
                                ("bytes=-123", self.data[-123:]),
                                ("bytes=0-999999999", self.data)]:
            with self.subTest(value=value):
                status, headers, data = self.request(headers={"Range": value})
                self.assertEqual(status, 206)
                self.assertEqual(data, expected)
                self.assertEqual(int(headers["Content-Length"]), len(expected))
        status, headers, data = self.request(headers={"Range": "bytes=999999999-"})
        self.assertEqual(status, 416)
        self.assertEqual(headers["Content-Range"], f"bytes */{len(self.data)}")
        self.assertEqual(data, b"")

    def test_cache_and_if_range(self):
        _, headers, _ = self.request("HEAD")
        etag = headers["ETag"]
        self.assertEqual(self.request(headers={"If-None-Match": etag})[0], 304)
        self.assertEqual(self.request(headers={"Range": "bytes=0-3", "If-Range": etag})[2], self.data[:4])
        self.assertEqual(self.request(headers={"Range": "bytes=0-3", "If-Range": '"stale"'})[2], self.data)

    def test_invalid_range(self):
        self.assertIsNone(parse_range("bytes=0-4,8-9", 10))
        self.assertIsNone(parse_range("invalid", 10))
        self.assertIsNone(parse_range("bytes=-", 10))
        with self.assertRaises(UnsatisfiableRange):
            parse_range("bytes=0-", 0)
        with self.assertRaises(UnsatisfiableRange):
            parse_range("bytes=5-4", 10)


if __name__ == "__main__":
    unittest.main()
