"""Offline regression tests for download choices and use of the repaired list."""
import csv
from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import requests

from demo import Patch, write_training
import public_data as data


class NetworkTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"HTTPS_PROXY": "http://forward.invalid:3578",
                                      "REQUESTS_CA_BUNDLE": "test.pem"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.calls = []
        self.session = data.PublicSession()
        self.addCleanup(self.session.close)
        self.adapter = self.session.get_adapter(data.HF)
        mock = patch.object(self.adapter, "send", side_effect=self.receive)
        mock.start()
        self.addCleanup(mock.stop)
        netrc = patch("requests.sessions.get_netrc_auth", side_effect=AssertionError("automatic login"))
        netrc.start()
        self.addCleanup(netrc.stop)

    def receive(self, request, **kwargs):
        self.assertNotIn("Authorization", request.headers)
        self.assertNotIn("Proxy-Authorization", request.headers)
        self.calls.append((request, kwargs))
        resp = requests.Response()
        resp.request = request
        resp.status_code = 200
        resp.url = request.url
        resp.raw = io.BytesIO(b"public data")
        return resp

    def test_direct_is_default_and_reusable(self):
        for flag in (None, "1", "0"):
            if flag is not None:
                os.environ["VSG_NETWORK_ENV"] = flag
            with self.session.get(data.HF) as resp:
                self.assertEqual(resp.content, b"public data")
            config = self.calls[-1][1]
            if flag == "1":
                self.assertEqual(config["verify"], "test.pem")
                self.assertEqual(config["proxies"]["https"], os.environ["HTTPS_PROXY"])
            else:
                self.assertIs(config["verify"], True)
                self.assertEqual(config["proxies"], {})
            self.assertFalse(self.session.trust_env)

    def test_redirect_uses_its_own_proxy_exclusions(self):
        os.environ.update(VSG_NETWORK_ENV="1", NO_PROXY="cdn.invalid")
        os.environ.pop("REQUESTS_CA_BUNDLE")

        def redirect(request, **kwargs):
            response = self.receive(request, **kwargs)
            if len(self.calls) == 1:
                response.status_code = 302
                response.headers["Location"] = "https://cdn.invalid/file"
            return response

        self.adapter.send.side_effect = redirect
        with self.session.get(data.HF) as resp:
            self.assertEqual(len(resp.history), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertIn("https", self.calls[0][1]["proxies"])
        self.assertEqual(self.calls[1][1]["proxies"], {})
        self.assertIs(self.calls[1][1]["verify"], True)

    def test_redirect_back_onto_proxy(self):
        os.environ.update(VSG_NETWORK_ENV="1", NO_PROXY="huggingface.co",
                          CURL_CA_BUNDLE="fallback.pem")

        def redirect(request, **kwargs):
            response = self.receive(request, **kwargs)
            if len(self.calls) == 1:
                response.status_code = 302
                response.headers["Location"] = "https://cdn.invalid/file"
            return response

        self.adapter.send.side_effect = redirect
        with self.session.get(data.HF) as resp:
            self.assertEqual(len(resp.history), 1)
        self.assertEqual(self.calls[0][1]["proxies"], {})
        self.assertEqual(self.calls[1][1]["proxies"]["https"], os.environ["HTTPS_PROXY"])
        self.assertEqual(self.calls[1][1]["verify"], "test.pem")

    def test_refuse_downgrade_and_unknown_setting(self):
        with self.assertRaises(ValueError):
            self.session.get("http://insecure.invalid")
        os.environ["VSG_NETWORK_ENV"] = "yes"
        with self.assertRaises(ValueError):
            self.session.get(data.S3)
        self.assertEqual(len(self.calls), 0)

    def test_curl_bundle_fallback(self):
        os.environ.update(VSG_NETWORK_ENV="1", CURL_CA_BUNDLE="fallback.pem")
        os.environ.pop("REQUESTS_CA_BUNDLE")
        self.session.get(data.S3).close()
        self.assertEqual(self.calls[0][1]["verify"], "fallback.pem")

    def test_corruption_and_safe_resumption(self):
        os.environ["VSG_NETWORK_ENV"] = "1"
        with tempfile.TemporaryDirectory() as work, patch.object(data, "LOCAL", SimpleNamespace(session=self.session)):
            path = Path(work)/"checked"
            required = hashlib.sha256(b"public data").hexdigest()
            with self.assertRaises(ValueError):
                data.fetch((data.HF, path, "a"*64))
            self.assertFalse(list(Path(work).iterdir()))
            data.fetch((data.HF, path, required))
            data.fetch((data.HF, path, required))
            self.assertEqual(len(self.calls), 2)
            path.write_bytes(b"bad")
            with self.assertRaises(OSError):
                data.fetch((data.HF, path, required))
            self.assertEqual(len(self.calls), 2)
            self.assertEqual(path.read_bytes(), b"bad")

    def test_no_fallback_to_direct_when_proxy_fails(self):
        os.environ["VSG_NETWORK_ENV"] = "1"
        self.adapter.send.side_effect = requests.exceptions.ProxyError("simulated failure")
        with tempfile.TemporaryDirectory() as work, patch.object(data, "LOCAL", SimpleNamespace(session=self.session)):
            with patch.object(data.time, "sleep"), self.assertRaises(OSError):
                data.fetch((data.HF, Path(work)/"item", "0"*64))
            self.assertEqual(self.adapter.send.call_count, 5)
            self.assertTrue(all("https" in r.kwargs["proxies"] for r in self.adapter.send.call_args_list))
            self.assertFalse(list(Path(work).iterdir()))


class ExportTests(unittest.TestCase):
    def test_matched_only(self):
        boxes = [Patch(SimpleNamespace(segment_name="one"), (2, j, 1, 19, j+128, 129)) for j in (20, 4)]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"one.training.csv"
            write_training(path, boxes)
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["role"] for r in rows], ["matched", "matched"])
            self.assertEqual([int(r["y0"]) for r in rows], [20, 4])
            expected = path.read_bytes()
            for item in (replace(boxes[0], is_validation=True), replace(boxes[0], is_unlabeled=True),
                         boxes[1], replace(boxes[0], segment=SimpleNamespace(segment_name="two"),
                                           bbox=(2, 0, 0, 19, 128, 128))):
                with self.assertRaises(ValueError):
                    write_training(path, [*boxes, item])
                self.assertEqual(path.read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
