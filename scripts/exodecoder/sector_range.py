"""Bounded, in-memory HTTP range reader for protected ASDC HDF5 objects."""

import http.client
import io
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import epic_data


BLOCK = 512 * 1024
PROBE_LIMIT = 64 * 1024**2


class RangeFailure(ValueError):
    pass


class AsdcRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        target = urlsplit(new_url)
        if target.scheme != "https" or not target.hostname or (
            target.hostname != epic_data.NASA_HOST and not target.hostname.endswith(".cloudfront.net")
        ):
            raise RangeFailure("ASDC redirected outside its HTTPS data endpoints")
        return super().redirect_request(request, response, code, message, headers, new_url)


class RangeFile(io.RawIOBase):
    def __init__(self, row, token, limit):
        super().__init__()
        epic_data.validate_url(row["url"], row["id"])
        if not token:
            raise RangeFailure("EARTHDATA_TOKEN is required for ASDC range reads")
        self.row = row
        self.limit = limit
        self.token = token
        self.received = 0
        self.charged = 0
        self.requests = 0
        self.etag = None
        self.connection = None
        self.target = None
        self.blocks = {}
        self.offset = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.row["bytes"]}[whence]
        result = offset + base
        if result < 0:
            raise RangeFailure("negative HDF5 offset")
        self.offset = result
        return result

    def tell(self):
        return self.offset

    def close(self):
        if self.connection is not None:
            self.connection.close()
        self.blocks.clear()
        super().close()

    def readinto(self, buffer):
        out = memoryview(buffer).cast("B")
        remaining = min(len(out), max(0, self.row["bytes"] - self.offset))
        done = 0
        while done < remaining:
            start = self.offset // BLOCK * BLOCK
            begin = self.offset - start
            if start not in self.blocks:
                self.blocks[start] = self.fetch(start)
            block = self.blocks[start]
            take = min(remaining - done, len(block) - begin)
            out[done:done + take] = block[begin:begin + take]
            done += take
            self.offset += take
        return done

    def confirmed_body(self, response, start, end):
        expected = f"bytes {start}-{end}/{self.row['bytes']}"
        amount = end - start + 1
        if (response.status != 206 or response.getheader("Content-Range") != expected
                or response.getheader("Content-Length") != str(amount)
                or response.getheader("Content-Encoding") not in (None, "identity")):
            raise RangeFailure(f"ASDC did not confirm the requested byte range (HTTP {response.status})")
        etag = response.getheader("ETag")
        if not etag or etag.startswith("W/") or (self.etag and etag != self.etag):
            raise RangeFailure("ASDC did not preserve the strong object validator")
        self.etag = etag
        self.charged += amount
        data = response.read(amount)
        self.received += len(data)
        if len(data) != amount:
            raise RangeFailure("ASDC returned an incomplete byte range")
        return data

    def fetch(self, start):
        end = min(start + BLOCK, self.row["bytes"]) - 1
        return self.fetch_span(start, end)

    def prefetch(self, chunks):
        starts = set()
        for offset, size in chunks:
            first = (offset // BLOCK) * BLOCK
            starts.update(range(first, offset + size, BLOCK))
        runs = []
        for start in sorted(starts.difference(self.blocks)):
            if runs and start == runs[-1][-1] + BLOCK and len(runs[-1]) < 16:
                runs[-1].append(start)
            else:
                runs.append([start])
        for run in runs:
            first = run[0]
            last = min(run[-1] + BLOCK, self.row["bytes"]) - 1
            data = self.fetch_span(first, last)
            self.blocks.update({start: data[start - first:start - first + BLOCK] for start in run})

    def fetch_span(self, start, end):
        if self.charged + end - start + 1 > self.limit:
            raise RangeFailure("the ASDC range traffic limit would be exceeded")
        self.requests += 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity", "User-Agent": "ExoDecoder/0.1"}
        try:
            if self.target is None:
                request = Request(self.row["url"], headers=headers)
                request.add_unredirected_header("Authorization", f"Bearer {self.token}")
                with build_opener(AsdcRedirect()).open(request, timeout=30) as response:
                    payload = self.confirmed_body(response, start, end)
                    self.target = urlsplit(response.geturl())
                self.connection = http.client.HTTPSConnection(self.target.hostname, timeout=30)
                return payload
            headers["If-Match"] = self.etag
            if self.target.hostname == epic_data.NASA_HOST:
                headers["Authorization"] = f"Bearer {self.token}"
            path = self.target.path + ("?" + self.target.query if self.target.query else "")
            self.connection.request("GET", path, headers=headers)
            with self.connection.getresponse() as response:
                return self.confirmed_body(response, start, end)
        except HTTPError as error:
            error.close()
            raise RangeFailure(f"ASDC range read returned HTTP {error.code}") from None
        except (URLError, OSError, http.client.HTTPException):
            raise RangeFailure("ASDC range read was interrupted") from None

    def evidence(self):
        return {"received_bytes": self.received, "charged_bytes": self.charged, "range_requests": self.requests,
                "byte_limit": self.limit, "etag": self.etag}
