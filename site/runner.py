"""Runs ONE team's filter, inside the sandbox. It knows nothing of the leaderboard: it gets a photo and the well
positions, calls correct(), and sends the corrected photo back. Scoring happens outside, in the server.

Messages on stdin/stdout: 4-byte length, then a JSON header line, then raw image bytes (height x width x 3, uint8).
"""
import json
import os
import struct
import sys
import traceback

MEMORY_GIB = int(os.environ.get("FILTER_MEMORY_GIB", "8"))  # address space: PyTorch and ONNX Runtime reserve a lot of it


def limit():
    try:
        import resource
    except ImportError:
        return  # Windows, local trial only
    gib = 1024 ** 3
    for what, value in ((resource.RLIMIT_AS, MEMORY_GIB * gib), (resource.RLIMIT_FSIZE, 100 * 1024 ** 2), (resource.RLIMIT_CPU, 1500),
                        (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(what, (value, value))


def receive(stream):
    head = stream.read(4)
    if len(head) < 4:
        return None, None
    size = struct.unpack(">I", head)[0]
    body = stream.read(size)
    line, _, data = body.partition(b"\n")
    return json.loads(line), data


def send(stream, header, data=b""):
    body = json.dumps(header).encode() + b"\n" + data
    stream.write(struct.pack(">I", len(body)) + body)
    stream.flush()


def main(folder):
    limit()
    os.chdir(folder)  # the team's own files (a model, tables), read-only
    sys.path.insert(0, folder)
    path = os.path.join(folder, "filter.py")
    channel_in, channel_out = sys.stdin.buffer, os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    sys.stdout = sys.stderr  # the filter's own print() goes to the log, not into the channel
    import numpy as np
    try:
        scope = {"__name__": "team_filter", "__file__": path}
        exec(compile(open(path, encoding="utf-8").read(), "filter.py", "exec"), scope)
        correct = scope.get("correct")
        if not callable(correct):
            raise ValueError("the file needs a function correct(image, info)")
    except BaseException:
        send(channel_out, {"error": traceback.format_exc(limit=-3)[-1500:]})
        return
    send(channel_out, {"ready": True})
    while True:
        header, data = receive(channel_in)
        if header is None:
            return
        image = np.frombuffer(data, np.uint8).reshape(header["shape"]).copy()
        try:
            out = correct(image, header["info"])
            flags = []
            if isinstance(out, tuple) and len(out) == 2:
                out, flags = out
                flags = [str(w) for w in (flags or [])][:24]
            if not isinstance(out, np.ndarray) or out.shape != image.shape or out.dtype != np.uint8:
                raise ValueError(f"correct() must return a uint8 RGB array of shape {image.shape}")
            send(channel_out, {"flags": flags}, np.ascontiguousarray(out).tobytes())
        except BaseException:
            send(channel_out, {"error": traceback.format_exc(limit=-3)[-1500:]})
            return


if __name__ == "__main__":
    main(sys.argv[1])
