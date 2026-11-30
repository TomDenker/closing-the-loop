"""
prepare_display.py - fetches a few hundred SHARP training tiles (224 x 224) of hospital 1, for DISPLAY on the page only.

Run:  .venv/bin/python prepare_display.py          (at most 150 MB from Zenodo record 10519652, file pathmnist_224.npz)

 - Only the BEGINNING of the member train_images.npy is requested (HTTP range). The test images of hospital 2 sit in another member of the
   archive and are never downloaded. If the server does not answer with a partial file, or the first member is another one, nothing is kept.
 - Every sharp tile is compared with its 28-pixel version in our research file; only tiles that match AND are part of the rehearsal research
   file (so not part of the stand-in exam) are kept.
 - Result: data/display/tiles224.npz (images, labels). Training never uses it.
"""
import ast
import os
import struct
import urllib.request
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://zenodo.org/records/10519652/files/pathmnist_224.npz?download=1"
MAX_BYTES, WANTED = 150_000_000, 700


def fetch_first_training_images():
    request = urllib.request.Request(URL, headers={"Range": f"bytes=0-{MAX_BYTES - 1}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise SystemExit(f"the server sends no partial file (status {response.status}): stopped, nothing kept")
        head = response.read(30)
        if head[:4] != b"PK\x03\x04":
            raise SystemExit("not a zip file: stopped")
        method, name_len, extra_len = struct.unpack("<H", head[8:10])[0], *struct.unpack("<HH", head[26:30])
        name = response.read(name_len).decode()
        response.read(extra_len)
        print("first member:", name, "compression", method)
        if name != "train_images.npy" or method not in (0, 8):
            raise SystemExit("the first member is not train_images.npy: stopped")
        unpack = zlib.decompressobj(-15) if method == 8 else None
        data, loaded, need = bytearray(), 30 + name_len + extra_len, None
        while need is None or len(data) < need:
            block = response.read(1 << 20)
            if not block or loaded > MAX_BYTES:
                break
            loaded += len(block)
            data += unpack.decompress(block) if unpack else block
            if need is None and len(data) > 1000:
                header_len = struct.unpack("<H", data[8:10])[0]
                header = ast.literal_eval(data[10:10 + header_len].decode().strip())
                print("array:", header)
                assert header["descr"] == "|u1" and header["shape"][1:] == (224, 224, 3) and not header["fortran_order"]
                start, size = 10 + header_len, 224 * 224 * 3
                need = start + WANTED * size
    count = min(WANTED, (len(data) - start) // size)
    print(f"downloaded about {loaded / 1e6:.0f} MB, {count} tiles")
    return np.frombuffer(bytes(data[start:start + count * size]), np.uint8).reshape(count, 224, 224, 3)


def main():
    sharp = fetch_first_training_images()
    full = np.load(os.path.join(HERE, "data", "research", "pathmnist_trainval.npz"))
    small, labels = full["train_images"][:len(sharp)], full["train_labels"].ravel()[:len(sharp)]
    rehearsal = {t.tobytes() for t in np.load(os.path.join(HERE, "data", "research_standin", "pathmnist_trainval.npz"))["train_images"]}
    averaged = sharp.reshape(len(sharp), 28, 8, 28, 8, 3).mean((2, 4))
    difference = np.abs(averaged - small).mean((1, 2, 3))
    shuffled = np.abs(averaged - np.roll(small, 1, 0)).mean((1, 2, 3))
    print(f"difference to own 28-pixel tile: median {np.median(difference):.1f}, to a neighbour tile: median {np.median(shuffled):.1f}")
    keep = (difference < 12) & (difference < 0.6 * shuffled) & np.array([t.tobytes() in rehearsal for t in small])
    os.makedirs(os.path.join(HERE, "data", "display"), exist_ok=True)
    np.savez(os.path.join(HERE, "data", "display", "tiles224.npz"), images=sharp[keep], labels=labels[keep], index=np.where(keep)[0])
    print("kept", int(keep.sum()), "tiles; per class", np.bincount(labels[keep], minlength=9).tolist())


if __name__ == "__main__":
    main()
