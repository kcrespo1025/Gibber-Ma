"""Generate simple placeholder PNG icons for the extension."""
import struct, zlib, os

def make_png(size, bg=(11,15,20), fg=(166,255,203)):
    """Minimal PNG with a solid background and a small dot in the centre."""
    def chunk(name, data):
        c = zlib.crc32(name + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", c)

    rows = []
    cx, cy = size // 2, size // 2
    r = max(2, size // 5)
    for y in range(size):
        row = b"\x00"
        for x in range(size):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                row += bytes(fg)
            else:
                row += bytes(bg)
        rows.append(row)

    raw = b"".join(rows)
    compressed = zlib.compress(raw)
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )
    return png

out = os.path.dirname(os.path.abspath(__file__))
for size, name in [(16, "icon16.png"), (48, "icon48.png"), (128, "icon128.png")]:
    path = os.path.join(out, name)
    with open(path, "wb") as f:
        f.write(make_png(size))
    print(f"wrote {name}")
