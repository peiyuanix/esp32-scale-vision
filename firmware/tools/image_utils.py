"""Minimal 8-bit grayscale image I/O, no external Python dependencies."""
import struct
import zlib
from pathlib import Path

def read_pgm(path):
    return parse_pgm(Path(path).read_bytes())

def parse_pgm(data):
    cursor = 0
    tokens = []
    while len(tokens) < 4:
        while cursor < len(data):
            if data[cursor] in b' \t\r\n':
                cursor += 1
            elif data[cursor] == 35:
                cursor = data.index(b'\n', cursor) + 1
            else:
                break
        start = cursor
        while cursor < len(data) and data[cursor] not in b' \t\r\n#':
            cursor += 1
        tokens.append(data[start:cursor])
    if tokens[0] != b'P5' or tokens[3] != b'255':
        raise ValueError("Expected binary 8-bit PGM (P5, maxval 255)")
    w, h = map(int, tokens[1:3])
    if w <= 0 or h <= 0 or cursor >= len(data):
        raise ValueError("Invalid dimensions/header")
    cursor += 2 if data[cursor:cursor+2] == b'\r\n' else 1
    pixels = data[cursor:]
    if len(pixels) != w*h:
        raise ValueError(f"PGM length {len(pixels)} != {w*h}")
    return w, h, pixels

def png_bytes(w,h,pixels):
    if len(pixels) != w*h:
        raise ValueError("Pixel count mismatch")
    def chunk(tag,body):
        return struct.pack('>I',len(body))+tag+body+struct.pack('>I',zlib.crc32(tag+body)&0xffffffff)
    raw=b''.join(b'\0'+pixels[i:i+w] for i in range(0,len(pixels),w))
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,0,0,0,0))+chunk(b'IDAT',zlib.compress(raw,6))+chunk(b'IEND',b'')
