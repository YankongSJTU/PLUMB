# -*- coding: utf-8 -*-
"""从截断的 Fairdata 残包里流式解出完整的条目 (当作不可信数据, 用 -I 运行, 只写文件不执行任何内容).

残包结构: 外层 zip 单条目 (deflate, 流式写出, 头里 size 可能为 0, 数据到文件末尾) = 内层 zip (zip64, 多条目).
本脚本顺序解析内层的 local file header, 凡是数据完整落在残包内的条目就解压写出; 遇到第一个不完整的条目停止.

用法:
  python -I benchmark/zip_partial_extract.py <partial.zip> <outdir> [--prefix Data_to_IDA/liver/] [--list-only] [--verify-crc]
"""
import argparse
import struct
import sys
import zlib
from pathlib import Path

CHUNK = 1 << 24


def outer_stream(f):
    """产出内层 zip 的字节块. 返回 (outer_name, generator)."""
    hdr = f.read(30)
    if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
        raise SystemExit("不是 zip (无 local file header)")
    ver, flags, method, mtime, mdate, crc, csize, usize, nlen, elen = struct.unpack("<HHHHHIIIHH", hdr[4:])
    name = f.read(nlen).decode("utf-8", "replace")
    extra = f.read(elen)
    if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF:
        p = 0
        while p + 4 <= len(extra):
            hid, hsz = struct.unpack("<HH", extra[p:p + 4])
            if hid == 0x0001:
                q = p + 4
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", extra[q:q + 8])[0]
                    q += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", extra[q:q + 8])[0]
                break
            p += 4 + hsz
    data_start = f.tell()
    fsize = f.seek(0, 2)
    avail = fsize - data_start
    print(f"[outer] name={name} method={method} flags={flags:#x} csize={csize} usize={usize} data_start={data_start} "
          f"file_size={fsize} avail={avail} ({avail / max(csize, 1) * 100 if csize else float('nan'):.1f}% of entry)", flush=True)

    def gen():
        f.seek(data_start)
        if method == 0:
            while True:
                b = f.read(CHUNK)
                if not b:
                    return
                yield b
        elif method == 8:
            d = zlib.decompressobj(-15)
            while True:
                b = f.read(CHUNK)
                if not b:
                    break
                out = d.decompress(b)
                if out:
                    yield out
                if d.eof:
                    return
            tail = d.flush()
            if tail:
                yield tail
        else:
            raise SystemExit(f"未知压缩方法 {method}")

    return name, gen()


class InnerParser:
    def __init__(self, gen):
        self.gen = gen
        self.buf = bytearray()
        self.pos = 0
        self.eof = False

    def fill(self, n):
        while len(self.buf) - self.pos < n and not self.eof:
            try:
                b = next(self.gen)
            except StopIteration:
                self.eof = True
                break
            self.buf += b
        return len(self.buf) - self.pos

    def compact(self):
        if self.pos > (1 << 28):
            del self.buf[:self.pos]
            self.pos = 0


def parse_inner(gen, outdir: Path, prefix, list_only, verify_crc, log=print):
    P = InnerParser(gen)
    n_done = n_skip = 0
    while True:
        if P.fill(30) < 30:
            log(f"[inner] 结束: 缓冲不足 30 字节 (已到残包末尾)")
            break
        hdr = bytes(P.buf[P.pos:P.pos + 30])
        if hdr[:4] != b"PK\x03\x04":
            log(f"[inner] 非 local header 签名 {hdr[:4]!r} @stream {P.pos}, 停止 (可能是 central directory)")
            break
        ver, flags, method, mtime, mdate, crc, csize, usize, nlen, elen = struct.unpack("<HHHHHIIIHH", hdr[4:])
        if P.fill(30 + nlen + elen) < 30 + nlen + elen:
            log(f"[inner] 文件名/extra 不完整, 停止")
            break
        name = bytes(P.buf[P.pos + 30:P.pos + 30 + nlen]).decode("utf-8", "replace")
        extra = bytes(P.buf[P.pos + 30 + nlen:P.pos + 30 + nlen + elen])
        p = 0
        while p + 4 <= len(extra):
            hid, hsz = struct.unpack("<HH", extra[p:p + 4])
            if hid == 0x0001:
                q = p + 4
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", extra[q:q + 8])[0]
                    q += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", extra[q:q + 8])[0]
                break
            p += 4 + hsz
        data_pos = P.pos + 30 + nlen + elen
        if name.endswith("/"):
            P.pos = data_pos
            continue
        if csize == 0 and (flags & 8):
            # 流式写出且头里无大小: 向前找 data descriptor (PK\x07\x08) 估出压缩大小 (仅作兜底)
            log(f"[inner] {name}: 头里无 csize (data descriptor), 尝试向前扫描...")
            P.fill(1 << 26)
            idx = bytes(P.buf).find(b"PK\x07\x08", data_pos + 64)
            if idx < 0:
                log(f"[inner]   找不到 data descriptor, 停止")
                break
            csize = idx - data_pos
        got = P.fill(csize)
        if got < csize:
            log(f"[inner] {name}: 不完整 ({got}/{csize} 字节, {got / max(csize, 1) * 100:.1f}%), 停止")
            break
        data = bytes(P.buf[data_pos:data_pos + csize])
        # data descriptor (可带 PK\x07\x08 签名): 16 字节 (crc,csize,usize) 或 zip64 的 24 字节; 只在 flags 第 3 位置位时存在
        dd_skip = 0
        if flags & 8:
            dd_skip = 24 if (csize > 0xFFFFFFFF or usize > 0xFFFFFFFF) else 16
            if P.fill(csize + 4) >= csize + 4 and bytes(P.buf[data_pos + csize:data_pos + csize + 4]) != b"PK\x07\x08":
                dd_skip -= 4
        try:
            raw = zlib.decompress(data, -15) if method == 8 else data
        except Exception as e:
            log(f"[inner] {name}: 解压失败 {e}, 停止")
            break
        ok = len(raw) == usize and (not verify_crc or (zlib.crc32(raw) & 0xFFFFFFFF == crc))
        if not ok:
            log(f"[inner] {name}: 大小/CRC 不符 (len {len(raw)} vs {usize}), 停止")
            break
        if list_only:
            log(f"  {name}  {usize} B  method={method} {'完整' if ok else '?'}")
        if name.startswith(prefix) and not name.endswith("/"):
            dst = outdir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not list_only:
                dst.write_bytes(raw)
                n_done += 1
                log(f"  写出 {name} ({len(raw) / 1e6:.1f} MB)")
        else:
            n_skip += 1
        del raw, data
        # 条目处理完再回收已消费的缓冲 (所有位置变量都已用完; 之前在切片前 compact 导致 data_pos 错位)
        P.pos = data_pos + csize + dd_skip
        del P.buf[:P.pos]
        P.pos = 0
    log(f"[inner] 完成: 写出 {n_done} 个条目, 跳过 {n_skip} 个 (前缀 '{prefix}')")
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("partial")
    ap.add_argument("outdir")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--verify-crc", action="store_true")
    a = ap.parse_args()
    with open(a.partial, "rb") as f:
        oname, gen = outer_stream(f)
        print(f"[outer] 内层条目: {oname}")
        parse_inner(gen, Path(a.outdir), a.prefix, a.list_only, a.verify_crc)


if __name__ == "__main__":
    main()
