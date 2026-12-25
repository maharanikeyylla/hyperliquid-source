#!/usr/bin/env python3
"""PADDUSW (66 0F DD) in node-runtime env-collect and re010 content-lifecycle interpreters (#115)."""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import node_runtime_env_collect as node  # noqa: E402
import re010_content_lifecycle_115 as content  # noqa: E402


class Image:
    def __init__(self, code):
        self.code = code

    def read(self, va, n):
        return (self.code + bytes(32))[va - 0x1000:va - 0x1000 + n]


def run_node(code, xmm=None, regs=None, mem=None):
    cpu = node.Cpu(Image(code))
    for reg, val in (xmm or {}).items():
        cpu.x[reg] = int.from_bytes(val, "little")
    for reg, val in (regs or {}).items():
        cpu.r[reg] = val
    for addr, blob in (mem or {}).items():
        cpu.mem.write(addr, blob)
    cpu.cf, cpu.zf, cpu.sf, cpu.of, cpu.pf = True, False, True, False, True
    insn = node.decode(Image(code), 0x1000)
    insn.fn(cpu)
    flags = [cpu.cf, cpu.zf, cpu.sf, cpu.of, cpu.pf]
    return {i: cpu.x[i].to_bytes(16, "little") for i in range(16)}, flags, insn.n


def run_content(code, xmm=None, regs=None, mem=None):
    world = object.__new__(content.World)
    world.stack = bytearray(content.STACK_SIZE)
    world.out = bytearray(content.OUT_SIZE)
    world.des = bytearray(content.DES_SIZE)
    world.inp = bytearray(4096)
    world.blocks = []
    world.r = [0] * 16
    world.x = [bytes(16)] * 16
    world.flags = dict(z=0, c=1, s=1, o=0, p=1)
    world.img = Image(code)
    for reg, val in (xmm or {}).items():
        world.x[reg] = val
    for reg, val in (regs or {}).items():
        world.r[reg] = val
    for addr, blob in (mem or {}).items():
        world.inp[addr - content.IN_BASE:addr - content.IN_BASE + len(blob)] = blob
    ins = content.decode(Image(code), 0x1000)
    world.step(ins, 0x1000 + ins.size)
    flags = [bool(world.flags[k]) for k in ("c", "z", "s", "o", "p")]
    return {i: world.x[i] for i in range(16)}, flags, ins.size


RUNNERS = (run_node, run_content)


class PadduswTest(unittest.TestCase):
    def test_register_saturation_and_flags(self):
        # paddusw xmm1, xmm2: each word saturates at 65535, no carry
        # between lanes, EFLAGS untouched.
        import struct
        aw = [0, 1, 32767, 32768, 60000, 65534, 65535, 10]
        bw = [0, 2, 32768, 32768, 10000, 1, 1, 65525]
        a = struct.pack("<8H", *aw)
        b = struct.pack("<8H", *bw)
        want = struct.pack("<8H", *[min(65535, x + y) for x, y in zip(aw, bw)])
        for run in RUNNERS:
            xmm, flags, size = run(bytes.fromhex("660fddca"), {1: a, 2: b})
            self.assertEqual(xmm[1], want)
            self.assertEqual(xmm[2], b)
            self.assertEqual(flags, [True, False, True, False, True])
            self.assertEqual(size, 4)

    def test_memory_source(self):
        # paddusw xmm1, [rax]
        import struct
        src = bytes(range(16))
        for run, addr in ((run_node, 0x2000), (run_content, content.IN_BASE)):
            xmm, _, _ = run(bytes.fromhex("660fdd08"),
                            {1: struct.pack("<8H", *([60000] * 8))},
                            {0: addr}, {addr: src})
            want = struct.pack("<8H", *[min(65535, 60000 + w)
                                         for w in struct.unpack("<8H", src)])
            self.assertEqual(xmm[1], want)

    def test_rex_extension(self):
        # paddusw xmm9, xmm10
        for run in RUNNERS:
            xmm, _, _ = run(bytes.fromhex("66450fddca"),
                            {9: bytes([0x40, 0x9C] * 8), 10: bytes([0x60, 0xEA] * 8)})
            self.assertEqual(xmm[9], bytes([0xFF, 0xFF] * 8))

    def test_prefix_forms_fail_closed(self):
        # Bare MMX PADDUSW and F2/F3-prefixed forms are not the SSE2
        # instruction and must stay refused.
        for run in RUNNERS:
            for code in ("0fd8ca", "f2660fddca", "f3660fddca"):
                with self.assertRaises((node.EmuError, content.Fault)):
                    run(bytes.fromhex(code), {1: bytes(16), 2: bytes(16)})


if __name__ == "__main__":
    unittest.main()
