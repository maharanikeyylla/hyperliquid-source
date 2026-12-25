#!/usr/bin/env python3
"""PSUBSB 66 0F D8 in the dex-kind and evm-arith interpreters (#115).

Both tools run concrete node #115 bodies through their own x86
decoders and model 16-byte xmm operands (dex-kind: movups load/store
for its Main/Hip3 serializers and exact-name visitors; evm-arith:
por/pxor/psubw/psubd in its decode wrapper / XMachine.step), but
neither decoded PSUBSB, so every `66 0f e8` raised an
unsupported-opcode error. The fix decodes and executes it:
saturating signed subtract per byte lane (no borrow between
lanes), an aligned m128 source, REX.R destination extension, flags
untouched; the MMX form without 66h and F2/F3-prefixed forms stay
refused.
"""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import dex_kind_state_codec_115 as dex  # noqa: E402
import evm_arith_opcodes_115 as arith  # noqa: E402

VA = 0x1000
DEX_SRC = 0x1000_0000  # dex-kind scratch base, 16-byte aligned
ARITH_SRC = 0x20000  # 16-byte aligned

DEST = [0x00, 0x01, 0x7F, 0x80, 0xFF, 0x10, 0x05, 0xFF,
        0x03, 0x00, 0xC8, 0x64, 0x01, 0xFE, 0x80, 0x2A]
SRC = [0x01, 0x01, 0x80, 0x7F, 0x01, 0x20, 0x05, 0xFF,
       0x04, 0x00, 0xC7, 0x65, 0x00, 0xFF, 0x81, 0x29]
def _signed(v):
    return v - 256 if v >= 128 else v


WANT = [min(127, max(-128, _signed(a) - _signed(b))) & 0xFF
        for a, b in zip(DEST, SRC)]


def pack(values):
    return int.from_bytes(bytes(values), "little")


class DexImage:
    def __init__(self, code, base=VA):
        self.base = base
        self.buf = bytes(code) + b"\xc3" + b"\x90" * 16
        self.cache = {}
        self.reloc = {}

    def read(self, va, n):
        off = va - self.base
        return self.buf[off:off + n]


class ArithImage:
    """Minimal image: code bytes at VA, no ELF sections."""

    def __init__(self, code):
        self.data = code.ljust(32, b"\x90")
        self.relative = {}

    def code(self, va, size):
        return self.data[va - VA:va - VA + size]

    def section_of(self, va):
        return (None, None)

    def read(self, va, size):
        raise AssertionError(f"unexpected image read at {va:#x}")


def run_dex(hexbytes, dest=DEST, src=SRC):
    m = dex.Machine(DexImage(bytes.fromhex(hexbytes)), {})
    m.xmm[0] = pack(dest)
    m.xmm[1] = pack(src)
    m.zf = m.cf = True
    m.run(VA, limit=10)
    return m


def run_arith(hexbytes, dest=DEST, src=SRC):
    m = arith.XMachine(ArithImage(bytes.fromhex(hexbytes)))
    m.xmm[0] = pack(dest)
    m.xmm[1] = pack(src)
    m.zf = m.cf = m.sf = m.pf = True
    nxt = m.step(VA)
    return m, nxt


class Psubsb(unittest.TestCase):
    def test_register_saturating_lanes_and_flags(self):
        m = run_dex("660fe8c1")  # psubsb xmm0, xmm1
        self.assertEqual(m.xmm[0], pack(WANT))
        self.assertEqual(m.xmm[1], pack(SRC))
        self.assertTrue(m.zf and m.cf)
        m, nxt = run_arith("660fe8c1")
        self.assertEqual(nxt, VA + 4)
        self.assertEqual(m.xmm[0], pack(WANT))
        self.assertEqual(m.xmm[1], pack(SRC))
        self.assertTrue(m.zf and m.cf and m.sf and m.pf)

    def test_memory_source_and_alignment(self):
        # dex-kind: psubsb xmm0, [rax]
        m = dex.Machine(DexImage(bytes.fromhex("660fe800")), {})
        m.store(DEX_SRC, pack(SRC), 16)
        m.regs[0] = DEX_SRC
        m.xmm[0] = pack(DEST)
        m.run(VA, limit=10)
        self.assertEqual(m.xmm[0], pack(WANT))
        # Legacy SSE m128 must be 16-byte aligned; dest stays intact.
        m = dex.Machine(DexImage(bytes.fromhex("660fe800")), {})
        m.store(DEX_SRC + 1, pack(SRC), 16)
        m.regs[0] = DEX_SRC + 1
        m.xmm[0] = pack(DEST)
        with self.assertRaises(dex.Reject):
            m.run(VA, limit=10)
        self.assertEqual(m.xmm[0], pack(DEST))
        # evm-arith: same encoding and alignment rule.
        m = arith.XMachine(ArithImage(bytes.fromhex("660fe800")))
        m.add_region(ARITH_SRC, 0x100)
        m.store(ARITH_SRC, 16, pack(SRC))
        m.regs[0] = ARITH_SRC
        m.xmm[0] = pack(DEST)
        self.assertEqual(m.step(VA), VA + 4)
        self.assertEqual(m.xmm[0], pack(WANT))
        m = arith.XMachine(ArithImage(bytes.fromhex("660fe800")))
        m.add_region(ARITH_SRC, 0x100)
        m.store(ARITH_SRC, 16, pack(SRC))
        m.regs[0] = ARITH_SRC + 1
        m.xmm[0] = pack(DEST)
        with self.assertRaises(arith.ToolError):
            m.step(VA)
        self.assertEqual(m.xmm[0], pack(DEST))

    def test_rex_r_destination(self):
        m = dex.Machine(DexImage(bytes.fromhex("66440fe8c1")), {})  # psubsb xmm8, xmm1
        m.xmm[8] = pack(DEST)
        m.xmm[1] = pack(SRC)
        m.run(VA, limit=10)
        self.assertEqual(m.xmm[8], pack(WANT))
        self.assertEqual(m.xmm[0], 0)
        m = arith.XMachine(ArithImage(bytes.fromhex("66440fe8c1")))
        m.xmm[8] = pack(DEST)
        m.xmm[1] = pack(SRC)
        self.assertEqual(m.step(VA), VA + 5)
        self.assertEqual(m.xmm[8], pack(WANT))
        self.assertEqual(m.xmm[0], 0)

    def test_mmx_and_f2_f3_forms_refused(self):
        for hexbytes in ("0fe8c1", "f3660fe8c1", "f2660fe8c1"):
            with self.subTest(code=hexbytes):
                m = dex.Machine(DexImage(bytes.fromhex(hexbytes)), {})
                m.xmm[0] = pack(DEST)
                m.xmm[1] = pack(SRC)
                with self.assertRaises(dex.Reject):
                    m.run(VA, limit=10)
                self.assertEqual(m.xmm[0], pack(DEST))
                m = arith.XMachine(ArithImage(bytes.fromhex(hexbytes)))
                m.xmm[0] = pack(DEST)
                m.xmm[1] = pack(SRC)
                with self.assertRaises(arith.ToolError):
                    m.step(VA)
                self.assertEqual(m.xmm[0], pack(DEST))

    def test_decode_shape(self):
        ins = dex.decode(DexImage(bytes.fromhex("660fe8c1")), VA)
        self.assertEqual(ins.op, "psubsb")
        self.assertEqual(ins.length, 4)
        self.assertEqual(ins.reg, 0)
        self.assertEqual(ins.rm, ("reg", 1))
        form = arith.decode(bytes.fromhex("660fe8c1").ljust(16, b"\x90"), VA)
        self.assertEqual(form["op"], 0x0FE8)
        self.assertEqual(form["len"], 4)
        self.assertEqual(form["reg"], 0)
        self.assertEqual(form["rm"], ("r", 1))


if __name__ == "__main__":
    unittest.main()
