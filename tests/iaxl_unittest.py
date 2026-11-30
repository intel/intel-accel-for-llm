#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""iaxl unit tests. Run inside the dev container from the repo root:

    python3 tests/iaxl_unittest.py [-v]

The zip backends are selected with the usual IAXL_*_ZIP_ENABLE variables; the CPU backend is on
unless disabled explicitly. Round trips are checked bit-exactly, so lossy truncation is off.
"""

import os
import unittest

os.environ.setdefault("IAXL_CPU_ZIP_ENABLE", "1")
os.environ["IAXL_KV_LOSSY_TRUNC"] = "0"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from iaxl import torch_ext  # noqa: E402


class TestKvZip(unittest.TestCase):
    """Sample usage of compress_tensors / decompress_tensors."""

    def test_roundtrip(self):
        # Inputs: contiguous CPU tensors of one dtype and size.
        tensors = [torch.randn(2, 16, 128, dtype=torch.bfloat16) for _ in range(8)]
        # Segmented compression (IAXL_ZIP_SEGMENT_SIZE_KB) uses the inputs as scratch, so keep
        # copies to compare against.
        expected = [t.clone() for t in tensors]

        # Compress: one uint8 tensor (the block) per input.
        blocks = torch_ext.compress_tensors(tensors)
        self.assertEqual(len(blocks), len(tensors))
        for b in blocks:
            self.assertEqual(b.dtype, torch.uint8)

        # Decompress into preallocated tensors of the original shape and dtype.
        outs = [torch.empty_like(t) for t in tensors]
        torch_ext.decompress_tensors(blocks, outs)
        for e, o in zip(expected, outs):
            self.assertTrue(torch.equal(e, o))

    def test_compressible(self):
        tensors = [torch.zeros(64 * 1024, dtype=torch.bfloat16) for _ in range(4)]
        blocks = torch_ext.compress_tensors(tensors)
        for t, b in zip(tensors, blocks):
            # IAXL_ZIP_EXPONENT_ONLY keeps half of every segment raw.
            self.assertLess(b.numel(), t.numel() * t.element_size() * 0.6)


class TestScratchPool(unittest.TestCase):
    """The scratch pool cuts pages from free slot ranges, lowest address first."""

    def setUp(self):
        self.slot = torch_ext.SCRATCH_SLOT_BYTES
        self.pool = torch_ext.ScratchPool(10 * self.slot, pin_memory=False)
        self.addCleanup(self.pool.close)

    def test_pages_take_whole_slots(self):
        a = self.pool.allocate(2, self.slot + 1)
        self.assertEqual(a.indices, [0, 2])
        b = self.pool.allocate(3, 100)
        self.assertEqual(b.indices, [4, 5, 6])
        self.assertEqual(self.pool.available_count(), 3)

    def test_release_in_any_order_and_reuse_holes(self):
        a = self.pool.allocate(2, self.slot)  # slots 0-1
        b = self.pool.allocate(3, self.slot)  # slots 2-4
        c = self.pool.allocate(2, self.slot)  # slots 5-6
        self.pool.release(a)  # free: 0-1 and 7-9, before b and c come back
        d = self.pool.allocate(3, self.slot)  # one allocation spread over both holes
        self.assertEqual(d.indices, [0, 1, 7])
        e = self.pool.allocate(1, 2 * self.slot)
        self.assertEqual(e.indices, [8])
        self.assertIsNone(self.pool.allocate(1, self.slot))  # full
        for x in (c, e, b, d):
            self.pool.release(x)
        self.assertEqual(self.pool.free_ranges(), [(0, 10)])  # every neighbour merged back

    def test_failure_changes_nothing(self):
        self.pool.allocate(4, self.slot)
        before = self.pool.free_ranges()
        self.assertIsNone(self.pool.allocate(4, 2 * self.slot))  # 6 free slots hold 3 such pages
        self.assertEqual(self.pool.free_ranges(), before)

    def test_random_mixed_pages_never_overlap(self):
        import random

        rng = random.Random(0)
        live = []
        for _ in range(2000):
            if live and rng.random() < 0.5:
                self.pool.release(live.pop(rng.randrange(len(live))))
            else:
                a = self.pool.allocate(rng.randint(1, 3), rng.choice([1, 2, 3]) * self.slot)
                if a is not None:
                    live.append(a)
            held = sorted((i, i + a.slots_per_page) for a in live for i in a.indices)
            spans = sorted(held + [(s, s + n) for s, n in self.pool.free_ranges()])
            self.assertTrue(all(x[1] <= y[0] for x, y in zip(spans, spans[1:])))
            self.assertEqual(sum(e - s for s, e in spans), 10)


    def _resize_pool(self, slots):
        """换一个不同大小的池子：注册名固定是 scratch，先关掉 setUp 建的那个。"""
        self.pool.close()
        pool = torch_ext.ScratchPool(slots * self.slot, pin_memory=False)
        self.addCleanup(pool.close)
        return pool

    @staticmethod
    def _free_runs(used):
        """影子位图 -> 空闲区间 [(start, length)]，升序。"""
        free = np.concatenate(([False], ~used, [False]))
        edges = np.flatnonzero(np.diff(free.astype(np.int8)))
        return list(zip(edges[::2].tolist(), (edges[1::2] - edges[::2]).tolist()))

    @classmethod
    def _expected_pages(cls, used, pages, slots_per_page):
        """按文档描述的算法算这批页该落在哪：从低地址切，每段切满整页。"""
        out = []
        for start, length in cls._free_runs(used):
            take = min(length // slots_per_page, pages - len(out))
            out.extend(start + j * slots_per_page for j in range(take))
            if len(out) == pages:
                return out
        return None

    def test_random_ops_match_model(self):
        """随机分配/释放序列，每一步都和影子位图对账。

        对账三件事：返回的页（连起点一起）、free_ranges()、available_count()。
        「相邻区间必须已合并」这条不变量由 free_ranges() 的逐项比较覆盖 —— 只查重叠和
        覆盖是不行的，两段相邻的 (0,2)(2,4) 照样满足不重叠。
        """
        import random

        rng = random.Random(1)
        slots = 1024
        pool = self._resize_pool(slots)
        used = np.zeros(slots, dtype=bool)
        live = []
        for _ in range(20000):
            if live and rng.random() < 0.55:
                allocation = live.pop(rng.randrange(len(live)))
                pool.release(allocation)
                for start in allocation.indices:
                    used[start : start + allocation.slots_per_page] = False
            else:
                pages = rng.randint(1, 4)
                slots_per_page = rng.choice((1, 2, 3, 40, 52))
                allocation = pool.allocate(pages, slots_per_page * self.slot)
                expected = self._expected_pages(used, pages, slots_per_page)
                if expected is None:
                    self.assertIsNone(allocation)
                else:
                    self.assertIsNotNone(allocation)
                    self.assertEqual(allocation.slots_per_page, slots_per_page)
                    self.assertEqual(list(allocation.indices), expected)
                    for start in expected:
                        used[start : start + slots_per_page] = True
                    live.append(allocation)
            self.assertEqual(pool.free_ranges(), self._free_runs(used))
            self.assertEqual(pool.available_count(), int((~used).sum()))

        for allocation in live:
            pool.release(allocation)
        self.assertEqual(pool.free_ranges(), [(0, slots)])

    def test_random_ops_large_pool(self):
        """65,536 槽的池子跑 2 万次操作：区间数上千时仍然一致。

        每 200 次操作做一次全量对账（O(槽数)），其余每一步只校验分配到的页确实是空闲的。
        """
        import random

        rng = random.Random(2)
        slots = 65536
        pool = self._resize_pool(slots)
        used = np.zeros(slots, dtype=bool)

        # 先铺碎片：8192 个单槽页，隔一个放掉一个 -> 4096 个单槽空闲区间。
        pages = [pool.allocate(1, self.slot) for _ in range(8192)]
        for a in pages:
            used[a.indices[0]] = True
        for a in pages[::2]:
            pool.release(a)
            used[a.indices[0]] = False
        live = pages[1::2]
        self.assertEqual(pool.free_ranges(), self._free_runs(used))

        max_ranges = 0
        for step in range(5000):
            if live and rng.random() < 0.5:
                allocation = live.pop(rng.randrange(len(live)))
                pool.release(allocation)
                for start in allocation.indices:
                    used[start : start + allocation.slots_per_page] = False
            else:
                pages = rng.randint(1, 8)
                slots_per_page = rng.choice((1, 3, 40, 52))
                allocation = pool.allocate(pages, slots_per_page * self.slot)
                if allocation is not None:
                    for start in allocation.indices:
                        self.assertFalse(used[start : start + allocation.slots_per_page].any())
                        used[start : start + allocation.slots_per_page] = True
                    live.append(allocation)
            if step % 100 == 0:
                ranges = pool.free_ranges()
                max_ranges = max(max_ranges, len(ranges))
                self.assertEqual(ranges, self._free_runs(used))
                self.assertEqual(pool.available_count(), int((~used).sum()))
        self.assertGreater(max_ranges, 2000)  # 确实跑到过很碎的状态

    def test_boundaries(self):
        """取整、超池、零页、正好占满、尾部余数不足一页。"""
        pool = self.pool  # setUp 建的 10 槽池子正好够用

        a = pool.allocate(1, self.slot + 1)  # 跨槽向上取整
        self.assertEqual((a.slots_per_page, list(a.indices)), (2, [0]))
        pool.release(a)

        self.assertIsNone(pool.allocate(1, 11 * self.slot))  # 一页比池子还大

        zero = pool.allocate(0, self.slot)  # 零页不占空间
        self.assertEqual(list(zero.indices), [])
        pool.release(zero)
        self.assertEqual(pool.available_count(), 10)

        b = [pool.allocate(1, 3 * self.slot) for _ in range(3)]  # 三次各一页，9 槽用完
        self.assertEqual([list(x.indices) for x in b], [[0], [3], [6]])
        self.assertIsNone(pool.allocate(1, 3 * self.slot))  # 剩 1 槽，装不下一页
        c = pool.allocate(1, self.slot)  # 但小页可以用
        self.assertEqual(list(c.indices), [9])
        for x in b + [c]:
            pool.release(x)

        full = pool.allocate(10, self.slot)  # 正好占满
        self.assertEqual(list(full.indices), list(range(10)))
        self.assertIsNone(pool.allocate(1, self.slot))
        pool.release(full)
        self.assertEqual(pool.free_ranges(), [(0, 10)])


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestKVFlowMixedPages(unittest.TestCase):
    """Layers of different page sizes share the scratch pool through put and get."""

    def test_roundtrip(self):
        import tempfile

        from iaxl.envs import envs
        from iaxl.kvflow.flow import KVFlow

        num_blocks = 16
        # 20,000 B pages (2 slots, not slot-aligned) and 2,048 B pages (1 slot, mostly empty).
        caches = {
            "big": torch.randn(num_blocks, 10000, dtype=torch.bfloat16, device="cuda"),
            "small": torch.randn(num_blocks, 1024, dtype=torch.bfloat16, device="cuda"),
        }
        expected = {k: v.clone() for k, v in caches.items()}
        with tempfile.TemporaryDirectory() as d:
            saved = envs.IAXL_CACHE_DIR
            envs.IAXL_CACHE_DIR = d
            try:
                flow = KVFlow("mixed", cache_size_gb=1, kv_caches=caches, block_dim=0)
            finally:
                envs.IAXL_CACHE_DIR = saved
            try:
                chunks = [1, 3, 4, 9]
                labels = [f"c{i}" for i in chunks]
                flow.put_wait(flow.put("req", list(caches), chunks, labels))
                for t in caches.values():
                    t.zero_()
                flow.get_wait(flow.get("req", list(caches), chunks, labels))
                torch.cuda.synchronize()
                for k, t in caches.items():
                    self.assertTrue(torch.equal(t[chunks], expected[k][chunks]), k)
                    others = [i for i in range(num_blocks) if i not in chunks]
                    self.assertEqual(t[others].count_nonzero().item(), 0, k)
            finally:
                flow.close()

    def test_packed_block_outermost_views(self):
        """Layers viewed out of one block-outermost buffer: block stride > page, views
        sharing a base, and padding between pages that transfers must not touch."""
        import tempfile

        from iaxl.envs import envs
        from iaxl.kvflow.flow import KVFlow

        num_blocks, block = 16, 32768  # bytes per block, holding both pages plus padding
        raw = torch.randint(0, 255, (num_blocks * block,), dtype=torch.uint8, device="cuda")
        expected = raw.clone()
        caches = {  # 20,000 B at offset 0 (same base as the buffer), 8,192 B at offset 20,000
            "a": raw.as_strided((num_blocks, 20000), (block, 1), 0),
            "b": raw.as_strided((num_blocks, 8192), (block, 1), 20000),
        }
        with tempfile.TemporaryDirectory() as d:
            saved = envs.IAXL_CACHE_DIR
            envs.IAXL_CACHE_DIR = d
            try:
                flow = KVFlow("packed", cache_size_gb=1, kv_caches=caches, block_dim=0)
            finally:
                envs.IAXL_CACHE_DIR = saved
            try:
                chunks = [1, 2, 7]
                labels = [f"c{i}" for i in chunks]
                flow.put_wait(flow.put("req", list(caches), chunks, labels))
                for t in caches.values():
                    t[chunks] = 0
                flow.get_wait(flow.get("req", list(caches), chunks, labels))
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(raw, expected))  # pages restored, padding untouched
            finally:
                flow.close()


if __name__ == "__main__":
    unittest.main()
