import sqlite3
import tempfile
import unittest
from pathlib import Path

from benchmarks.bench_decode import logical_bytes
from benchmarks.report import METRICS, compute_rows, timeline_rows


class HostTests(unittest.TestCase):
    def test_logical_bytes_counts_gqa_kv_once(self):
        self.assertEqual(logical_bytes(2, 17, 4, 1, 64), 10752)

    def test_ncu_wide_and_long_exports(self):
        first, second = (entry[0] for entry in METRICS[:2])
        exports = (
            f'==PROF== output\n"ID","Kernel Name","{first}","{second}"\n'
            f'"","","%","%"\n"0","_decode_split","50.5","n/a"\n',
            f'"ID","Kernel Name","Metric Name","Metric Value"\n'
            f'"0","_decode_split","{first}","50.5"\n',
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "compute.csv"
            for export in exports:
                path.write_text(export)
                self.assertEqual(compute_rows(path), {("0", "_decode_split", first): 50.5})

    def test_nsys_sqlite_events(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "systems.sqlite"
            with sqlite3.connect(path) as connection:
                connection.executescript("""
                    CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
                    CREATE TABLE StringIds (id INTEGER, value TEXT);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER);
                    INSERT INTO StringIds VALUES (1,'decode/triton'), (2,'_decode_merge');
                    INSERT INTO NVTX_EVENTS VALUES (100, 300, NULL, 1), (90, 350, 'other', NULL);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (150, 175, 2);
                """)
            self.assertEqual(timeline_rows(path),
                             ([(100, 300, "decode/triton")], [(150, 175, "_decode_merge")]))
