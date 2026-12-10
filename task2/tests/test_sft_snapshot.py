import json
import tempfile
import unittest
from pathlib import Path

from poetry_rl.sft_snapshot import read_snapshot, write_snapshot


class FinalSnapshotTest(unittest.TestCase):
    def test_only_complete_final_weights_are_published(self):
        class Adapter:
            def save_pretrained(self, directory, safe_serialization=True):
                (Path(directory) / "adapter_config.json").write_text("{}")
                (Path(directory) / "adapter_model.safetensors").write_bytes(b"weights")

        class Interrupted(Adapter):
            def save_pretrained(self, directory, safe_serialization=True):
                super().save_pretrained(directory, safe_serialization)
                raise OSError("interrupted")

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            manifest = run / "manifest.json"
            manifest.write_text(json.dumps({"config": {"max_steps": 600}}))
            receipt = {"initial_adapter_digest": "a", "final_adapter_digest": "b"}
            with self.assertRaises(ValueError):
                write_snapshot(run, Adapter(), 599, receipt)
            with self.assertRaises(OSError):
                write_snapshot(run, Interrupted(), 600, receipt)
            self.assertIsNone(read_snapshot(run))
            write_snapshot(run, Adapter(), 600, receipt)
            self.assertEqual(read_snapshot(run), receipt)
            with self.assertRaises(FileExistsError):
                write_snapshot(run, Adapter(), 600, receipt)
            original = manifest.read_bytes()
            manifest.write_text('{"config":{"max_steps":650}}')
            with self.assertRaisesRegex(ValueError, "different training run"):
                read_snapshot(run)
            manifest.write_bytes(original)
            (run / "final-snapshot" / "adapter_model.safetensors").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_snapshot(run)
