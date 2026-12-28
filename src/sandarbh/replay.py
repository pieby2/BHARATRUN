"""Replay original synthetic contexts only. Never substitute a response by question prefix."""
import hashlib
import json
from pathlib import Path

from .patram_client import _legacy_key
from .qa import generate_grounded_answer
from .schemas import RetrievedItem


class Recording:
    def __init__(self, directory):
        root = Path(directory)
        self.index = json.loads((root / "recorded_pages.json").read_text("utf8"))
        for path, expected in self.index["files"].items():
            data = Path(path).read_bytes()
            if path.endswith(".jsonl"):
                data = data.replace(b"\r\n", b"\n")
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Demo corpus changed. Use live inference or restore the bundled corpus.")
        self.records = [json.loads(line) for line in
                        (root / "patram_responses.jsonl").read_text("utf8").splitlines() if line.strip()]

    def answer(self, mode, query, page_map, cfg):
        for rec in self.records:
            if rec["tag"] != f"qa:{mode}:{query[:40]}" or rec["key"] not in self.index["pages"]:
                continue
            pages = [page_map[pid] for pid in self.index["pages"][rec["key"]]]
            hits = [RetrievedItem(p.page_id, p.doc_id, p.page_no, 0, chunk_type="recorded",
                                  image_path=p.image_path) for p in pages]

            class ExactResponse:
                def generate(self, prompt, image_paths=None, **kwargs):
                    if _legacy_key(prompt, image_paths or []) != rec["key"]:
                        raise LookupError
                    return rec["response"], 0.0

            visual = mode.startswith(("b3_", "b4_"))
            try:
                return generate_grounded_answer(query, hits, page_map, ExactResponse(), cfg,
                                                visual, visual, mode)
            except LookupError:
                continue
        raise LookupError("No exact recording for this question and variant.")
