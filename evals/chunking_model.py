"""Local-only E5 tokenization and embeddings for NTI chunking experiments."""

import hashlib
import os
from pathlib import Path


class E5:
    name = "Xenova/multilingual-e5-small"
    limit = 512
    batch_size = 24

    def __init__(self, directory: Path):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        model = directory / "model_quantized.onnx"
        with model.open("rb") as source:
            self.model_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(6, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(model), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.cache = {}

    def offsets(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).offsets

    def count(self, text):
        return len(self.tokenizer.encode(text).ids)

    def embed(self, texts, role="passage"):
        np = self.np
        batch_size = self.batch_size
        keys = [(self.model_sha256, role, hashlib.sha256(t.encode("utf8")).digest()) for t in texts]
        pending = {
            key: role + ": " + text
            for key, text in zip(keys, texts) if key not in self.cache
        }
        encodings = self.tokenizer.encode_batch(list(pending.values()))
        encoded = sorted(zip(pending, encodings), key=lambda pair: len(pair[1].ids))
        if encoded and len(encoded[-1][1].ids) > self.limit:
            raise ValueError("E5 input exceeds 512 tokens; no truncation applied")
        padding = self.tokenizer.token_to_id("<pad>")
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start:start + batch_size]
            width = len(batch[-1][1].ids)
            shape = (len(batch), width)
            ids = np.full(shape, padding, dtype=np.int64)
            mask = np.zeros(shape, dtype=np.int64)
            for index, (_, item) in enumerate(batch):
                ids[index, :len(item.ids)] = item.ids
                mask[index, :len(item.ids)] = 1
            available = {"input_ids": ids, "attention_mask": mask,
                         "token_type_ids": np.zeros(shape, dtype=np.int64)}
            hidden = self.session.run(None, {k: available[k] for k in self.inputs})[0]
            if hidden.ndim != 3:
                raise ValueError("Expected E5 token embeddings for mean pooling")
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            for (key, _), vector in zip(batch, pooled):
                self.cache[key] = vector.astype(np.float32)
        return np.stack([self.cache[key] for key in keys])
