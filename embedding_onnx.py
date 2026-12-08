import os
import threading

import numpy as np

MODEL_REPO = "Xenova/multilingual-e5-small"
MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_FILE = "onnx/model_int8.onnx"

GLOSSARY = {'\u0b9a\u0bc6\u0bb5\u0bcd\u0bb5\u0bbe\u0baf\u0bcd': 'Mars', '\u0baa\u0bc2\u0bae\u0bbf': 'Earth', '\u0ba8\u0bbf\u0bb2\u0bbe': 'Moon', '\u0b88\u0bb0\u0bcd\u0baa\u0bcd\u0baa\u0bc1': 'gravity', '\u0bb5\u0bb3\u0bbf\u0bae\u0ba3\u0bcd\u0b9f\u0bb2\u0bae\u0bcd': 'atmosphere', '\u0bae\u0bc7\u0bb1\u0bcd\u0baa\u0bb0\u0baa\u0bcd\u0baa\u0bc1': 'surface', '\u0b9a\u0bbf\u0bb5\u0baa\u0bcd\u0baa\u0bbe': 'red', '\u0ba8\u0bbf\u0bb2\u0bb5\u0bc1': 'moons', '\u0b95\u0bbf\u0bb0\u0b95\u0bae\u0bcd': 'planet', '\u0b9a\u0bc1\u0bb1\u0bcd\u0bb1': 'orbit revolve', '\u0ba8\u0bbe\u0b9f\u0bcd\u0b95\u0bb3\u0bcd': 'days', '\u0b86\u0ba3\u0bcd\u0b9f\u0bc1': 'year', '\u0b92\u0baa\u0bcd\u0baa\u0bbf\u0b9f': 'relative comparison', '\u0bb5\u0bbf\u0b9a\u0bc8': 'force', '\u0ba8\u0bc8\u0b9f\u0bcd\u0bb0\u0b9c\u0ba9\u0bcd': 'nitrogen', '\u0bb5\u0bbe\u0baf\u0bc1': 'gas', '\u0ba4\u0bc2\u0b9a\u0bbf': 'dust'}


import unicodedata

GLOSSARY.update({
    "\u0bae\u0bc7\u0bb1\u0bcd\u0baa\u0bb0\u0baa\u0bcd\u0baa": "surface",
    "\u0b95\u0b9f\u0bb2\u0bcd": "ocean",
    "\u0b95\u0b9f\u0bb2": "ocean",
    "\u0b9a\u0ba4\u0bb5\u0bc0\u0ba4": "percentage",
    "\u0ba8\u0bbf\u0bb2\u0bbe": "Moon",
    "\u0b88\u0bb0\u0bcd\u0baa\u0bcd\u0baa": "gravity",
    "\u0bb5\u0bbf\u0b9a\u0bc8": "force",
    "\u0b92\u0baa\u0bcd\u0baa\u0bbf\u0b9f": "compared",
    "\u0baa\u0bc2\u0bae\u0bbf": "Earth",
})



import re

GLOSSARY.update({
    "\u0b9a\u0bc6\u0bb5\u0bcd\u0bb5\u0bbe\u0baf\u0bcd": "Mars",
    "\u0b9a\u0bc6\u0bb5\u0bcd\u0bb5\u0bbe\u0baf\u0bbf": "Mars",
    "\u0ba8\u0bbf\u0bb2\u0bb5\u0bc1": "moons",
    "\u0baa\u0bc6\u0baf\u0bb0\u0bcd": "name",
    "\u0b9a\u0bc6\u0baf\u0bb1\u0bcd\u0b95\u0bc8\u0b95\u0bcd\u0b95\u0bcb\u0bb3\u0bcd": "satellite",
})

ENGLISH_ALIASES = (
    (r"\bnatural satellites?\b", "moons"),
    (r"\bred planet\b", "Mars"),
    (r"\bmartian\b", "Mars"),
    (r"\blunar\b", "Moon"),
    (r"\betymology\b", "name origin"),
    (r"\bterrestrial\b", "Earth"),
)


def english_concepts(question):
    question = unicodedata.normalize("NFC", question)
    terms = []

    for tamil, english in GLOSSARY.items():
        tamil = unicodedata.normalize("NFC", tamil)

        if tamil in question:
            terms.extend(english.split())

    return " ".join(dict.fromkeys(terms))


def expand_query(question):
    concepts = english_concepts(question)
    aliases = []

    for pattern, expansion in ENGLISH_ALIASES:
        if re.search(pattern, question, re.IGNORECASE):
            aliases.extend(expansion.split())

    terms = list(dict.fromkeys(
        concepts.split() + aliases
    ))

    if not terms:
        return question

    return question + " " + " ".join(terms)


class ONNXEmbedding:
    cache_id = "xenova-e5-small-int8-" + MODEL_REVISION

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download

        offline = os.getenv("HF_HUB_OFFLINE", "0") == "1"

        def model_file(filename):
            return hf_hub_download(
                MODEL_REPO,
                filename,
                revision=MODEL_REVISION,
                local_files_only=offline,
            )

        self.tokenizer = Tokenizer.from_file(
            model_file("tokenizer.json")
        )

        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(
            pad_id=1,
            pad_token="<pad>",
        )

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(
            model_file(MODEL_FILE),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        self.lock = threading.Lock()

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        vectors = []

        with self.lock:
            for start in range(0, len(texts), 16):
                batch = self.tokenizer.encode_batch(
                    texts[start:start + 16]
                )

                mask = np.array(
                    [x.attention_mask for x in batch],
                    dtype=np.int64,
                )

                available = {
                    "input_ids": np.array(
                        [x.ids for x in batch],
                        dtype=np.int64,
                    ),
                    "attention_mask": mask,
                    "token_type_ids": np.array(
                        [x.type_ids for x in batch],
                        dtype=np.int64,
                    ),
                }

                inputs = {
                    x.name: available[x.name]
                    for x in self.session.get_inputs()
                }

                hidden = self.session.run(
                    ["last_hidden_state"],
                    inputs,
                )[0]

                weights = mask[..., None].astype(np.float32)

                pooled = (
                    (hidden * weights).sum(axis=1)
                    / np.maximum(weights.sum(axis=1), 1)
                )

                if normalize_embeddings:
                    pooled = pooled / np.maximum(
                        np.linalg.norm(
                            pooled,
                            axis=1,
                            keepdims=True,
                        ),
                        1e-12,
                    )

                vectors.append(pooled.astype(np.float32))

        return np.concatenate(vectors, axis=0)
