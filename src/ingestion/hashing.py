                                                       #Hashing Module#

import hashlib
import hmac
import re
import unicodedata

READ_BLOCK = 1024 * 1024  


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(READ_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text):
    
    return sha256_text(normalize_text(text))


def make_cv_id(file_hash, namespace=""):
    return "cv_" + sha256_text(f"{namespace}|{file_hash}")[:16]


def chunk_hash(cv_id, chunk_id, text):
    return sha256_text(f"{cv_id}|{chunk_id}|{text}")


def verify_chunk(chunk):
    meta = chunk.metadata
    expected = chunk_hash(meta["cv_id"], meta["chunk_id"], chunk.page_content)
    return hmac.compare_digest(expected, meta.get("chunk_hash") or "")


class HashRegistry:

    def __init__(self):
        self._by_file = {}
        self._by_text = {}

    def find(self, file_hash, content_hash=None):
        if file_hash in self._by_file:
            return self._by_file[file_hash], "same_file"
        if content_hash and content_hash in self._by_text:
            return self._by_text[content_hash], "same_text"
        return None

    def register(self, cv_id, file_hash, content_hash=None):
        self._by_file[file_hash] = cv_id
        if content_hash:
            self._by_text[content_hash] = cv_id