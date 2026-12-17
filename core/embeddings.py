import os, sys, platform


def detect_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if sys.platform == "darwin" and platform.machine() == "arm64" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class EmbeddingClient:
    def __init__(self, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        self.device = device or os.getenv("EMBED_DEVICE") or "cpu"
        if self.device == "auto":
            self.device = detect_device()
        kw = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
        self.model = SentenceTransformer(
            os.getenv("EMBED", "intfloat/multilingual-e5-small"),
            device=self.device, model_kwargs=kw)
        self.model.max_seq_length = 512

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(f"query: {text}", normalize_embeddings=True).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode([f"passage: {t}" for t in texts],
                                 normalize_embeddings=True, batch_size=32).tolist()
