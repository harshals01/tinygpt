"""Custom BPE Tokenizer wrapper built on Hugging Face `tokenizers`."""

from pathlib import Path
from typing import Iterable, List, Optional

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|unk|>"]


class BPETokenizer:
    """Byte-level BPE tokenizer for TinyGPT."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.eos_token = "<|endoftext|>"
        self.pad_token = "<|pad|>"
        self.unk_token = "<|unk|>"
        self.eos_id = self.tokenizer.token_to_id(self.eos_token)
        self.pad_id = self.tokenizer.token_to_id(self.pad_token)
        self.unk_id = self.tokenizer.token_to_id(self.unk_token)

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8000,
        special_tokens: Optional[List[str]] = None,
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        special_tokens = special_tokens or DEFAULT_SPECIAL_TOKENS
        tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=True,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return cls(tokenizer)

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        ids = self.tokenizer.encode(text).ids
        if add_eos and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls(Tokenizer.from_file(str(path)))
