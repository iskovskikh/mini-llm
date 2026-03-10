import json
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


class BaseTokenizer(ABC):

    @abstractmethod
    def encode(self, text: str) -> list[int]:...

    @abstractmethod
    def decode(self, ids: list[int]) -> str: ...



@dataclass(kw_only=True)
class BytePairEncodingTokenizer(BaseTokenizer):

    vocab:dict[str, int] = field(default_factory=dict)
    merges: list[tuple[str, str]] = field(default_factory=list)
    token_to_id:dict[str, int] = field(default_factory=dict)
    id_to_token:dict[int, str] = field(default_factory=dict)

    special_tokens: dict[str, int] = field(default_factory= lambda :{
        "<bos>": 256,
        "<eos>": 257,
        "<pad>": 258,
        "<unk>": 259
    })

    def __post_init__(self):
        self._init_vocab()

    def _init_vocab(self):

        for index in range(256):
            token = bytes([index]).decode('latin-1')
            self.vocab[token] = index

        for token, idx in self.special_tokens.items():
            self.vocab[token] = idx

    def _text_to_token(self, text: str) -> list[str]:
        b: bytes = text.encode('utf-8')
        tokens: list[str] = [bytes([item]).decode('latin-1') for item in b]
        return tokens

    def get_pairs(self, tokens: list[str]) -> dict[tuple[str, str], int]:

        result = defaultdict(int)
        for i in range(len(tokens) - 1):
            result[(tokens[i], tokens[i+1])] += 1

        return result

    def merge(self, tokens: list[str], pair: tuple[str, str]):
        new_tokens: list[str] = []
        i: int = 0

        while i < len(tokens):
            if (
                i < len(tokens) - 1
                and tokens[i] == pair[0]
                and tokens[i + 1] == pair[1]
            ):
                new_tokens.append(tokens[i] + tokens[i+1])
                i += 2
            else:
                new_tokens.append(tokens[i])
                i+=1

        return new_tokens

    def train(self, text: str, vocab_size: int = 32_000):

        self._init_vocab()

        tokens = self._text_to_token(text)

        while len(self.vocab) < vocab_size:
            pairs = self.get_pairs(tokens)

            if not pairs:
                break

            best_pair : tuple[str, str] = max(pairs, key=pairs.get)

            tokens = self.merge(tokens, best_pair)

            new_token = best_pair[0] + best_pair[1]

            self.merges.append(best_pair)

            self.vocab[new_token] = len(self.vocab)

            print(f"merge {best_pair} -> {new_token}")

    def build_mappings(self):
        self.token_to_id = self.vocab
        self.id_to_token = {v: k for k, v in self.vocab.items()}


    def encode(self, text: str) -> list[int]:
        tokens = self._text_to_token(text)

        for pair in self.merges:
            i = 0

            while i < len(tokens) -1 :
                if tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                    tokens[i:i+1] = [tokens[i] + tokens[i+1]]
                else:i += 1

        ids = []

        for token in tokens:
            ids.append(self.token_to_id.get(token, self.special_tokens['<unk>']))

        return ids

    def decode(self, ids: list[int]) -> str:

        tokens = [self.id_to_token[item] for item in ids]

        text = ''.join(tokens)

        return text.encode('latin-1').decode('utf-8', errors='ignore')



    def save(self, path: Path):

        data = {
            "vocab": self.vocab,
            "merges": self.merges
        }

        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path):

        with open(path) as f:
            data = json.load(f)

        self.vocab = data["vocab"]
        self.merges = [tuple(x) for x in data["merges"]]

        self.build_mappings()
