
import torch


class PreallocatedLayerCache:
    """Fixed-capacity key/value storage for one transformer layer."""

    def __init__(self, max_length):
        self.max_length = max_length
        self.keys = None
        self.values = None
        self.length = 0

    def append(self, keys, values, start_pos):
        end_pos = start_pos + keys.shape[2]
        if end_pos > self.max_length:
            raise ValueError(
                f"KV cache position {end_pos} exceeds its capacity of {self.max_length} tokens."
            )
        expected_shape = (
            keys.shape[0],
            keys.shape[1],
            self.max_length,
            keys.shape[3],
        )
        if self.keys is None:
            self.keys = torch.empty(expected_shape, dtype=keys.dtype, device=keys.device)
            self.values = torch.empty(expected_shape, dtype=values.dtype, device=values.device)
        elif self.keys.shape != expected_shape:
            raise ValueError("KV cache shape changed during generation")

        self.keys[:, :, start_pos:end_pos].copy_(keys)
        self.values[:, :, start_pos:end_pos].copy_(values)
        self.length = max(self.length, end_pos)
        return self.current()

    def current(self):
        if self.keys is None:
            return None
        return self.keys[:, :, :self.length], self.values[:, :, :self.length]

    def __iter__(self):
        current = self.current()
        if current is None:
            return iter(())
        return iter(current)
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

class KVCache:
    def __init__(self, n_layers):
        self.cache = [None] * n_layers

    def get(self, layer_idx):
        return self.cache[layer_idx]

    def update(self, layer_idx, value):
        self.cache[layer_idx] = value

    def get_all(self):
        return self.cache

    def reset(self):
        for i in range(len(self.cache)):
            self.cache[i] = None
