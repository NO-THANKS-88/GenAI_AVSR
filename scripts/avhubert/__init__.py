# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch.utils.data as _torch_data

_N_LOADER_THREADS = int(os.environ.get("AVHUBERT_THREADED_LOADER", "0"))
if _N_LOADER_THREADS > 0 and not getattr(_torch_data.DataLoader, "_avhubert_patched", False):
    _ORIG_DATALOADER = _torch_data.DataLoader

    class _ThreadedDataLoader:
        """Lightweight thread-backed DataLoader that avoids multiprocessing /dev/shm IPC."""

        def __init__(self, dataset, batch_sampler, collate_fn, num_threads: int = 6):
            self.dataset = dataset
            self.batch_sampler = batch_sampler
            self.collate_fn = collate_fn
            self.num_threads = num_threads
            try:
                import cv2
                cv2.setNumThreads(1)
            except Exception:
                pass

        def __len__(self):
            return len(self.batch_sampler)

        def _load_batch(self, idxs):
            return self.collate_fn([self.dataset[i] for i in idxs])

        def __iter__(self):
            max_in_flight = max(2, self.num_threads * 2)
            ex = ThreadPoolExecutor(max_workers=self.num_threads)
            try:
                q = deque()
                sampler_iter = iter(self.batch_sampler)
                for _ in range(max_in_flight):
                    try:
                        idxs = next(sampler_iter)
                    except StopIteration:
                        break
                    q.append(ex.submit(self._load_batch, list(idxs)))
                while q:
                    fut = q.popleft()
                    try:
                        idxs = next(sampler_iter)
                        q.append(ex.submit(self._load_batch, list(idxs)))
                    except StopIteration:
                        pass
                    yield fut.result()
            finally:
                ex.shutdown(wait=True)

    def _patched_dataloader(dataset, *args, **kwargs):
        if (
            kwargs.get("num_workers", 0) == 0
            and kwargs.get("batch_sampler") is not None
            and kwargs.get("collate_fn") is not None
        ):
            return _ThreadedDataLoader(
                dataset,
                batch_sampler=kwargs["batch_sampler"],
                collate_fn=kwargs["collate_fn"],
                num_threads=_N_LOADER_THREADS,
            )
        return _ORIG_DATALOADER(dataset, *args, **kwargs)

    _patched_dataloader._avhubert_patched = True
    _torch_data.DataLoader = _patched_dataloader

from .hubert import *  # noqa
from .hubert_asr import *  # noqa
from .hubert_dataset import *
from .hubert_pretraining import *
from .hubert_criterion import *
