"""Export CLRS-30 Bellman-Ford using the upstream dataset recipe (optional dm-clrs environment)."""
import argparse
from pathlib import Path

import numpy as np


def save_split(output, weights, source, parent, hints, lengths):
    """Use batch-major tensors; CLRS provides time-major hints including time zero."""
    np.savez_compressed(output, weights=np.asarray(weights, dtype=np.float32),
                        source=np.argmax(source, axis=-1).astype(np.int16),
                        parent=np.asarray(parent, dtype=np.int16),
                        pi=np.asarray(hints["pi_h"]).swapaxes(0, 1).astype(np.int16),
                        d=np.asarray(hints["d"]).swapaxes(0, 1).astype(np.float32),
                        reached=np.asarray(hints["msk"]).swapaxes(0, 1).astype(bool),
                        lengths=np.asarray(lengths, dtype=np.int16))


def main():
    import clrs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    path.mkdir(parents=True, exist_ok=True)
    for split, settings in clrs.CLRS30.items():
        sampler, _ = clrs.build_sampler("bellman_ford", **settings)
        samples = sampler.next()
        inputs = {field.name: field.data for field in samples.features.inputs}
        hints = {field.name: field.data for field in samples.features.hints}
        save_split(path / f"{split}.npz", inputs["A"], inputs["s"], samples.outputs[0].data,
                   hints, samples.features.lengths)


if __name__ == "__main__":
    main()
