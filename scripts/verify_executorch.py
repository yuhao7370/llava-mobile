"""Export and execute a tiny XNNPACK model without downloading model weights."""

import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / ".dev" / "verification"
    output.mkdir(parents=True, exist_ok=True)
    # The Windows native file loader fails on the workspace's non-ASCII path.
    artifact_root = Path(
        os.environ.get("LLAVA_ARTIFACTS", str(Path(tempfile.gettempdir()) / "llava-mobile-artifacts"))
    )
    artifact_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU()).eval()
    inputs = (torch.arange(8, dtype=torch.float32).reshape(2, 4),)
    with torch.inference_mode():
        reference = model(*inputs)
        exported = torch.export.export(model, inputs)
        edge = to_edge_transform_and_lower(
            exported, partitioner=[XnnpackPartitioner()]
        )
        program = edge.to_executorch()
        model_path = artifact_root / "xnnpack-smoke.pte"
        model_path.write_bytes(program.buffer)
        loaded = Runtime.get().load_program(str(model_path))
        actual = loaded.load_method("forward").execute(list(inputs))[0]
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
    result = {
        "status": "passed",
        "torch": torch.__version__,
        "executorch": importlib.metadata.version("executorch"),
        "backend": "XNNPACK",
        "output_shape": list(actual.shape),
        "max_absolute_error": (actual - reference).abs().max().item(),
        "pte_bytes": model_path.stat().st_size,
        "pte_path": str(model_path),
    }
    (output / "executorch-smoke.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
