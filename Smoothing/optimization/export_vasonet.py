"""Export a VASONet PyTorch checkpoint (.pt) to a flat float64 binary (.bin) for C++ inference."""
from pathlib import Path
import struct
import sys

import numpy as np
import torch

SMOOTHING_DIR = Path(__file__).resolve().parents[1]
if str(SMOOTHING_DIR) not in sys.path:
    sys.path.insert(0, str(SMOOTHING_DIR))

from model import VASONet

MAGIC = b"VASONET1"
MAX_VALENCE = 9


def export_checkpoint(pt_path: Path, bin_path: Path) -> None:
    weights = torch.load(pt_path, map_location="cpu", weights_only=True)
    coord_width = int(weights["geo_mlp.0.weight"].shape[1])
    model = VASONet(coord_width).double().eval()
    model.load_state_dict(weights)

    with torch.inference_mode():
        valences = torch.arange(MAX_VALENCE + 1, dtype=torch.float64).unsqueeze(1)
        topo_lut = model.topo_mlp(valences).cpu().numpy().astype(np.float64, copy=False)

    arrays = [
        model.geo_mlp[0].weight.detach().cpu().numpy().astype(np.float64, copy=False),
        model.geo_mlp[0].bias.detach().cpu().numpy().astype(np.float64, copy=False),
        topo_lut,
        model.decoder[0].weight.detach().cpu().numpy().astype(np.float64, copy=False),
        model.decoder[0].bias.detach().cpu().numpy().astype(np.float64, copy=False),
        model.decoder[3].weight.detach().cpu().numpy().astype(np.float64, copy=False),
        model.decoder[3].bias.detach().cpu().numpy().astype(np.float64, copy=False),
        model.decoder[6].weight.detach().cpu().numpy().astype(np.float64, copy=False),
        model.decoder[6].bias.detach().cpu().numpy().astype(np.float64, copy=False),
        model.decoder[9].weight.detach().cpu().numpy().astype(np.float64, copy=False),
        model.decoder[9].bias.detach().cpu().numpy().astype(np.float64, copy=False),
    ]

    geo_out = int(arrays[0].shape[0])
    topo_out = int(topo_lut.shape[1])
    dec_hidden = int(arrays[3].shape[0])

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    with bin_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<5i", coord_width, geo_out, topo_out, dec_hidden, MAX_VALENCE))
        for arr in arrays:
            f.write(np.ascontiguousarray(arr, dtype=np.float64).tobytes())

    print(
        f"Exported {pt_path} -> {bin_path} "
        f"(coord_width={coord_width}, geo_out={geo_out}, topo_out={topo_out}, "
        f"dec_hidden={dec_hidden}, max_valence={MAX_VALENCE}, bytes={bin_path.stat().st_size})"
    )


if __name__ == "__main__":
    default_pt = SMOOTHING_DIR / "data" / "model" / "MLP_tri.pt"
    pt = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default_pt
    out = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else pt.with_suffix(".bin")
    export_checkpoint(pt, out)
