"""Cross-check the independent ensemble and batch inference paths on stored predictions."""

import json

import h5py
import numpy as np
import pandas as pd

from s4_infer import read_json, sha
from s4_protocol import decode_density
from smoke import ROOT


def verify():
    report = ROOT / "reports"
    index = read_json(report / "sprint4_index.json")
    portable = report / "sprint4"
    folder = ROOT / index["ensemble_folder"]
    summary = read_json(portable / "summary.json")
    for name, checksum in summary["output_sha256"].items():
        if sha(folder / name) != checksum:
            raise ValueError(f"Changed ensemble output {name}")
    pilot = pd.read_parquet(portable / "pilot_predictions.parquet")
    assert len(pilot) == 96 and pilot.parent_id.nunique() == 2
    assert pilot.evaluation_status.eq("geometry_only").all()
    assert not any(k.endswith("_ae") or k.endswith("_ref") for k in pilot)
    stats = {}
    for family in ("standard", "compact"):
        table = pd.read_parquet(portable / (family + ".parquet"))
        assert len(table) == 400 and table.groupby("row").member.nunique().eq(4).all()
        maximum = 0.0
        with h5py.File(folder / (family + ".h5"), "r") as fields:
            members = [f"{family}-{s}" for s in (42, 43, 44)]
            for member in members:
                model = read_json(ROOT / "data/metadata/s4_models" / (member + ".json"))
                assert model["checkpoint_epoch"] == 50
                assert (
                    sha(ROOT / model["weights_path"])
                    == summary["weights_sha256"][member]
                )
                for source in ("s4_smooth", "adam_pilot_dataset"):
                    path = ROOT / index["exports"][source + "/" + member]
                    metadata = read_json(path / "summary.json")
                    for name, checksum in metadata["sha256"].items():
                        assert sha(path / name) == checksum, (member, source, name)
                    if source == "adam_pilot_dataset":
                        assert metadata["rows"] == 16 and not metadata["metrics"]
                        continue
                    scores = pd.read_parquet(path / "index.parquet").sort_values("row")
                    target = table[table.member == member].sort_values("row")
                    np.testing.assert_array_equal(scores.name, target.name)
                    np.testing.assert_allclose(
                        scores.raw_encoded_rmse**2, target.encoded_mse, rtol=1e-11
                    )
                    np.testing.assert_allclose(
                        scores.pressure_drop_lattice_ae, target.drop_ae, atol=2e-14
                    )
                    with h5py.File(path / "predictions.h5", "r") as independent:
                        for i in range(0, 100, 4):
                            error = abs(
                                fields[member][i : i + 4]
                                - independent["prediction"][i : i + 4, 0]
                            )
                            maximum = max(maximum, float(error.max()))
            assert maximum <= 1e-5, maximum
            ensemble = table[table.member == "ensemble"].set_index("row")
            for i in (0, 7, 59, 87):
                stack = np.stack([fields[m][i] for m in members]).astype("float64")
                density = decode_density(
                    stack, model["source_bounds"], model["target_transform_id"]
                )
                np.testing.assert_array_equal(
                    fields["encoded_mean"][i], stack.mean(0).astype("float32")
                )
                np.testing.assert_array_equal(
                    fields["mean_member_density"][i], density.mean(0)
                )
                np.testing.assert_array_equal(
                    fields["decoded_encoded_mean"][i],
                    decode_density(
                        stack.mean(0),
                        model["source_bounds"],
                        model["target_transform_id"],
                    ),
                )
                group = table[(table.row == i) & table.member.isin(members)]
                np.testing.assert_allclose(
                    group["drop"].std(ddof=0), ensemble.at[i, "drop_spread"]
                )
            stats[family] = {
                "checksummed_members": len(members),
                "official_rows": 100,
                "max_abs_encoded_member_difference_across_workflows": maximum,
            }
    return {
        "checksummed_dual_dataset_exports": 12,
        "pilot_geometry_member_rows": len(pilot),
        "pilot_sources": read_json(report / "adam_intake.json")["source_count"],
        "pilot_parent_count": pilot.parent_id.nunique(),
        "ensemble_order_rows_checked": [0, 7, 59, 87],
        "cohorts": stats,
    }


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result, indent=2))
