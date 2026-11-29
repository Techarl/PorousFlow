"""Exercise the registered Streamlit workspace with the local frozen artifacts."""

import argparse
import json
import sys

from smoke import ROOT
from streamlit.testing.v1 import AppTest


def check(live_export=False):
    sys.path.insert(0, str(ROOT / "scripts"))
    page = AppTest.from_file(
        str(ROOT / "scripts/workbench.py"), default_timeout=120
    ).run()
    page.sidebar.radio[0].set_value("Registered geometries").run()
    assert not page.exception and not page.error

    def select(label):
        return next(x for x in page.selectbox if x.label == label)

    modes = {}
    # Relative paths in the registry are resolved by the workflow regardless of caller cwd.
    for source in ("adam_pilot_dataset", "s4_smooth"):
        select("Dataset manifest").set_value(
            ROOT / f"data/metadata/{source}.json"
        ).run()
        select("Inference device").set_value("cpu").run()
        if live_export and source == "adam_pilot_dataset":
            page.button[0].click().run()
        assert not page.exception and not page.error, (page.exception, page.error)
        select("Field quantity").set_value("Lattice gauge pressure").run()
        next(
            c
            for c in page.checkbox
            if c.label == "Inspect negative encoded predictions"
        ).check().run()
        assert not page.exception and not page.error
        if source == "adam_pilot_dataset":
            parent = select("Parent material")
            parent.set_value(parent.options[1]).run()
            assert len(select("Geometry").options) == 8
            assert "raw_encoded_rmse" not in select("Order samples").options
        else:
            select("Order samples").set_value("raw_encoded_rmse").run()
            assert len(select("Geometry").options) == 100
        cb = next(c for c in page.checkbox if c.label == "Prepare HDF5 download")
        cb.check().run()
        downloads = [d.label for d in page.get("download_button")]
        assert len(downloads) >= 4 and not page.exception and not page.error
        assert len(page.metric) == 3
        modes[source] = {
            "geometry_choices": len(select("Geometry").options),
            "field_quantity": select("Field quantity").value,
            "available_downloads": downloads,
            "metrics": [m.label for m in page.metric],
        }
    return {"live_pilot_cpu_export": live_export, "views": modes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-export", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.live_export), indent=2))
