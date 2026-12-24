"""splitframe: documentary multi-panel split-screen, before/after wipe & PiP compositor."""

from splitframe.exporter import export
from splitframe.models import DEFAULT_LABELS, LAYOUTS, SplitSpec
from splitframe.plates import plate_names, render_plate
from splitframe.renderer import render_frame
from splitframe.showcase import render_demo_gif, render_proof_sheet

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_LABELS",
    "LAYOUTS",
    "SplitSpec",
    "__version__",
    "export",
    "plate_names",
    "render_demo_gif",
    "render_frame",
    "render_plate",
    "render_proof_sheet",
]
