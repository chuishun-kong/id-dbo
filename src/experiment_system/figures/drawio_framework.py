"""Render the original editable Fig. 3 layout with current reporting metadata."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET


def populate_framework(report: dict, template: Path) -> ET.ElementTree:
    arch, weights = report["architecture"], report["loss_weights"]
    if (arch["n_input"], arch["n_owt"], arch["hidden_dims"], arch["use_owt"],
            arch["fix_S"], arch["fix_eta"]) != (7, 6, [64, 64], True, None, None):
        raise ValueError("Current architecture changed; revise the Fig. 3 topology")
    if not weights["use_physics_decoder"] or not weights["use_owt_conditioning"]:
        raise ValueError("Fig. 3 requires both closure and soft optical-type conditioning")
    tree = ET.parse(template)
    cells = {cell.get("id"): cell for cell in tree.findall(".//mxCell")}
    cells["120"].set("value", r'<b>Input</b><br>\(R_{\mathrm{rs}}\)<br>'
        f'{arch["n_input"]} raw bands')
    cells["soft_branch"].set("value", '<b>Soft optical-type branch</b><br>'
        f'{arch["n_input"]} → 64 → {arch["n_owt"]}<br>'
        r'ReLU → softmax: \(p_k(R_{\mathrm{rs}})\)')
    spec_weight = r'10^{-3}' if weights["lambda_spec"] == 0.001 else f'{weights["lambda_spec"]:g}'
    cells["144"].set("value", r'\(\mathcal L_{\mathrm{rec}}=\mathcal L_{\mathrm{data}}+'
        + spec_weight + r'\mathcal L_{\mathrm{spec}}+'
        + f'{weights["lambda_prior"]:g}' + r'\mathcal L_{\mathrm{prior}}+'
        + f'{weights["lambda_map"]:g}' + r'\mathcal L_{\mathrm{shrink}}\)<br>'
        'Backpropagation updates both branches and the SIOP parameters')
    return tree


def render_framework(inputs, output_path, style, spec):
    import fitz

    output_path = Path(output_path)
    tree = populate_framework(json.loads(Path(inputs[0]).read_text(encoding="utf-8")), Path(inputs[1]))
    binary = os.environ.get("DRAWIO_BIN") or shutil.which("drawio") or shutil.which("draw.io")
    if not binary:
        raise RuntimeError("Fig. 3 needs draw.io Desktop on PATH, or DRAWIO_BIN set to its executable")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fig03_", dir=output_path.parent) as work:
        work = Path(work)
        editable = work / "framework.drawio"
        tree.write(editable, encoding="utf-8", xml_declaration=True)
        for fmt in ("png", "pdf"):
            destination = work / f"framework.{fmt}"
            flags = ["--width", str(round(7.2 * style.get("dpi", 300)))] if fmt == "png" else ["--crop"]
            subprocess.run([binary, "--export", "--format", fmt, *flags,
                            "--output", str(destination.resolve()), str(editable.resolve())],
                           check=True, capture_output=True, timeout=60,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if not destination.is_file():
                raise RuntimeError(f"draw.io did not create {destination}")
        # Retain the existing manuscript figure box, so page/line references do not move.
        with fitz.open(work / "framework.pdf") as source, fitz.open() as pdf:
            page = pdf.new_page(width=516, height=386.4)
            page.show_pdf_page(page.rect, source, 0)
            pdf.embfile_add("fig_03_current_model_framework.drawio", editable.read_bytes())
            pdf.save(output_path.with_suffix(".pdf"), garbage=4, deflate=True)
        shutil.copyfile(work / "framework.png", output_path.with_suffix(".png"))
