#!/usr/bin/env python3
"""Render watermarked stereo depth comparisons using a running SHARP server."""

import argparse
import mimetypes
import re
import shutil
import tempfile
import uuid
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


def request_sweep(image, server, depths):
    boundary = uuid.uuid4().hex
    suffix = image.suffix.lower()
    filename = "input" + (suffix if re.fullmatch(r"\.[a-z0-9]+", suffix) else "")
    mimetype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    depth_part = ""
    if depths:
        depth_part = (f'--{boundary}\r\nContent-Disposition: form-data; name="sweep_depths"\r\n\r\n'
                      + ",".join(depths) + "\r\n")
    header = depth_part + (
        f'--{boundary}\r\nContent-Disposition: form-data; name="output_mode"\r\n\r\n'
        f'stereo_sweep\r\n--{boundary}\r\n'
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f'Content-Type: {mimetype}\r\n\r\n'
    )
    payload = header.encode() + image.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return Request(server.rstrip("/") + "/api/predict", data=payload,
                   headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--depths", nargs="+",
                        help="Percentages separated by spaces or commas, e.g. 75 350.5 2000")
    parser.add_argument("--server", default="http://localhost:8080")
    parser.add_argument("--output", type=Path, help="New directory for the comparison PNGs")
    args = parser.parse_args()
    depths = [part.strip().removesuffix("%").strip()
              for value in args.depths or [] for part in value.split(",")]
    if any(not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", depth) for depth in depths):
        parser.error("--depths requires nonnegative percentages, such as 75 350.5 2000.")
    expected = set(map(Decimal, depths))
    output = args.output or (Path.home() / "Downloads" / "SharpExtracts" /
                             f"{args.photo.stem} - Stereo Depths")

    try:
        if output.exists():
            raise FileExistsError(f"{output} already exists. Choose a new directory with --output.")
        with tempfile.TemporaryFile() as received:
            with urlopen(request_sweep(args.photo, args.server, depths), timeout=600) as response:
                shutil.copyfileobj(response, received)
            received.seek(0)
            with ZipFile(received) as archive:
                names = archive.namelist()
                labels = [re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)% - Stereo\.png", name)
                          for name in names]
                if not labels or not all(labels):
                    raise ValueError("SHARP returned an invalid comparison archive.")
                actual = {Decimal(label[1]) for label in labels}
                if len(actual) != len(names):
                    raise ValueError("SHARP returned duplicate depth images.")
                if expected and actual != expected:
                    returned = ", ".join(label[1] + "%" for label in labels)
                    raise ValueError(f"SHARP returned {returned}. Rebuild and recreate sharp-dev "
                                     "if the server is still using fixed presets.")
                output.mkdir(parents=True)
                for name in names:
                    with archive.open(name) as source, (output / name).open("xb") as target:
                        shutil.copyfileobj(source, target)
    except HTTPError as error:
        parser.exit(1, f"SHARP returned HTTP {error.code}: {error.read().decode(errors='replace')}\n")
    except (OSError, URLError, ValueError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")

    print(f"Saved {len(names)} comparison images to {output}")


if __name__ == "__main__":
    main()
