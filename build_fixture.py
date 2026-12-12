"""Re-export the shared VM fixture from the supplied, unmodified GA ZIP."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import zipfile

EXPECTED = "285caf2693a469748fb93dcddd0d28bf8c54a28fc0db361176799931581158d0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise ValueError(f"Unrecognized GA archive: {digest}")
    with zipfile.ZipFile(args.archive) as z:
        source = z.read("GA/createproblem.m").decode("ascii")

    def matrix(name, rows, cols):
        match = re.search(name + r"\s*=\s*\[([^]]+)\]", source)
        if not match:
            raise ValueError(f"Missing matrix {name}")
        values = [int(x) for x in re.findall(r"\d+", match[1])]
        if len(values) != rows * cols:
            raise ValueError(f"Wrong size for {name}: {len(values)}")
        return [values[i : i + cols] for i in range(0, len(values), cols)]

    args.out.mkdir(parents=True, exist_ok=True)
    processing = matrix("processtime", 60, 6)
    setup = []
    for vm in range(1, 7):
        setup.extend(matrix(rf"setuptime\(:,:,\s*{vm}\)", 60, 60))
    for filename, rows in [("processing_ms.csv", processing), ("setup_ms.csv", setup)]:
        with (args.out / filename).open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    main()
