"""Do two trackers agree? Compares two files of "frame x y" lines, such as the output of the Python and the
C++ version, and prints the largest difference in pixels.

  uv run python p2-classic/same.py python.txt cpp.txt
"""
import sys


def read(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if len(parts) == 3 and parts[0].isdigit():
            rows[int(parts[0])] = None if parts[1] == "-" else (float(parts[1]), float(parts[2]))
    return rows


def largest_difference(a, b):
    """Largest distance along x or y between two runs; infinite when they disagree on where the object is seen."""
    if a.keys() != b.keys() or any((a[k] is None) != (b[k] is None) for k in a):
        return float("inf")
    return max((max(abs(a[k][0] - b[k][0]), abs(a[k][1] - b[k][1])) for k in a if a[k]), default=0.0)


def main(argv=None):
    first, second = (read(path) for path in (argv or sys.argv[1:])[:2])
    worst = largest_difference(first, second)
    print(f"{len(first)} and {len(second)} frames, largest difference {worst:.2f} px")
    if worst > 0.5:
        raise SystemExit("the two versions do not agree to half a pixel")
    print("the two versions agree")


if __name__ == "__main__":
    main()
