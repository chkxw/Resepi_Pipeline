#!/usr/bin/env python3
"""Patch Sophus a621ff for GCC 9+: fix complex::real()/imag() lvalue assignment."""
import re
import sys
from pathlib import Path

sophus_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")

# Patch all .cpp and .h files in sophus/ (not test files)
for path in sorted(list(sophus_dir.glob("sophus/*.cpp")) + list(sophus_dir.glob("sophus/*.h"))):
    if "test_" in path.name:
        continue
    text = path.read_text()
    if ".real() =" not in text and ".imag() =" not in text:
        continue

    original = text
    # Fix: var.real() = val; -> var = std::complex<double>(val, var.imag());
    text = re.sub(
        r'(\w+)\.real\(\)\s*=\s*([^;]+);',
        lambda m: f'{m.group(1)} = std::complex<double>({m.group(2)}, {m.group(1)}.imag());',
        text
    )
    # Fix: var.imag() = val; -> var = std::complex<double>(var.real(), val);
    text = re.sub(
        r'(\w+)\.imag\(\)\s*=\s*([^;]+);',
        lambda m: f'{m.group(1)} = std::complex<double>({m.group(1)}.real(), {m.group(2)});',
        text
    )

    if text != original:
        path.write_text(text)
        print(f"  Patched: {path.name}")

# Remove test targets from CMakeLists.txt to avoid compiling broken test files
cmake = sophus_dir / "CMakeLists.txt"
if cmake.exists():
    lines = cmake.read_text().splitlines()
    filtered = [l for l in lines if "test_" not in l.lower() and "ADD_TEST" not in l]
    cmake.write_text("\n".join(filtered) + "\n")
    print(f"  Removed test targets from CMakeLists.txt")

print("Sophus patch complete.")
