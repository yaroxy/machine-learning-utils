# sort_requirements_advanced.py
"""
Advanced requirements.txt sorting script:
- Deduplicate packages
- Preserve comments
- Sort alphabetically
- Can overwrite the original file or generate a new file
"""

import argparse

def sort_requirements(input_file, output_file=None):
    with open(input_file, "r") as f:
        lines = f.readlines()

    # Separate comments/empty lines from packages
    comments = [line for line in lines if line.strip().startswith("#") or not line.strip()]
    packages = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]

    # Deduplicate
    packages = list(set(packages))

    # Sort alphabetically (case-insensitive)
    packages_sorted = sorted(packages, key=lambda x: x.lower())

    # Merge, comments are kept at the end (can be modified to preserve original position)
    final_list = packages_sorted + comments

    output_file = output_file or input_file
    with open(output_file, "w") as f:
        for line in final_list:
            f.write(line.rstrip() + "\n")

    print(f"{output_file} has been generated, deduplicated and sorted alphabetically.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sort and deduplicate a requirements.txt file")
    parser.add_argument("input_file", type=str, help="Input requirements.txt file")
    parser.add_argument("--output_file", type=str, help="Output file name (default: overwrite input)")
    args = parser.parse_args()

    sort_requirements(args.input_file, args.output_file)
