"""List every command:   python -m robodog"""

import ast
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    print("Run any of these from the top folder of the repository:\n")
    for d in sorted(
        x
        for x in os.listdir(HERE)
        if os.path.isdir(os.path.join(HERE, x)) and not x.startswith("_")
    ):
        rows = []
        for f in sorted(glob.glob(os.path.join(HERE, d, "*.py"))):
            s = open(f, encoding="utf-8").read()
            if "__main__" in s or d == "tools":
                rows.append(
                    (
                        os.path.basename(f)[:-3],
                        (ast.get_docstring(ast.parse(s)) or "").split("\n")[0].split("   ")[0],
                    )
                )
        if rows:
            print(d)
            [print(f"  python -m robodog.{d}.{n:18s} {t}") for n, t in rows]
            print()
