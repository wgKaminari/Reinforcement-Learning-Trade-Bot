"""
Run this script ONCE to create the full project structure.
Usage: python setup_project.py
"""

import os

DIRS = [
    "config",
    "data",
    "environment",
    "agents",
    "training",
    "execution",
    "monitoring",
    "models/checkpoints",
    "models/final",
    "logs",
    "tests",
    "scripts",
    "notebooks",
]

FILES = {
    "config/__init__.py": "",
    "data/__init__.py": "",
    "environment/__init__.py": "",
    "agents/__init__.py": "",
    "training/__init__.py": "",
    "execution/__init__.py": "",
    "monitoring/__init__.py": "",
    "tests/__init__.py": "",
    "scripts/__init__.py": "",
}

def create_structure():
    base = os.path.dirname(os.path.abspath(__file__))
    print(f"📁 Creating project structure in: {base}\n")

    for d in DIRS:
        path = os.path.join(base, d)
        os.makedirs(path, exist_ok=True)
        print(f"  ✅ {d}/")

    for f, content in FILES.items():
        path = os.path.join(base, f)
        if not os.path.exists(path):
            with open(path, "w") as fp:
                fp.write(content)
            print(f"  📄 {f}")

    print("\n✅ Project structure created successfully!")
    print("👉 Next step: pip install -r requirements.txt")

if __name__ == "__main__":
    create_structure()