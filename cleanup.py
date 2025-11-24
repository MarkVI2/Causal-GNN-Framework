import os
import shutil

REMOVE_DIRS = [
    "soccomp/bin",
    "soccomp/lib",
    "soccomp/lib64",
    "soccomp/include",
    "soccomp/pyvenv.cfg",
]

def remove_dirs():
    for d in REMOVE_DIRS:
        if os.path.exists(d):
            if os.path.isdir(d):
                shutil.rmtree(d)
            else:
                os.remove(d)
            print(f"Removed {d}")

def remove_pycache(root="."):
    for dirpath, dirnames, filenames in os.walk(root):
        for dn in dirnames:
            if dn == "__pycache__":
                full = os.path.join(dirpath, dn)
                shutil.rmtree(full)
                print(f"Removed {full}")

def main():
    remove_dirs()
    remove_pycache()

if __name__ == "__main__":
    main()
