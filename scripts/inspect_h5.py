"""Quick H5 file structure inspection."""
import h5py
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"

def inspect_one(path: Path):
    print(f"\n{'='*60}")
    print(f"FILE: {path.name}")
    print(f"{'='*60}")
    try:
        with h5py.File(path, 'r') as f:
            print(f"  keys: {list(f.keys())}")
            print(f"  file attrs: {dict(f.attrs)}")
            for k in f.keys():
                obj = f[k]
                if hasattr(obj, 'shape'):
                    print(f"  [{k}]: shape={obj.shape}, dtype={obj.dtype}, chunks={obj.chunks}")
                else:
                    print(f"  [{k}/]: group with keys={list(obj.keys())}")
                    for sk in obj.keys():
                        sub = obj[sk]
                        print(f"    [{sk}]: shape={sub.shape}, dtype={sub.dtype}, chunks={sub.chunks}")
        print("  OK")
    except Exception as e:
        print(f"  ERROR: {e}")

if __name__ == "__main__":
    # Train files
    for region in ["boxi_0015", "boxi_0034", "boxi_0076", "roxi_0004", "roxi_0007"]:
        fpath = DATA / "2019" / "OPERA" / f"{region}.train.rates.crop.h5"
        if fpath.exists():
            inspect_one(fpath)

    # Static files
    for ftype in ["lat-long", "topo"]:
        for grid in ["OPERA", "HRIT"]:
            fpath = DATA / "static" / f"boxi_0015.{grid}.static.{ftype}.h5"
            if fpath.exists():
                inspect_one(fpath)
    
    print("\nDone!")
