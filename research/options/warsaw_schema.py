"""Read the first six sessions' numeric HDF5 metadata, never unpickle payloads."""
import sys
from pathlib import Path
from warsaw_sample import ROOT

sys.path.insert(0, str(ROOT / 'deps'))
import h5py

def inspect(path):
    with h5py.File(path, 'r') as data:
        sessions = sorted(k for k in data if k.startswith('d') and k[1:].isdigit())
        print(path.name, len(sessions), sessions[:6],sessions[-1])
        for key in sessions[:6]:
            group = data[key]
            if key == sessions[0]:
                for name in group:
                    item = group[name]
                    if isinstance(item, h5py.Dataset):
                        print(name, item.shape, item.dtype)
                        if name.endswith('_items') or name == 'axis0':
                            print(item[:])
            if 'axis1' in group:
                print(key, len(group['axis1']))
            elif 'table' in group:
                print(key, len(group['table']))

if __name__=='__main__':
    for file in sorted(ROOT.glob('PEKAO*.h5')):
        inspect(file)
