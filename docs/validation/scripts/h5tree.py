import h5py, sys, numpy as np
def show(f):
    print("==", f)
    with h5py.File(f,'r') as h:
        for k,v in h.attrs.items():
            s=repr(v); print(" attr",k, s[:300])
        def vis(n,o):
            if isinstance(o,h5py.Dataset): print("  ",n,o.shape,o.dtype)
            else:
                print("  G",n, {k:(repr(v)[:120]) for k,v in o.attrs.items()})
        h.visititems(vis)
for f in sys.argv[1:]: show(f)
