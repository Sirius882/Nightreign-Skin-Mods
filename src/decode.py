"""Convert verified, read-back FLVER buffers to arrays and compare with export."""
from pathlib import Path
import struct
import numpy as np

def unpack(folder, geo=None):
    """When geo is absent, rehydrate arrays from an already verified installation."""
    folder=Path(folder)
    count=0
    for path in folder.glob("*.decoded"):
        parts=[]
        with path.open("rb") as file:
            def number(): return struct.unpack("<i",file.read(4))[0]
            start=0
            for _ in range(number()):
                name=file.read(file.read(1)[0]).decode("ascii")
                n,f=number(),number()
                data=np.fromfile(file,dtype=[("vectors","<f4",8),("bones","u1",4),("weights","u1",4)],count=n)
                tri=np.fromfile(file,"<i4",f*3).reshape(f,3)
                if (n<=0 or f<=0 or len(data)!=n or tri.min()<0 or tri.max()>=n
                        or not np.isfinite(data['vectors']).all()
                        or not (data['weights'].sum(1)==255).all()):
                    raise ValueError('Invalid vertex buffer '+str(path))
                if geo is not None:
                    with (Path(geo)/(name[5:-2]+".mesh")).open("rb") as src:
                        assert struct.unpack("<ii",src.read(8)) == (n,f)
                        expected=np.fromfile(src,"<f4",12*n).reshape(n,12)
                        assert np.array_equal(data["vectors"][:,:3],expected[:,:3])
                        assert np.max(abs(data["vectors"][:,3:6]-expected[:,3:6])) < .009
                        assert np.max(abs(data["vectors"][:,6:]-expected[:,6:8])) < .00025
                        for key in ("bones","weights"):
                            assert np.array_equal(data[key],np.fromfile(src,"u1",4*n).reshape(n,4))
                        assert np.array_equal(tri,np.fromfile(src,"<i4",3*f).reshape(f,3))
                parts.append((data,tri+start,np.full(f,name)))
                start+=n
            assert file.read()==b''
        data,tri,mat=[np.concatenate(values) for values in zip(*parts)]
        pos,norm,uv=np.split(data["vectors"],[3,6],axis=1)
        np.savez(path.with_suffix(".npz"),pos=pos,norm=norm,uv=uv,tri=tri,mat=mat,
                 bones=data['bones'],weights=data['weights'])
        count+=len(tri)
    print("Source comparison passed:" if geo is not None else "Decoded:",count,"triangles")
    return count

if __name__=="__main__":
    import sys
    unpack(*sys.argv[1:])

