"""Distribute limb roll over the existing 150-bone game's corrective joints."""
import numpy as np

# Base, distal joint, full correction. The ...1 node gets half correction.
SEGMENTS = (('UpperArm','Forearm','UpArmTwist'),
            ('Forearm','Hand','ForeArmTwist'),
            ('Thigh','Calf','ThighTwist'),
            ('Calf','Foot','CalfTwist'))
HELPERS = tuple(side+name+suffix for side in ('L_', 'R_')
                for _,_,name in SEGMENTS for suffix in ('','1'))


def align(target):
    """Place each leaf pivot on its fitted limb axis, retaining axial distance."""
    by_name = {n['name']:i for i,n in enumerate(target)}
    parents = {n['parent'] for n in target}
    for side in ('L_', 'R_'):
        for base,child,full in SEGMENTS:
            parent = by_name[side+base]
            end = target[by_name[side+child]]
            assert end['parent'] == parent
            axis = np.asarray(end['translation'], float)
            for suffix in ('','1'):
                i = by_name[side+full+suffix]
                h = target[i]
                assert i not in parents and h['parent'] == parent
                t = np.dot(h['translation'],axis) / np.dot(axis,axis)
                assert 0. < t < 1.
                h['translation'] = (axis*t).tolist()
    return target


def apply(part, atlas, pos, weights, order, world):
    """Transfer roll only inside the original limb's weight budget."""
    if (part,atlas) not in (('hd','Cloth'),('bd','Down'),('bd','StockingFoot'),('lg','Shoes')):
        return weights
    out = weights.copy()
    # Keep a soft boundary where sleeve ribbons attach to the rigid section.
    physical = [i for i,n in enumerate(order[:weights.shape[1]]) if n.startswith('Lily_')]
    free = np.any(weights[:,physical] > 0,axis=1)
    budget = 4 - np.count_nonzero(weights,axis=1)
    for k,(base,child,full) in enumerate(SEGMENTS):
        if part == 'hd' and k >= 2:
            continue  # skirt has its own bindings
        if part == 'lg' and k < 2:
            continue  # boots only touch lower-leg/ankle joints
        if atlas == 'StockingFoot' and k < 3:
            continue  # stocking feet only touch calf/ankle/toe
        for side in ('L_', 'R_'):
            ix,half,all_ = (order.index(side+n) for n in (base,full+'1',full))
            assert max(ix,half,all_) < min(256,out.shape[1])
            ids = np.flatnonzero(weights[:,ix]>0)
            if not len(ids):
                continue
            start = world[side+base][:3,3]
            axis = world[side+child][:3,3]-start
            span = (pos[ids]-start)@axis / np.dot(axis,axis)
            # Full correction sits at the shoulder / hip, and at the
            # wrist / ankle. The half-angle helper fills out each middle.
            t = np.clip(1-span if k%2==0 else span,0.,1.)
            gain = (0.88,0.88,0.92,0.60)[k]
            if k==3:
                # The ankle turns inside a high boot. Keep the section above
                # the bow on the calf and begin winding into the foot below it.
                t = np.clip((span-.74)/.25,0,1)
            if part == 'hd':
                from scipy.spatial import cKDTree
                anchors = free[ids] | (budget[ids]<=0)
                if np.any(anchors):
                    d = cKDTree(pos[ids[anchors]]).query(pos[ids])[0]
                    x = np.clip(d / .085,0,1)
                    t *= x*x*(3-2*x)
                gain = (.42,.25)[k]
            r = 2*gain*t
            w = weights[ids,ix]
            # When another body influence fills the last FLVER slot, keep
            # the nearest roll knot. Never drop a digit or cloth weight.
            tight = budget[ids]<=0
            if k==2:
                other = order.index(('R_' if side=='L_' else 'L_')+base)
                tight |= (budget[ids]==1) & (weights[ids,other]>w)
            r[tight] = np.rint(r[tight])
            # Split the original integer byte contribution into exactly two
            # adjacent knots. No rounding changes the other bone influences.
            whole = np.rint(w*255)
            if not np.allclose(whole,w*255,atol=2e-5):
                raise ValueError('Apply limb roll after original byte quantization')
            lo = np.rint(whole*np.maximum(0,1-r))
            hi = np.rint(whole*np.maximum(0,r-1))
            out[ids,ix] = lo/255
            out[ids,half] = (whole-lo-hi)/255
            out[ids,all_] = hi/255
            budget[ids] -= (r>0) & (r!=1) & (r<2)
    assert (np.count_nonzero(out,axis=1)<=4).all()
    assert np.allclose(out.sum(1),weights.sum(1),atol=1e-6)
    return out

