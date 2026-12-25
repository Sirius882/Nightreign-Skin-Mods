"""Apply after skirt.attach and veil_cloth.attach. Keeps all Lily bones intact."""
import numpy as np


def _width_samples(chain):
    """Lateral sections fitted to Lily's exported AM weights, in millimetres.

    Use the two percent and ninety-eight percent projected vertex limits
    after removing the local tangent. Mirror the axis, keeping left/right
    half widths in this same local convention. Ignore the bare train tip.
    """
    train=chain['name'].startswith('Lily_Train_')
    if train:
        # The stitched root is held by the existing fixed waist guides.
        # Each following edge samples the already moving skirt surface.
        table=[(0,0,0),(.13,15,31),(.07,23,29),(.14,22,31),
               (.16,24,31),(.18,25,32),(.22,27,34),(.24,28,34),
               (.26,29,35),(.29,32,36),(.30,32,34),(0,0,0)]
    else:
        table=[(-.013,17,15),(0.,18,18),(-.060,19,23),(-.109,20,24),(-.118,20,24)]
    sign=1. if chain['name'].endswith(('_361','_399')) else -1.
    z=chain['overCloth']
    assert len(table)==len(chain['nodes'])
    axes,spans=[],[]
    for node,(slope,a,b) in zip(chain['nodes'],table):
        tangent=np.array(node['vector'])
        x=np.array([sign,0.,slope])
        x[1]=-(x@tangent)/tangent[1]
        axes.append((x/np.linalg.norm(x)).round(6).tolist() if a+b else [0.,0.,0.])
        spans.append([a*.001,b*.001])
    z.update(widthAxes=axes,halfWidths=spans,midSample=True,pushVel=0.,
             depth=.158 if train else .144,reach=.293 if train else .268,
             margin=.014 if train else .011,edgeMargin=.010 if train else .008,
             maxPush=.013 if train else .011,displayMaxPush=.010 if train else .009)


def apply(profile):
    motion=profile['secondaryMotion']
    assert [v['name'] for v in motion['cloth']]==['lily-skirt','lily-veil']
    skirt,veil=motion['cloth']
    # Keep a small hem-restoring force. Removing it as on Daniya leaves
    # Lily's shorter layer caught on the thigh after a crouch.
    skirt['params'].update(shapeRoot=.992,shapeTip=.062,shapePower=5.204,
                           inertiaCarry=.269,followVertical=.673,
                           damping=.299,legFollow=.782)
    veil['params'].update(shapeRoot=.742,shapeTip=.009,shapePower=3.16,
                          inertiaCarry=.18,followVertical=.43,damping=.243,
                          bendCompliance=.00043,rangeTip=.83)
    # Keep the skirt side loose enough for free motion, but reduce the
    # size of a single contact correction when running through a turn.
    veil['overCloth'].update(reach=.36,maxPush=.017,hemBorderPad=.023)
    for chain in motion['chains']:
        if chain['name'].startswith(('Lily_Train_', 'Lily_Sash_')):
            _width_samples(chain)
        if not chain['name'].startswith('Lily_Sleeve_'):
            continue
        # Outer columns lag a little more than the inner cuff. Preserve
        # the weave across each sleeve and the original idle phase offset.
        outer=1-int(chain['name'][-1])/3
        chain['runResponse'].update(horizontalFollow=.44-.024*outer,spring=.41)
        chain['immobileVertical']=.51-.012*outer
        chain['overCloth'].update(margin=.009,depth=.145,reach=.30,
                                  maxPush=.011,pushVel=0.,displayMaxPush=.009)
        for k,node in enumerate(chain['nodes']):
            t=k/(len(chain['nodes'])-1)
            node['pull']*=1.02*(1.-.2*t)
            node['maxAngle']=[a*(1.-.05*t) for a in node['maxAngle']]
            node['wind']*=1.+.22*t

