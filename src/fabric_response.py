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
    # Keep a modest hem-restoring force so Lily's shorter skirt clears thighs
    # after crouch while billowing on jump descent and streaming during sprint.
    # Mirror skirt.py and veil_cloth.py defaults so both files stay consistent.
    skirt['params'].update(shapeRoot=.978,shapeTip=.058,shapePower=4.9,
                           inertiaCarry=.25,followVertical=.54,
                           damping=.25,followDamping=.21,legFollow=.74,
                           airDrag=.78,relSpeedMax=4.8,jumpRelSpeedMax=3.1,
                           ambientWind=0.0,windFlutter=0.0,
                           bendCompliance=.0024,rangeTip=.45,tetherSlack=.040)
    veil['params'].update(shapeRoot=.70,shapeTip=.008,shapePower=3.28,
                          inertiaCarry=.23,followVertical=.41,damping=.195,
                          followDamping=.095,bendCompliance=.00072,rangeTip=1.02,
                          tetherSlack=.058,airDrag=6.1,relSpeedMax=5.6,
                          airFront=.98,ambientWind=0.0,windFlutter=0.0,
                          jumpRelSpeedMax=3.2)
    # Keep the skirt side loose enough for airy lift and separation.
    veil['overCloth'].update(margin=.013,backMargin=.020,reach=.38,maxPush=.016,hemBorderPad=.024)
    for chain in motion['chains']:
        if chain['name'].startswith(('Lily_Train_', 'Lily_Sash_')):
            _width_samples(chain)
        if not chain['name'].startswith('Lily_Sleeve_'):
            continue
        # Outer columns lag more than the inner cuff so the sleeves flare wide
        # like wings during jumps and stream horizontally back during sprints,
        # while staying pushed cleanly outside the moving skirt.
        outer=1-int(chain['name'][-1])/3
        chain['runResponse'].update(horizontalFollow=.39-.024*outer,spring=.41)
        chain['immobileVertical']=.47-.014*outer
        chain['overCloth'].update(margin=.016,edgeMargin=.011,depth=.155,reach=.32,
                                  maxPush=.018,pushVel=.014,displayMaxPush=.015)
        for k,node in enumerate(chain['nodes']):
            t=k/(len(chain['nodes'])-1)
            node['pull']*=.99*(1.-.18*t)
            node['maxAngle']=[a*(1.+.01*t) for a in node['maxAngle']]
            node['wind']*=1.18+.20*t

