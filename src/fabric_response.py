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
    skirt['params'].update(shapeRoot=.955,shapeTip=.046,shapePower=4.35,
                           inertiaCarry=.32,followVertical=.44,
                           damping=.205,followDamping=.155,friction=.19,
                           gravity=8.6,legFollow=.74,
                           airDrag=2.55,relSpeedMax=6.0,jumpRelSpeedMax=3.8,
                           ambientWind=0.0,windFlutter=0.0,
                           bendCompliance=.0035,compressCompliance=.00022,
                           stretchCompliance=.00000014,rangeRoot=.036,rangeTip=.58,tetherSlack=.048,
                           inwardTip=.058)
    veil['params'].update(shapeRoot=.70,shapeTip=.009,shapePower=3.35,
                          inertiaCarry=.07,followVertical=.84,damping=.275,
                          followDamping=.125,gravity=11.00,friction=.110,
                          bendCompliance=.00030,compressCompliance=2.4e-05,
                          stretchCompliance=.00000018,rangeRoot=.036,rangeTip=.72,
                          tetherSlack=.040,airDrag=3.6,relSpeedMax=4.6,
                          airFront=.74,ambientWind=0.0,windFlutter=0.0,
                          jumpRelSpeedMax=.25,backShapeScale=.24,backShapeTip=.006,
                          backFollowDamping=.060,backCarry=.02,
                          keepSide=False,torsoSpine=False,torsoDepth=.25)
    # Keep the skirt side loose enough for airy lift and separation.
    veil['overCloth'].update(margin=.014,backMargin=.022,reach=.40,maxPush=.016,hemBorderPad=.026)
    for chain in motion['chains']:
        if chain['name'].startswith(('Lily_Train_', 'Lily_Sash_')):
            _width_samples(chain)
        if not chain['name'].startswith('Lily_Sleeve_'):
            continue
        # Outer columns lag gently more than the inner cuff while strongly
        # damping vertical landing whip, capping total bend below claw angle,
        # and keeping gravity light so sprint forward-swing sleeves stay airy.
        outer=1-int(chain['name'][-1])/3
        chain['runResponse'].update(horizontalFollow=.36-.025*outer,spring=.28)
        chain['immobileVertical']=.92-.015*outer
        chain['overCloth'].update(margin=.018,edgeMargin=.012,depth=.165,reach=.34,
                                  maxPush=.018,pushVel=0.,displayMaxPush=.014)
        for k,node in enumerate(chain['nodes']):
            t=k/(len(chain['nodes'])-1)
            node['pull']*=1.06*(1.-.12*t)
            node['maxAngle']=[a*(1.-.12*t) for a in node['maxAngle']]
            node['wind']*=1.00+.14*t

