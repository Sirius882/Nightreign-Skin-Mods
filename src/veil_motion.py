"""Graded response on Lily's two back panels.

The seam splits change solver settings, without reparenting or renumbering
any joints. Keep the shoulder, waist and hem continuous through a turn.
"""
import numpy as np

# Rows follow physical joints, not uniform samples. The last two links have
# half the length of an upper link. A sharp change there makes a visible hook.
# Pull, spring, stiffness, gravity, immobile, angle, wind, torso alignment.
PROFILE=np.array([
    [.233,.378,.056,.070,.63,15.,.022,.38],
    [.171,.409,.042,.092,.49,22.,.048,.48],
    [.124,.453,.031,.109,.35,30.,.076,.55],
    [.095,.490,.023,.123,.27,39.,.105,.59],
    [.076,.530,.017,.136,.19,47.,.139,.62],
    [.058,.563,.014,.148,.15,53.,.164,.64],
    [.050,.578,.013,.154,.13,56.,.178,.66],
])

# Adjacent columns remain stitched within each band. There are no links
# between different hems. Stop at each original boundary, not a false hinge.
BANDS=[
    ('_root',0,2,.900,1.009,.800,.242),
    ('_mid',2,4,.876,1.011,.757,.210),
    ('',4,7,.846,1.014,.698,.183),
]

def split(chain,side,column):
    nodes=chain['nodes']
    assert len(nodes)==len(PROFILE)
    assert np.all(np.diff(PROFILE[:,7])>=0.),'Native restDrape weights must not decrease'
    edge=(1.,0.,.62)[column]
    for j,(n,row) in enumerate(zip(nodes,PROFILE)):
        pull,spring,stiff,gravity,immobile,angle,wind,_=map(float,row)
        t=j/(len(nodes)-1)
        a=angle*(1.+.037*edge)
        n.update(pull=pull*(1.-.052*edge*t+.051*side*t),spring=spring-.010*t*side,
            stiffness=stiff,gravity=gravity*(1.+.047*side*t),gravityFalloff=0.,immobile=immobile,
            maxAngle=[a,a],wind=wind*(1.+.112*edge-.066*side))
    out=[]
    for band,(suffix,i,k,*_) in enumerate(BANDS):
        piece=dict(chain,name=chain['name']+suffix,nodes=nodes[i:k])
        piece['nodes'][-1]['child']=None
        follow=(.544,.309+.024*side,.162+.043*side)[band]
        spring=(.422,.502-.008*side,.573-.016*side)[band]
        vertical=(.594,.392+.023*side,.286+.037*side)[band]
        piece.update(immobileVertical=vertical,contactVelScale=(.20,.17,.15)[band],
            runResponse=dict(startSpeed=.90,fullSpeed=4.83,horizontalFollow=follow,
                             spring=spring,lateralAngleScale=1.,windScale=(.66,.76,.88)[band]),
            windPhase=chain['windPhase']-.185*i,windNodePhase=-.185,
            restDrape=dict(bone='Spine2',weights=PROFILE[i:k,7].tolist(),
                gravityAlignment=(.32,.39,.46)[band],
                bindRotationOffsets=[[0.,0.,0.,1.] for _ in piece['nodes']]))
        idle=chain['idleMotion']
        piece['idleMotion']=dict(idle,swayPhase=[p-.185*i for p in idle['swayPhase']],
            nodeScale=([.14,.34],[.45,.68],[.78,1.])[band])
        # The middle band runs along the solved skirt. The shoulder and the
        # hem beyond the skirt use fixed contacts and bounded vertical inertia.
        if band!=1:
            piece.pop('overCloth')
            up,down,cap=(.42,.34,5.1) if band==0 else (.58-.032*side,.38-.038*side,3.9-.24*side)
            piece.update(fixedStepContact=True,
                verticalInertia=dict(rise=up,fall=down,maxFallSpeed=cap))
        out.append(piece)
    return out

def links(table,prefix):
    keys=[f'Lily_{prefix}_{i}' for i in range(3)]
    for suffix,i,k,minimum,maximum,strength,damping in BANDS:
        names=[key+suffix for key in keys]
        assert all(len(table[n]['nodes'])==k-i for n in names)
        yield dict(chains=names,startNode=0,minRatio=minimum,maxRatio=maximum,
                   strength=strength,iterations=3,velBlend=damping,relativeVel=True)

