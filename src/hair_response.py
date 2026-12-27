"""Match the long-hair torso reference without pulling the front braid off its shoulder."""

def apply(profile):
    physics = profile['secondaryMotion']
    chains = {c['name']: c for c in physics['chains']}
    neck = chains['Lily_Braid_496_collar']
    front = chains['Lily_Braid_496']
    rear = chains['Lily_Hair_478']
    if [len(c['nodes']) for c in (neck,front,rear)] != [2,5,7]:
        raise ValueError('Expected the original Lily collar and braid chains')

    # Smooth progression from Head to Spine2, including the split at the collar.
    # Keep the front braid clear of the chin while resting along the dress/skirt.
    for c,w,g,v in (
        (neck,[.52,.75],.53,.72),
        (front,[.85,.90,.94,.98,1.],.56,.72),
        (rear,[.54,.66,.76,.84,.90,.94,.97],.54,.58)):
        c['restDrape'].update(bone='Spine2', weights=w, gravityAlignment=g)
        c['immobileVertical'] = v
    front['runResponse'].update(horizontalFollow=.52,spring=.49)
    for j,n in enumerate(front['nodes']):
        u = j/4
        n.update(immobile=.75-.13*u, pull=.90*(.279-.162*u),
                 maxAngle=[19+13*u+3.5*(.3+.7*u)]*2)
    rear['runResponse'].update(horizontalFollow=.44,spring=.41)
    for j,n in enumerate(rear['nodes']):
        u = j/6
        arc = [43.,40.][j] if j<2 else 33+3.4*j
        n.update(immobile=.69-.13*u, pull=(.23-.158*u)*(.66+.42*u),
                 wind=1.35*(.028+.155*u), maxAngle=[arc]*2)

    # These volumes are exclusively used by the braids. Include col 4 so the
    # lower braid tip is never launched forward off the skirt by a stale guard,
    # while keeping rear cols 7..13 strong enough to stop skirt rear crossings.
    for c in physics['colliders']:
        if not c['name'].startswith('BraidHem_'):continue
        _,col,row = c['name'].split('_')
        col,row = int(col),int(row)
        if col in (2,3):
            a=(1. if col==2 else -.11)*(1.08 if row==4 else 1.)
            r=.057-.0106*a
            c.update(position=[.008-.0227*a,-.015+.0041*a,(-.0335 if row<3 else -.0385)+.038*a],
                     radius=r,height=.072+2*r)
        elif col==4:
            r=.044
            z=-.022 if row<3 else -.026
            c.update(position=[.004,-.015,z],radius=r,height=.072+2*r)
        elif col in (0,1):
            c.update(radius=.046,height=.072+2*.046)
        elif 7<=col<=13:
            c.update(position=[-.014 if col>=12 else .014 if col<=8 else 0.,-.012,.0255 if row==1 else .0575],
                     radius=.05565,height=.1833)
    return profile

