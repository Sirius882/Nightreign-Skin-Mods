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
    # Let the front braid rest snugly against the left collarbone and torso
    # without popping into the chin or floating away from the dress/skirt.
    for c,w,g,v in (
        (neck,[.46,.72],.55,.70),
        (front,[.84,.90,.94,.98,1.],.62,.66),
        (rear,[.45,.58,.70,.78,.85,.90,.94],.52,.48)):
        c['restDrape'].update(bone='Spine2', weights=w, gravityAlignment=g)
        c['immobileVertical'] = v
    front['runResponse'].update(horizontalFollow=.48,spring=.48)
    for j,n in enumerate(front['nodes']):
        u = j/4
        n.update(immobile=.72-.14*u, pull=.86*(.279-.162*u),
                 maxAngle=[19+13*u+3.5*(.3+.7*u)]*2)
    rear['runResponse'].update(horizontalFollow=.36,spring=.39)
    for j,n in enumerate(rear['nodes']):
        u = j/6
        arc = [44.,42.][j] if j<2 else 36+4.2*j
        n.update(immobile=.62-.16*u, pull=(.20-.148*u)*(.68+.38*u),
                 wind=1.95*(.028+.155*u), maxAngle=[arc]*2)

    # These volumes are exclusively used by the braids. Include col 4 so the
    # lower braid tip is never launched forward off the skirt by a stale guard.
    for c in physics['colliders']:
        if not c['name'].startswith('BraidHem_'):continue
        _,col,row = c['name'].split('_')
        col,row = int(col),int(row)
        if col in (2,3,4):
            r=.034 if col==4 else (.036 if col==3 else .038)
            z=-.006 if row<3 else -.010
            c.update(position=[.004,-.015,z],radius=r,height=.072+2*r)
        elif col in (0,1):
            c.update(radius=.038,height=.072+2*.038)
        elif 7<=col<=13:
            c.update(position=[-.014 if col>=12 else .014 if col<=8 else 0.,-.012,.022 if row==1 else .048],
                     radius=.046,height=.164)
    return profile

