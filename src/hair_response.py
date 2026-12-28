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
    # without popping into the chin, crossing the torso/skirt, or floating far out.
    for c,w,g,v in (
        (neck,[.50,.74],.55,.72),
        (front,[.84,.89,.94,.98,1.],.60,.72),
        (rear,[.54,.66,.76,.84,.90,.94,.97],.56,.66)):
        c['restDrape'].update(bone='Spine2', weights=w, gravityAlignment=g)
        c['immobileVertical'] = v
    front['runResponse'].update(horizontalFollow=.52,spring=.49)
    for j,n in enumerate(front['nodes']):
        u = j/4
        n.update(immobile=.75-.13*u, pull=.90*(.279-.162*u),
                 maxAngle=[19+13*u+3.5*(.3+.7*u)]*2)
    rear['runResponse'].update(horizontalFollow=.48,spring=.44)
    for j,n in enumerate(rear['nodes']):
        u = j/6
        arc = [43.,40.][j] if j<2 else 34+2.8*j
        n.update(immobile=.69-.13*u, pull=(.22-.150*u)*(.78+.30*u),
                 wind=1.22*(.028+.155*u), maxAngle=[arc]*2)

    # These volumes are exclusively used by the braids. Keep front skirt guards
    # snug (much tighter than the old floating -.0385/r=.057) while keeping
    # rear skirt guards strong enough to stop rear-lower skirt crossings.
    for c in physics['colliders']:
        if not c['name'].startswith('BraidHem_'):continue
        _,col,row = c['name'].split('_')
        col,row = int(col),int(row)
        if col in (2,3,4):
            r=.044 if col==4 else (.042 if col==3 else .043)
            z=-.019 if row<3 else -.023
            c.update(position=[.004 if col==4 else .008,-.015,z],radius=r,height=.072+2*r)
        elif col in (0,1):
            c.update(radius=.046,height=.072+2*.046)
        elif 7<=col<=13:
            c.update(position=[-.014 if col>=12 else .014 if col<=8 else 0.,-.012,.0265 if row==1 else .0585],
                     radius=.0575,height=.072+2*.0575)
    return profile

