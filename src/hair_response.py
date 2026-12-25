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
    for c,w,g,v in (
        (neck,[.66,.81],.47,.77),
        (front,[.864,.91,.95,.98,1.],.52,.77),
        (rear,[.68,.79,.88,.94,.97,.98,1.],.55,.83)):
        c['restDrape'].update(bone='Spine2', weights=w, gravityAlignment=g)
        c['immobileVertical'] = v
    front['runResponse'].update(horizontalFollow=.55,spring=.507)
    for j,n in enumerate(front['nodes']):
        u = j/4
        n.update(immobile=.77-.12*u, pull=.945*(.279-.162*u),
                 maxAngle=[18+14*u+3.5*(.3+.7*u)]*2)
    rear['runResponse'].update(horizontalFollow=.77,spring=.43)
    for j,n in enumerate(rear['nodes']):
        u = j/6
        arc = [43.,39.][j] if j<2 else 29+j+8.6*(j-1)/5
        n.update(immobile=.78-.09*u, pull=(.285-.187*u)*(.64+.46*u),
                 wind=1.07*(.022+.143*u), maxAngle=[arc]*2)

    # These volumes are exclusively used by the braids. The narrow second
    # pleat folds up under the front tip on takeoff. Recess its support,
    # preserving coverage on the adjacent third pleat as the body turns.
    for c in physics['colliders']:
        if not c['name'].startswith('BraidHem_'):continue
        _,col,row = c['name'].split('_')
        col,row = int(col),int(row)
        if col in (2,3):
            a=(1. if col==2 else -.11)*(1.08 if row==4 else 1.)
            r=.057-.0106*a
            c.update(position=[.008-.0227*a,-.015+.0041*a,(-.0335 if row<3 else -.0385)+.038*a],
                     radius=r,height=.072+2*r)
        elif 7<=col<=13:
            c.update(position=[-.014 if col>=12 else .014 if col<=8 else 0.,-.012,.0255 if row==1 else .0575],
                     radius=.05565,height=.1833)
    return profile

