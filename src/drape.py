"""Lily's garment contacts and speed-dependent NativePhysBone settings.

World axes in metres: +X character left, +Z back. Only reference the
character's own body, or already solved layers. No cyclic chain contacts.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import veil_motion

# Each end specifies pull, spring, stiffness, gravity, immobility, cone, wind.
# The small root contact patch carries the fabric. The freer end lags the turn.
CURVES={
    'Fringe': ((.42,.45,.092,.035,.77,10,.008),(.235,.59,.050,.090,.53,21,.062)),
    'Hair': ((.31,.49,.068,.055,.68,15,.018),(.185,.62,.042,.136,.49,32,.110)),
    'Braid': ((.33,.42,.080,.040,.75,13,.014),(.105,.53,.030,.155,.46,32,.125)),
    'Back': ((.20,.39,.044,.045,.60,34,.040),(.052,.48,.018,.150,.30,56,.260)),
    'Veil': ((.46,.355,.119,.035,.79,5,.012),(.215,.483,.065,.090,.59,14,.075)),
    'Sleeve': ((.24,.40,.062,.055,.55,15,.030),(.082,.50,.024,.140,.33,40,.170)),
    'Train': ((.24,.36,.056,.056,.52,11,.040),(.072,.44,.022,.132,.26,26,.185)),
    'Sash': ((.19,.39,.048,.056,.50,15,.032),(.068,.45,.020,.128,.28,38,.175)),
    'Ribbon': ((.22,.40,.048,.042,.52,18,.024),(.085,.49,.022,.110,.26,42,.165)),
    'Flowers': ((.42,.43,.089,.028,.74,10,.009),(.265,.51,.062,.072,.55,18,.053)),
    'Charm': ((.275,.48,.06,.12,.58,19,.018),(.19,.57,.042,.17,.48,25,.055)),
}
# Horizontal follow at a run, spring, vertical immobility, rising/falling
# acceleration response, idle sway in degrees. Short and long pieces differ.
RESPONSE={
    'Fringe':(.58,.52,.69,.38,.36,.70), 'Hair':(.50,.555,.66,.44,.43,1.14),
    'Braid':(.48,.48,.66,.47,.43,.78), 'Back':(.36,.39,.48,.58,.54,1.25),
    'Veil':(.584,.425,.651,.41,.35,.53),
    'Sleeve':(.35,.41,.44,.55,.51,1.08), 'Train':(.34,.39,.39,.58,.54,.82),
    'Sash':(.36,.42,.40,.54,.49,1.05), 'Ribbon':(.32,.43,.44,.58,.52,1.25),
    'Flowers':(.57,.46,.71,.39,.38,.54), 'Charm':(.49,.53,.64,.49,.44,.61)
}

def braid_guards(rig):
    # Follow the already solved skirt. Keep the arms and skirt solvers
    # independent of these contact volumes to avoid a feedback loop.
    guards=[[],[]]
    for face,columns,rows in [(0,range(5),range(5)),(1,range(7,14),range(1,4))]:
        for col in columns:
            for row in rows:
                if face==0 and col in (0,1) and row<4:
                    guards[face].append(f'SashGuard_{col}_{row}')
                    continue
                name=f'BraidHem_{col}_{row}'
                bone=f'Lily_Skirt_121_{col}_{row:02}'
                if not face:
                    pos=[.008,-.015,-.0335 if row<3 else -.0385]
                else:
                    pos=[-.014 if col>=12 else .014 if col<=8 else 0.,-.012,.028 if row==1 else .060]
                rig.colliders.append(dict(name=name,bone=bone,shapeType=1,position=pos,
                    rotation=[0.,0.,0.,1.],radius=.057,height=.186,
                    insideBounds=False,bonesAsSpheres=False))
                guards[face].append(name)
    return guards

def head_support(plane):
    # Only the brow-length strands touch the eye line. Follow the head even
    # during a downward look. The cheek and temple tangents release the ends.
    guides={494:[plane('Brow','Head',[0.,1.612,-.0572],[0.,0.,-1.])],
            468:[plane('SideTuft','Head',[-.0875,1.578,.012],[-1.,-.534,-.13])]}
    for side,q,brow,cheek in [('L',1,458,503),('R',-1,463,460)]:
        guides[brow]=[plane(side+'Brow','Head',[.060*q,1.634,-.0394],[.6025*q,.0695,-1.])]
        guides[cheek]=[plane(side+'Cheek','Head',[.066*q,1.59,-.0284],[.4408*q,-.0866,-1.])]
    guides[460].append(plane('TempleR','Head',[-.0802,1.598,-.02],[-1.,-.5117,-.27]))
    return guides

def hair_response(chain,guides):
    root=int(chain['name'].split('_')[2])
    nodes=chain['nodes']
    chain['colliders'].extend(guides.get(root,()))
    if root in (458,460,463,494,503):
        # Keep sufficient root travel to reach the brow without fighting the cone.
        angle=29.12 if root in (458,463) else 26.66
        for j,n in enumerate(nodes):
            n['maxAngle']=[angle+(22.-angle)*j/(len(nodes)-1)]*2
        if root==494:
            chain['immobileVertical']=.777
            for n,a in zip(nodes,(13.62,19.29)):n['maxAngle']=[a,a]
        return
    rear=root in (485,488,492)
    chain['immobileVertical']=.56 if rear else .592
    chain['runResponse'].update(horizontalFollow=.516 if rear else .558,spring=.575 if rear else .54)
    for j,n in enumerate(nodes):
        f=j/(len(nodes)-1)
        n['pull']*=1-.1*f
        n['wind']*=(1+.075*f)*1.127
        n['maxAngle']=[a+4.24*(1-.33*f) for a in n['maxAngle']]
    if root==468:nodes[0]['maxAngle']=[20.53,20.53]

def apply(rig):
    def plane(name, bone, center, normal):
        frame=rig.world[bone]
        inv=frame[:3,:3].T
        axis=inv@np.array(normal,dtype=float)
        q=Rotation.align_vectors(axis/np.linalg.norm(axis),[0,1,0])[0].as_quat()
        rig.colliders.append(dict(name=name,bone=bone,shapeType=2,
            position=(inv@(center-frame[:3,3])).tolist(),rotation=q.tolist(),
            radius=0.,height=0.,insideBounds=False,bonesAsSpheres=False))
        return name

    # Keep the crown out of the shoulder plane. Split at the collar, retaining
    # the original parent, absolute weight curve and the last root link vector.
    # Keep radii snug so the front braid rests over the left collarbone and
    # lies cleanly along the bodice/skirt instead of floating in mid-air or
    # being shoved upward into the chin/mouth.
    front=plane('FrontDrape','Spine2',[0,1.445,.040],[.10,.10,-.990])
    chin_clear=plane('BraidChinClear','Head',[.046,1.498,.028],[.92,-.28,-.26])
    collar_pad=rig.capsule('LeftClavicle','Spine2',[.064,1.416,.034],[.128,1.402,.030],.034)
    seam=rig.capsule('LeftYoke','Spine2',[.080,1.365,.006],[.117,1.381,.018],.032)
    # Guard the skirt flare in pelvis space without pushing the braid off the skirt.
    pleat=plane('FrontPleat','Pelvis',[.155,1.05,-.055],[.04,.14,-.989])
    rear=plane('BackDrape','Spine2',[0,1.455,.122],[0,.21,.978])
    behind=plane('BackHem','Spine1',[0,1.10,.103],[0,0,1])
    # The long ties are fast enough to slip between discrete skirt pads.
    # Use two continuous tangents and let overCloth resolve individual pleats.
    front_tie=plane('TieFront','Pelvis',[0,1.055,-.138],[0.,.299,-1.])
    flared=plane('FrontFlare','Pelvis',[0,.923,-.166],[0.,.392,-1.])
    train=plane('BehindTrain','Spine',[0.,1.10,.115],[0.,.282,1.])
    train_hem=plane('TrainSlope','Pelvis',[0.,1.05,.131],[0.,.241,1.])
    torso=[]
    # Nested cross sections eliminate the gap below Shoulders and above Waist.
    for i,(bone,y,w,z,r) in enumerate([
        ('Spine2',1.415,.089,.044,.055),('Spine2',1.366,.066,.022,.068),
        ('Spine2',1.309,.044,.002,.082),('Spine1',1.245,.031,.005,.076),
        ('Spine1',1.182,.025,.017,.070),('Spine',1.118,.034,.028,.068),
        ('Pelvis',1.056,.061,.034,.077),('Pelvis',.994,.063,.037,.082)]):
        torso.append(rig.capsule('Section'+str(i),bone,[-w,y,z],[w,y,z],r))
    for sign,tag in ((1,'L'),(-1,'R')):
        torso.append(rig.capsule(tag+'Bodice','Spine2',[sign*.032,1.295,-.053],
                                  [sign*.054,1.342,-.052],.054))
    # Add short, overlapping ellipsoidal supports along the change in leg width.
    legs=[]
    for tag in ('L','R'):
        bone=tag+'_Thigh'
        a=rig.world[bone][:3,3]
        d=rig.world[tag+'_Calf'][:3,3]-a
        for k,(t,u,r) in enumerate([(.05,.24,.0669),(.24,.51,.0624),(.51,.82,.056),(.82,1.,.049)]):
            legs.append(rig.capsule(tag+'Leg'+str(k),bone,a+d*t,a+d*u,r))
        legs.append(tag+'Calf')
    body=torso+['NeckBase']+rig.arms
    full=body+legs
    ramp=plane('ShoulderRamp','Spine2',[.09,1.430,.022],[.22,.42,-.88])
    # The braid sees the dressed arm. Other chains still use skin radius.
    dressed=body.copy()
    for key in ('LUpperArm','LForearm','LPalm'):
        arm=next(c for c in rig.colliders if c['name']==key)
        name=key+'Braid'
        rig.colliders.append(dict(arm,name=name,radius=arm['radius']+.017,height=arm['height']+.034))
        dressed[dressed.index(key)]=name
    inner=rig.capsule('InnerCuff','L_Forearm',[.355,.909,.010],[.355,1.009,.010],.054)
    front_guards,rear_guards=braid_guards(rig)
    hair_planes=head_support(plane)
    panels=[]
    for i,ch in enumerate(rig.chains):
        name=ch['name']
        cat=name.split('_')[1]
        if cat not in CURVES and cat!='Lace':panels.append(ch);continue
        if name=='Lily_Hair_478':cat='Back'
        nodes=ch['nodes']
        column=int(name.split('_')[-1])
        phase=(i*2.39996)%(2*np.pi)
        flex=1.
        if cat in ('Lace','Sleeve','Veil'):
            # Keep within-panel phases coherent. Adjacent columns should
            # bend together but left/right pieces should not mirror each other.
            panel=int(name.split('_')[2])
            phase={771:1.18,870:1.63,909:3.04,547:.28,659:2.56}[panel]+.083*column
            flex=1.+.028*abs(column-3)
        if cat=='Braid':ch['colliders']=dressed+[collar_pad,seam,front,pleat,chin_clear,inner]+front_guards
        elif cat=='Back':ch['colliders']=body+[rear]+rear_guards
        elif cat=='Hair':ch['colliders']=body
        elif cat=='Veil':ch['colliders']=body+rig.head
        elif cat=='Train':ch['colliders']=full+[behind,train,train_hem]
        elif cat=='Sash':
            ch['colliders']=[k for k in ch['colliders'] if not k.startswith('SashGuard') and not k.endswith('Thigh')]
            ch['colliders']+=[front_tie,flared]
        elif cat=='Lace':ch['colliders']=full.copy()
        elif cat=='Sleeve':ch['colliders']=full
        if cat in ('Lace','Train','Sash','Braid','Back','Sleeve'):
            ch['overCloth']=dict(cloth='lily-skirt',
                margin=.020 if cat=='Sleeve' else .004 if cat=='Braid' else .012,
                depth=.165 if cat=='Sleeve' else .135,
                reach=.34 if cat=='Sleeve' else .235,
                maxPush=.022 if cat=='Sleeve' else .012 if cat=='Braid' else .015,
                midSample=True,
                edgeMargin=.014 if cat=='Sleeve' else .003 if cat=='Braid' else .006,
                pushVel=.016 if cat=='Sleeve' else .012,
                displayMaxPush=.018 if cat=='Sleeve' else .008 if cat=='Braid' else .010)
        if cat=='Lace':
            ch.update(collisionIterations=4,fixedStepContact=False,windPhase=phase,
                idleMotion=dict(swayAmp=[.6205,.119,.85],swayHz=[.31,.193,.247],
                    swayPhase=[phase,phase+.62,phase+1.32],waveLag=.185,
                    moveFade=[.10,1.48],moveMin=.04))
            panels.extend(veil_motion.split(ch,1 if panel==870 else -1,column))
            continue
        follow,spring,vertical,rise,fall,amp=RESPONSE[cat]
        ch.update(collisionIterations=5 if cat in ('Braid','Back') else 4,
            contactVelScale=.22,fixedStepContact='overCloth' not in ch,immobileVertical=vertical,
            verticalInertia=dict(rise=rise,fall=fall,maxFallSpeed=8.8),
            runResponse=dict(startSpeed=1.15,fullSpeed=4.65,horizontalFollow=follow,
                spring=spring,lateralAngleScale=1.,windScale=.68),
            windPhase=phase,windNodePhase=-.115,
            idleMotion=dict(swayAmp=[.73*amp,.14*amp,amp],swayHz=[.31,.193,.247],
                swayPhase=[phase,phase+.62,phase+1.32],waveLag=.185,nodeScale=[.14,1.],
                moveFade=[.10,1.48],moveMin=.04))
        if 'overCloth' in ch:
            # Contact is projected against the solved skirt, outside the
            # fixed-step path. Vertical response here uses immobileVertical.
            ch.pop('verticalInertia')
        for j,n in enumerate(nodes):
            t=j/max(1,len(nodes)-1)
            a,b=np.asarray(CURVES[cat])
            pull,bounce,stiff,g,imm,angle,wind=a+(b-a)*t
            if cat=='Veil':
                pull*=1-.059*t
                angle*=1+.044*t
            if cat=='Sleeve':
                pull*=1+.025*t
                angle*=1-.072*t
            n.update(pull=pull,spring=bounce,gravity=g,stiffness=stiff,immobile=imm,
                     gravityFalloff=0.,wind=wind*flex,maxAngle=[angle*flex]*2)
            if cat=='Train':
                # The upper four short links must be able to bend over the waist seam.
                a=angle*1.366+3.95*max(0.,1-j/6)+6.53*max(0.,1-j/4)
                n.update(radiusBegin=.0137,radiusEnd=.0137,maxAngle=[a,a],pull=pull*1.244)
            if cat=='Sash':
                a=angle*1.01*(1-.258*t)+2.73*(1.-t)
                n.update(radiusBegin=.0095,radiusEnd=.0095,maxAngle=[a,a],pull=pull*1.025*(1+.035*t))
            if cat in ('Braid','Back'):
                rad=([.013,.015,.018,.018,.015,.014,.016] if cat=='Braid' else
                     [.037,.034,.031,.029,.034,.062,.078])[j]
                if cat=='Back' and j<2:n['maxAngle']=[[43.,43.],[39.,39.]][j]
                n.update(radiusBegin=rad,radiusEnd=rad)
        if cat in ('Fringe','Hair'):hair_response(ch,hair_planes)
        if cat in ('Braid','Back','Train'):
            # Drape onto the torso as the head looks around. All secondary
            # joints have identity bind axes, so no corrective rest twist.
            weights={'Braid':[.64,.83,.78,.88,.92,.94,.95],
                     'Back':[.50,.72,.87,.91,.94,.94,.94],
                     'Train':[.22]*len(nodes)}[cat]
            ch['restDrape']=dict(bone='Spine2' if cat!='Train' else 'Spine',
                weights=weights,gravityAlignment=.37,
                bindRotationOffsets=[[0.,0.,0.,1.] for _ in nodes])
        if cat=='Braid':
            collar=dict(ch,name=name+'_collar',nodes=nodes[:2],colliders=['NeckBase','Section0',collar_pad,ramp,chin_clear])
            collar.pop('overCloth')
            # Allow the upper two links to settle naturally down over the collarbone
            # without popping upward into the chin or swallowing the choker.
            collar['nodes'][0].update(maxAngle=[26.,26.],radiusEnd=.016)
            collar['nodes'][1].update(maxAngle=[34.,34.],radiusBegin=.016,radiusEnd=.019)
            collar['nodes'][-1]['child']=None
            collar['runResponse']=dict(ch['runResponse'],horizontalFollow=.62,spring=.44)
            collar['restDrape']={k:v[:2] if type(v) is list else v for k,v in ch['restDrape'].items()}
            panels.append(collar)
            ch['nodes']=nodes[2:]
            ch['restDrape']={k:v[2:] if type(v) is list else v for k,v in ch['restDrape'].items()}
        panels.append(ch)
    rig.chains=panels
    used={name for ch in panels for name in ch['colliders']}
    rig.colliders[:]=[c for c in rig.colliders if c['name'] in used]

def weave(motion):
    """Link neighboring longitudinal strands, leaving the panel edges open."""
    table={c['name']:c for c in motion['chains']}
    groups=[]
    surface='Lily_Veil_771_0' not in table
    sections=[] if surface else [('Veil_771',7,.81,1.105,.39,.22)]
    for prefix,columns,minimum,maximum,strength,damp in [*sections,
        ('Sleeve_547',7,.83,1.09,.52,.24),
        ('Sleeve_659',7,.83,1.09,.52,.24)]:
        keys=[f'Lily_{prefix}_{i}' for i in range(columns)]
        assert len({len(table[k]['nodes']) for k in keys})==1
        groups.append(dict(chains=keys,startNode=0,minRatio=minimum,maxRatio=maximum,
                           strength=strength,iterations=3,velBlend=damp,relativeVel=True))
    if not surface:
        for prefix in ('Lace_870','Lace_909'):
            groups.extend(veil_motion.links(table,prefix))
    motion['slackLinks']=groups
    return sum((len(g['chains'])-1)*len(table[g['chains'][0]]['nodes']) for g in groups)

