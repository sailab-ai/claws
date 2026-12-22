"""Frostbite landing controller. RAM106 is the 32-frame jump phase; REMAINING is the vertical displacement
left at each phase. The ice-floe geometry follows OCAtari (https://github.com/k4ntz/OC_Atari).
"""
NOOP,UP,RIGHT,LEFT,DOWN=0,2,3,4,5
ACTIONS={(0,0):0,(1,0):3,(-1,0):4,(0,-1):2,(0,1):5,(1,-1):6,(-1,-1):7,(1,1):8,(-1,1):9}
REMAINING = (0, 6, 11, 16, 21, 25, 28, 30, 31, 31, 31, 31, 31, 30, 28, 26, 0, 2, 4, 5, 5, 5, 5, 5, 4, 2, -1, -5, -10, -15, -20, -26)


class Controller:
    def __init__(self, actions):
        pass

    def act(self, history):
        r=history[-1]
        phase=int(r[106])
        px=int(r[102])+4
        y=int(r[100])
        lane=max(0,min(4,round((y-27)/26)))
        if int(r[113]) & 64:  # the temperature-bonus animation must finish before another jump
            return NOOP
        if int(r[77]) == 15 and y <= 32:
            return RIGHT if int(r[102]) < 120 else LEFT if int(r[102]) > 127 else UP
        if phase:
            lane=max(0,min(4,round((y+REMAINING[phase&31]-27)/26)))
            target=lane
            vertical=0
            time=2*((phase-16) if phase>=16 else phase)
        else:
            if int(r[77])==15:
                if lane==0:
                    return RIGHT if int(r[102])<120 else LEFT if int(r[102])>127 else UP
                target=lane-1
            else:
                white=[j for j in range(1,5) if int(r[47-j])==12 and j!=lane]
                goal=min(white,key=lambda j:abs(j-lane)) if white else (4 if lane<4 else 1)
                target=lane+(1 if goal>lane else -1)
                target=max(1,min(4,target))
            vertical=(target>lane)-(target<lane)
            time=32
        if target==0:
            aim=124
        else:
            i=4-target
            velocity=0.0
            if len(history)>1:
                delta=((int(r[31+i])-int(history[0][31+i])+80)%160)-80
                velocity=delta/(len(history)-1)
            base=int(r[31+i])+velocity*time
            centers=[]
            if int(r[30])==8:
                centers=[(base+32*k+4)%160 for k in range(3)]
            else:
                space=abs(int(r[30])-8)
                for k in range(6):
                    left=base+16*k-8-max(0,space-4) if k%2==0 else base+16*k-16+min(space,4)
                    centers.append((left+8)%160)
            aim=min(centers,key=lambda x:abs(x-px))
        gap=aim-px
        horizontal=1 if gap>3 else -1 if gap<-3 else 0
        if not phase and vertical and abs(gap)>12:
            vertical=0
        return ACTIONS[(horizontal,vertical)]
