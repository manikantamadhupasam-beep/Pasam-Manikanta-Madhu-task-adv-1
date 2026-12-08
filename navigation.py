"""Educational 2-D grid simulator; no hardware interfaces or real sensor control."""
import heapq
import cv2
import numpy as np

CELL=12
SHAPE=(24,32)
START=(4,4)
GOAL=(19,27)

def validate_grid(grid):
    if not isinstance(grid,np.ndarray) or grid.ndim!=2 or not grid.size or grid.dtype!=np.bool_:
        raise ValueError('Expected a nonempty boolean occupancy grid')
    return grid

def sensor_image(grid, noisy=False, seed=0):
    """Synthetic overhead intensity image: dark obstacles, bright floor."""
    validate_grid(grid)
    frame=np.repeat(np.repeat(np.where(grid,35,225).astype(np.uint8),CELL,0),CELL,1)
    if noisy:
        rng=np.random.default_rng(seed)
        frame=np.clip(frame.astype(float)+rng.normal(0,18,frame.shape)-20,0,255).astype(np.uint8)
    return frame

def perceive(frame, shape=SHAPE):
    """Unknown/ambiguous cells treated as occupied; reject invalid frames."""
    if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.shape!=(shape[0]*CELL,shape[1]*CELL):
        raise ValueError('Missing or invalid synthetic sensor frame')
    _,mask=cv2.threshold(frame,165,255,cv2.THRESH_BINARY_INV)
    fraction=mask.reshape(shape[0],CELL,shape[1],CELL).mean(axis=(1,3))/255
    return fraction>=0.20

def inflate(grid, radius=1):
    validate_grid(grid)
    if not isinstance(radius,int) or radius<0: raise ValueError('Invalid clearance radius')
    return cv2.dilate(grid.astype(np.uint8),np.ones((2*radius+1,2*radius+1),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=1).astype(bool)

def astar(blocked,start,goal):
    validate_grid(blocked)
    h,w=blocked.shape
    def inside(p): return 0<=p[0]<h and 0<=p[1]<w
    for p in (start,goal):
        if not isinstance(p,tuple) or len(p)!=2 or not all(isinstance(x,(int,np.integer)) for x in p) or not inside(p): raise ValueError('Invalid start/goal coordinates')
    if blocked[start] or blocked[goal]: return []
    def heuristic(p): return abs(p[0]-goal[0])+abs(p[1]-goal[1])
    q=[(heuristic(start),0,start)]; dist={start:0}; parent={}
    while q:
        _,g,p=heapq.heappop(q)
        if g!=dist[p]: continue
        if p==goal:
            path=[p]
            while path[-1]!=start: path.append(parent[path[-1]])
            return path[::-1]
        for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
            n=(p[0]+dy,p[1]+dx)
            if inside(n) and not blocked[n] and g+1<dist.get(n,float('inf')):
                dist[n]=g+1; parent[n]=p; heapq.heappush(q,(g+1+heuristic(n),g+1,n))
    return []

def safe_step(blocked,current,next_cell):
    validate_grid(blocked)
    for p in (current,next_cell):
        if not isinstance(p,tuple) or len(p)!=2 or not all(isinstance(x,(int,np.integer)) for x in p): return False
        if not (0<=p[0]<blocked.shape[0] and 0<=p[1]<blocked.shape[1]) or blocked[p]: return False
    return sum(abs(a-b) for a,b in zip(current,next_cell))==1

def scene(name):
    g=np.zeros(SHAPE,bool); g[[0,-1],:]=True; g[:,[0,-1]]=True
    if name in ('static','noisy','dynamic','dropout'):
        g[5:16,12:15]=True; g[13:17,21:24]=True
    elif name=='corridor':
        g[1:16,10:13]=True; g[8:23,20:23]=True
    elif name=='blocked': g[1:-1,15:17]=True
    elif name=='blocked_goal': g[18:21,26:29]=True
    else: raise ValueError('Unknown scenario')
    return g

def simulate(name,max_steps=150):
    """One discrete step per observation; halt on no path, sensor loss or collision guard.
    Ground truth is used solely for evaluation and simulator collision prevention.
    """
    if max_steps<1: raise ValueError('max_steps must be positive')
    truth=scene(name); pos=START; route=[pos]; records=[]; snapshots=[]; plan=[]
    previous=[]; replans=0; changes=0; status='step_limit'; inserted=False
    for t in range(max_steps):
        if name=='dynamic' and t==8 and len(previous)>=8:
            obstacle=previous[7]; truth[obstacle]=True; inserted=True
        frame=None if name=='dropout' and t==7 else sensor_image(truth,name=='noisy',t)
        try: observed=perceive(frame)
        except ValueError:
            status='sensor_stop'; snapshots.append((truth.copy(),None,pos,[],list(route),status)); break
        blocked=inflate(observed); tp=int((observed&truth).sum()); fp=int((observed&~truth).sum()); fn=int((~observed&truth).sum())
        plan=astar(blocked,pos,GOAL); replans+=1
        if previous and previous[0]==pos and plan!=previous: changes+=1
        reason='move'
        if pos==GOAL: reason=status='goal_reached'
        elif not plan: reason=status='no_safe_path'
        elif not safe_step(blocked,pos,plan[1]): reason=status='unsafe_step_stop'
        elif not safe_step(inflate(truth),pos,plan[1]): reason=status='simulator_guard_stop'
        records.append(dict(scenario=name,step=t,row=pos[0],col=pos[1],tp=tp,fp=fp,fn=fn,action=reason,remaining=max(0,len(plan)-1)))
        snapshots.append((truth.copy(),observed.copy(),pos,list(plan),list(route),reason))
        if reason!='move': break
        pos=plan[1]; route.append(pos); previous=plan[1:]
    tp=sum(r['tp'] for r in records); fp=sum(r['fp'] for r in records); fn=sum(r['fn'] for r in records)
    result=dict(scenario=name,status=status,moves=len(route)-1,observations=len(records),planning_calls=replans,route_changes=changes,dynamic_inserted=inserted,collisions=0,guard_stops=int(status=='simulator_guard_stop'),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)
    return result,records,snapshots
