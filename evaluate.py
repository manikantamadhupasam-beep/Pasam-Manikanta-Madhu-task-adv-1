"""Generate reproducible simulation artifacts and videos."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from navigation import simulate, START, GOAL, inflate
ROOT=Path(__file__).resolve().parent
SCENARIOS=['static','corridor','noisy','dynamic','blocked','blocked_goal','dropout']

def render(snap):
    truth,obs,pos,plan,route,action=snap
    s=18; h,w=truth.shape; im=np.full((h*s+58,w*s,3),245,np.uint8)
    buffer=inflate(obs) if obs is not None else None
    for r,c in np.ndindex(truth.shape):
        color=(65,65,65) if truth[r,c] else (239,239,239)
        if obs is not None and not truth[r,c] and buffer[r,c]: color=(225,220,205)
        cv2.rectangle(im,(c*s,r*s),((c+1)*s-1,(r+1)*s-1),color,-1)
    def center(p): return (p[1]*s+s//2,p[0]*s+s//2)
    for seq,color in ((plan,(70,160,70)),(route,(210,110,20))):
        for a,b in zip(seq,seq[1:]): cv2.line(im,center(a),center(b),color,3,cv2.LINE_AA)
    cv2.circle(im,center(START),6,(255,160,0),-1); cv2.circle(im,center(GOAL),7,(0,160,0),-1)
    cv2.circle(im,center(pos),7,(0,80,240),-1)
    cv2.putText(im,action.replace('_',' ').upper(),(10,h*s+23),cv2.FONT_HERSHEY_SIMPLEX,.58,(40,40,40),1,cv2.LINE_AA)
    cv2.putText(im,'Orange: robot | Green: plan/goal | Blue: travel',(10,h*s+44),cv2.FONT_HERSHEY_SIMPLEX,.43,(40,40,40),1,cv2.LINE_AA)
    return im

def evaluate(out=ROOT/'outputs'):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); results=[]; logs=[]; images=[]
    for name in SCENARIOS:
        result,records,snaps=simulate(name); results.append(result); logs.extend(records)
        first=render(snaps[0]); writer=cv2.VideoWriter(str(out/f'{name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),8,(first.shape[1],first.shape[0]))
        if not writer.isOpened(): raise RuntimeError('Video codec unavailable')
        try:
            for snap in snaps: writer.write(render(snap))
        finally: writer.release()
        last=render(snaps[-1]); cv2.imwrite(str(out/f'{name}_final.png'),last); images.append(last)
    df=pd.DataFrame(results); df.to_csv(out/'scenario_summary.csv',index=False); pd.DataFrame(logs).to_csv(out/'frame_log.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    fig,axes=plt.subplots(2,4,figsize=(14,7));
    for i,ax in enumerate(axes.flat):
        ax.axis('off')
        if i<len(images): ax.imshow(cv2.cvtColor(images[i],cv2.COLOR_BGR2RGB)); ax.set_title(SCENARIOS[i])
    fig.tight_layout(); fig.savefig(out/'01_navigation_scenarios.png',dpi=130); plt.close(fig)
    for filename,cols,title,ylabel in [('02_navigation_steps.png',['moves','route_changes'],'Movement and path changes','Count'),('03_perception_metrics.png',['precision','recall'],'Synthetic obstacle perception','Score'),('04_safety_outcomes.png',['collisions','guard_stops'],'Simulator safety outcomes','Count')]:
        ax=df.set_index('scenario')[cols].plot.bar(figsize=(9,4),rot=25,title=title); ax.set_ylabel(ylabel); ax.figure.tight_layout(); ax.figure.savefig(out/filename,dpi=130); plt.close(ax.figure)
    return df
if __name__=='__main__': print(evaluate().to_string(index=False))
