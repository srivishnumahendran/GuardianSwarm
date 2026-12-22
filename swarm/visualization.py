"""Offline 3D replay: city geometry stays fixed; only actor traces animate."""
import numpy as np
import plotly.graph_objects as go
from .map_config import building_specification, poi_specification


def box_trace(spec):
    x,y=spec["xy"];w,d,h=spec["size"]
    xs=[x-w/2,x+w/2,x+w/2,x-w/2]*2
    ys=[y-d/2,y-d/2,y+d/2,y+d/2]*2
    return go.Mesh3d(x=xs,y=ys,z=[0]*4+[h]*4,
        i=[0,0,4,4,0,0,1,1,2,2,3,3],j=[1,2,5,6,1,5,2,6,3,7,0,4],k=[2,3,6,7,5,4,6,5,7,6,4,7],
        color="rgb(%d,%d,%d)"%tuple(int(v*255) for v in spec["colour"][:3]),
        opacity=.88,flatshading=True,name=spec["name"].replace("_"," "),hovertemplate=spec["name"].replace("_"," ")+"<extra></extra>",showlegend=False)


def moving_traces(frames,index):
    frame=frames[index];p=np.asarray(frame["positions"]);alive=np.asarray(frame["alive"])
    traces=[]
    for start,stop,color,label in [(3,6,"#149ce0","Defenders"),(0,3,"#ef5b44","Intruders")]:
        ids=[i for i in range(start,stop) if alive[i]]
        traces.append(go.Scatter3d(x=p[ids,0],y=p[ids,1],z=p[ids,2],mode="markers+text",text=[f"{'D' if start==3 else 'I'}{i-start+1}" for i in ids],
            textposition="top center",marker=dict(size=7,color=color,line=dict(width=1,color="white")),name=label))
        xs=[];ys=[];zs=[]
        for drone in range(start,stop):
            for f in frames[max(0,index-40):index+1]:
                if f["alive"][drone]:
                    pos=f["positions"][drone];xs.append(pos[0]);ys.append(pos[1]);zs.append(pos[2])
            xs.append(None);ys.append(None);zs.append(None)
        traces.append(go.Scatter3d(x=xs,y=ys,z=zs,mode="lines",line=dict(width=4,color=color),showlegend=False,hoverinfo="skip"))
    return traces


def replay_figure(replay,index=None):
    frames=replay["frames"]
    if not frames:raise ValueError("Replay contains no frames")
    fig=go.Figure([box_trace(s) for s in poi_specification()+building_specification()])
    poi=np.asarray(frames[0]["poi_positions"])
    fig.add_trace(go.Scatter3d(x=poi[:,0],y=poi[:,1],z=poi[:,2],mode="markers+text",
        text=[f"{s['name'].replace('_',' ')} (value {v:g})" for s,v in zip(poi_specification(),frames[0]["poi_values"])],
        marker=dict(size=5,symbol="diamond",color="#eab64c"),textposition="top center",name="Protected assets"))
    base=len(fig.data)
    fig.add_traces(moving_traces(frames,index or 0))
    policy=replay.get("policy",{}).get("name","Policy")
    fig.update_layout(template="plotly_white",title=f"GuardianSwarm · {policy} · {frames[0]['weather']} · seed {replay['seed']}",
        height=680,margin=dict(l=0,r=0,b=0,t=55),legend=dict(orientation="h",y=1.02,x=.5,xanchor="center"),
        scene=dict(xaxis=dict(title="X (m)",range=[-80,80]),yaxis=dict(title="Y (m)",range=[-80,80]),
            zaxis=dict(title="Altitude (m)",range=[0,50]),aspectmode="manual",aspectratio=dict(x=1,y=1,z=.35),
            camera=dict(eye=dict(x=1.4,y=-1.6,z=1.1))),uirevision="guardian")
    if index is None:
        fig.frames=[go.Frame(name=str(k),data=moving_traces(frames,k),traces=list(range(base,base+4))) for k in range(len(frames))]
        fig.update_layout(updatemenus=[dict(type="buttons",direction="left",x=0,y=0,buttons=[
            dict(label="▶ Play",method="animate",args=[None,dict(frame=dict(duration=100,redraw=True),fromcurrent=True,transition=dict(duration=0))]),
            dict(label="Pause",method="animate",args=[[None],dict(mode="immediate",frame=dict(duration=0,redraw=False))])])],
            sliders=[dict(x=.22,len=.76,y=0,currentvalue=dict(prefix="Simulation time: "),steps=[
                dict(label=f"{f['time']:.1f}s",method="animate",args=[[str(k)],dict(mode="immediate",frame=dict(duration=0,redraw=True),transition=dict(duration=0))]) for k,f in enumerate(frames)])])
    return fig
