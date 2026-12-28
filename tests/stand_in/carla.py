"""Tiny stand-in for CARLA: a square loop of streets with crossings, one traffic light, simple cars. For testing the adapter only."""
import math,types,random,os,time
random.seed(0)
class Location:
    def __init__(s,x=0,y=0,z=0): s.x,s.y,s.z=x,y,z
    def distance(s,o): return math.hypot(s.x-o.x,s.y-o.y)
Vector3D=Location
class Rotation:
    def __init__(s,pitch=0,yaw=0,roll=0): s.pitch,s.yaw,s.roll=pitch,yaw,roll
class Transform:
    def __init__(s,location=None,rotation=None): s.location,s.rotation=location or Location(),rotation or Rotation()
class VehicleControl:
    def __init__(s,throttle=0.,steer=0.,brake=0.):
        assert all(isinstance(q,float) for q in(throttle,steer,brake)),(throttle,steer,brake); assert 0<=throttle<=1 and 0<=brake<=1 and -1<=steer<=1
        s.throttle,s.steer,s.brake=throttle,steer,brake
class TrafficLightState: Red,Yellow,Green="Red","Yellow","Green"
class WeatherParameters: ClearNoon=1;HardRainNight=2
class command: DestroyActor=staticmethod(lambda a:a)
R=60.0;SIDE=120.0   # rounded square, right turns in CARLA's frame (y down)
def geom(s):
    r=12.0;L=SIDE-2*r;q=math.pi*r/2;per=4*(L+q);s%=per;k=int(s//(L+q));u=s-k*(L+q)
    if u<L: x,y,h=r+u,0,0
    else: a=(u-L)/r;x,y,h=r+L+r*math.sin(a),r-r*math.cos(a),a
    for _ in range(k): x,y=SIDE-y,x
    return x,y,math.degrees(h)+90*k
PER=4*(SIDE-24+math.pi*6)
class Waypoint:
    def __init__(w,s): w.s=s%PER;w.road_id,w.section_id,w.lane_id=1+int(w.s//30),0,-1;x,y,h=geom(w.s);w.transform=Transform(Location(x,y),Rotation(yaw=h));w.is_junction=40<w.s%(PER/2)<58
    def next(w,d): return [Waypoint(w.s+d)]
class Map:
    name="FakeTown"
    def get_waypoint(m,loc,project_to_road=True): return Waypoint(min((loc.distance(Location(*geom(i/2)[:2])),i/2) for i in range(int(PER*2)))[1])
    def get_spawn_points(m): return [Transform(Location(*geom(s)[:2]),Rotation(yaw=geom(s)[2])) for s in range(0,int(PER),14)]
class Actor:
    n=0
    def __init__(a,kind,t): Actor.n+=1;a.id=Actor.n;a.type_id=kind;a.t=t;a.v=0.;a.c=VehicleControl(0.,0.,0.);a.auto=False;a.s=Map().get_waypoint(t.location).s;a.bounding_box=types.SimpleNamespace(extent=Location(2.4,1.0,.8) if "veh" in kind else Location(.2,.2,.9));a.cb=None
    def get_transform(a): return a.t
    def set_transform(a,t): a.t=t;a.v=0.
    def get_velocity(a): y=math.radians(a.t.rotation.yaw);return Location(a.v*math.cos(y),a.v*math.sin(y))
    def get_physics_control(a): return types.SimpleNamespace(wheels=[types.SimpleNamespace(max_steer_angle=m,position=Location(x,y)) for m,x,y in((70.,143,-80),(70.,143,80),(0.,-143,-80),(0.,-143,80))])
    def apply_control(a,c): a.c=c
    def set_autopilot(a,on,port): a.auto=True;a.want=random.uniform(4,7)
    def is_at_traffic_light(a): return a.auto and W.red() and a.v<.1
    def get_traffic_light_state(a): return "Red" if W.red() else "Green"
    def listen(a,cb): a.cb=cb
    def start(a): pass
    stop=start
    def go_to_location(a,l): pass
    def set_max_speed(a,v): pass
    def destroy(a): W.actors.remove(a) if a in W.actors else None
class Light:
    def get_state(l): return "Red" if W.red() else "Yellow" if W.f%500>=470 else "Green"
class BP:
    def __init__(b,i): b.id=i
    def get_attribute(b,k): return "4"
    def set_attribute(b,k,v): assert isinstance(v,str)
class Lib:
    def filter(l,p): return [BP(p.replace("*","x"))]
    def find(l,i): return BP(i)
class World:
    def __init__(w): w.actors=[];w.f=0;w.st=types.SimpleNamespace(synchronous_mode=False,fixed_delta_seconds=None,substepping=True,max_substep_delta_time=.01,max_substeps=10)
    def red(w): return (w.f%500)<260
    def get_map(w): return Map()
    def get_settings(w): return types.SimpleNamespace(**vars(w.st))
    def apply_settings(w,s): w.st=s
    def get_blueprint_library(w): return Lib()
    def get_actors(w): return list(w.actors)
    def spawn_actor(w,b,t,attach_to=None): a=Actor(b.id,t);a.parent=attach_to;w.actors.append(a);return a
    def try_spawn_actor(w,b,t): return w.spawn_actor(b,t)
    def set_weather(w,x): pass
    def set_pedestrians_seed(w,x): pass
    def get_random_location_from_navigation(w): return Location(random.uniform(20,100),random.uniform(20,100))
    def get_traffic_lights_from_waypoint(w,p,d): return [Light()]
    def tick(w):
        w.f+=1;V=[a for a in w.actors if a.type_id.startswith("vehicle")]
        for a in V:
            if a.auto:
                gap=min([(b.s-a.s)%PER for b in V if b is not a]+[99]);goal=0 if gap<9 else a.want
                m=a.s%(PER/2)
                if (w.red() or w.f%500>=470) and 30<m<36: goal=0
                a.v+=max(-.6,min(.2,goal-a.v));a.s=(a.s+a.v*.1)%PER;x,y,h=geom(a.s);a.t=Transform(Location(x,y),Rotation(yaw=h))
            else:
                acc=a.c.throttle*5-a.c.brake*8-(.4 if a.v>0 else 0);a.v=max(0,a.v+acc*.1);y=math.radians(a.t.rotation.yaw)
                y+=a.v*math.tan(math.radians(70*a.c.steer))/2.86*.1;a.t=Transform(Location(a.t.location.x+a.v*math.cos(y)*.1,a.t.location.y+a.v*math.sin(y)*.1),Rotation(yaw=math.degrees(y)));a.s=Map().get_waypoint(a.t.location).s
        for c in [x for x in w.actors if x.type_id=="sensor.other.collision"]:
            for b in V:
                if b is not c.parent and b.t.location.distance(c.parent.t.location)<3.6: c.cb(types.SimpleNamespace(other_actor=b))
W=World()
class TM:
    def set_synchronous_mode(t,x): pass
    def set_random_device_seed(t,x): pass
    def get_port(t): return 8000
    def vehicle_percentage_speed_difference(t,a,p): pass
BORN = time.monotonic()


class Client:
    # Like the real one: a client made before the server listens never connects.
    def __init__(c,h,p): c.alive = time.monotonic() - BORN >= float(os.environ.get("STAND_IN_STARTS_AFTER", 0))
    def set_timeout(c,t): pass
    def get_server_version(c):
        if not c.alive: raise RuntimeError("time-out while waiting for the simulator")
        return "fake"
    def get_world(c): return W
    def get_trafficmanager(c,p): return TM()
    def apply_batch_sync(c,b,t): [a.destroy() for a in b]
