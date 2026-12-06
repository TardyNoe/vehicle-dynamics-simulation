"""Small software 3D renderer for CSV replay. Dependency: pygame only."""
import math
import os
import bisect
from pathlib import Path
from time import perf_counter

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def unit(v):
    length = math.sqrt(dot(v, v))
    return tuple(x / length for x in v)


def rotate(point, roll, pitch, yaw):
    x, y, z = point
    c, s = math.cos(roll), math.sin(roll)
    y, z = c*y-s*z, s*y+c*z
    c, s = math.cos(pitch), math.sin(pitch)
    x, z = c*x+s*z, -s*x+c*z
    c, s = math.cos(yaw), math.sin(yaw)
    return c*x-s*y, s*x+c*y, z


def car_mesh():
    faces = []

    def solid(bottom, top, color):
        faces.append((bottom[::-1], color))
        faces.append((top, color))
        for i in range(4):
            j = (i + 1) % 4
            faces.append(([bottom[i], bottom[j], top[j], top[i]], color))

    def box(x0, x1, y0, y1, z0, z1, color):
        solid([(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)],
              [(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)], color)

    box(-2.1,2.1,-.82,.82,-.18,.25,(42,121,184))
    box(-2.15,2.15,-.79,.79,-.23,-.12,(32,43,57))
    solid([(-1.5,-.77,.25),(1.2,-.77,.25),(1.2,.77,.25),(-1.5,.77,.25)],
          [(-1.04,-.65,.91),(.60,-.65,.91),(.60,.65,.91),(-1.04,.65,.91)],(61,89,108))
    box(-1.03,.59,-.65,.65,.90,.96,(45,132,195))
    for y0,y1 in [(-.73,-.38),(.38,.73)]:
        box(2.10,2.115,y0,y1,-.01,.16,(255,239,178))
        box(-2.115,-2.10,y0,y1,-.02,.16,(231,67,79))
    for x in [-1.32,1.32]:
        for y in [-.88,.88]:
            rings = [[(x+.34*math.cos(i*math.tau/12),side,-.23+.34*math.sin(i*math.tau/12))
                      for i in range(12)] for side in [y-.13,y+.13]]
            for i in range(12):
                j=(i+1)%12
                faces.append(([rings[0][i],rings[0][j],rings[1][j],rings[1][i]],(26,30,38)))
            faces.extend([(ring,(73,82,94)) for ring in rings])
    return faces


def render(samples, poses, source, speed=1.0, loop=False, duration=None, snapshot=None):
    import pygame
    from replay_csv_3d import at_time, load_csv, reconstruct
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((1280,800), pygame.RESIZABLE)
    pygame.display.set_caption('CSV Replay — Pygame | ' + source.name)
    font = pygame.font.SysFont('Menlo',20)
    small = pygame.font.SysFont('Menlo',14)
    title = pygame.font.SysFont('Arial',25,bold=True)
    clock = pygame.time.Clock()
    times = [s[0] for s in samples]
    mesh = car_mesh()
    t = 0.0
    paused = False
    orbit = -.45
    distance = 10.0
    running = True
    notice = ''
    started = perf_counter()
    print('Pygame replay opened. Space: pause; R: restart; arrows: seek/orbit; +/-: zoom.',flush=True)
    try:
        while running:
            frame_dt = min(clock.tick(60)/1000, .1)
            if duration is not None and perf_counter()-started >= duration:
                break
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.DROPFILE:
                    try:
                        replacement = load_csv(event.file)
                        replacement_poses = reconstruct(replacement)
                        samples,poses = replacement,replacement_poses
                        times = [s[0] for s in samples]
                        source = Path(event.file)
                        t = 0.0
                        notice = ''
                        pygame.display.set_caption('CSV Replay — Pygame | ' + source.name)
                    except (OSError,ValueError) as error:
                        notice = str(error)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE: running = False
                    elif event.key == pygame.K_SPACE: paused = not paused
                    elif event.key == pygame.K_r: t = 0.0
                    elif event.key == pygame.K_LEFT: t = max(0,t-5)
                    elif event.key == pygame.K_RIGHT: t = min(times[-1],t+5)
                    elif event.key == pygame.K_UP: orbit += .25
                    elif event.key == pygame.K_DOWN: orbit -= .25
                    elif event.key in (pygame.K_PLUS,pygame.K_EQUALS): distance=max(5,distance-1)
                    elif event.key == pygame.K_MINUS: distance=min(30,distance+1)
                elif event.type == pygame.MOUSEWHEEL:
                    distance=min(30,max(5,distance-event.y))
            if not paused:
                t += frame_dt*speed
                t = t % times[-1] if loop else min(t,times[-1])
            states,(x,y,yaw) = at_time(samples,poses,times,t)
            roll,pitch,rate,u,v = states
            w,h = screen.get_size()
            focal = min(w,h)*1.05
            angle = yaw+orbit
            eye = (x-distance*math.cos(angle),y-distance*math.sin(angle),distance*.42)
            target=(x,y,.6)
            direction=unit(sub(target,eye))
            right=unit(cross(direction,(0,0,1)))
            up=cross(right,direction)

            def project(point):
                rel=sub(point,eye)
                depth=dot(rel,direction)
                if depth < .2: return None
                return (w/2+focal*dot(rel,right)/depth,h/2-focal*dot(rel,up)/depth,depth)

            def line(a,b,color,width=1):
                # Clip the segment against the camera near plane.
                da,db=dot(sub(a,eye),direction),dot(sub(b,eye),direction)
                if da<.21 and db<.21: return
                if da<.21:
                    f=(.21-da)/(db-da);a=add(a,tuple(f*q for q in sub(b,a)))
                elif db<.21:
                    f=(.21-db)/(da-db);b=add(b,tuple(f*q for q in sub(a,b)))
                pa,pb=project(a),project(b)
                if pa and pb:
                    pygame.draw.line(screen,color,pa[:2],pb[:2],width)

            screen.fill((174,204,229))
            horizon=int(h/2+focal*direction[2]/math.hypot(direction[0],direction[1]))
            pygame.draw.rect(screen,(71,86,91),(0,max(0,horizon),w,h))
            gx,gy=math.floor(x/5)*5,math.floor(y/5)*5
            for offset in range(-80,85,5):
                line((gx+offset,gy-80,0),(gx+offset,gy+80,0),(97,111,113))
                line((gx-80,gy+offset,0),(gx+80,gy+offset,0),(97,111,113))
            end_index=min(len(poses), max(1,bisect.bisect_right(times,t)))
            stride=max(1,end_index//600)
            trail=poses[:end_index:stride]
            for a,b in zip(trail,trail[1:]):
                line((a[1],a[2],.025),(b[1],b[2],.025),(75,224,210),3)

            polygons=[]
            for vertices,color in mesh:
                world=[add((x,y,.60),rotate(p,roll,pitch,yaw)) for p in vertices]
                projected=[project(p) for p in world]
                if any(p is None for p in projected): continue
                normal=unit(cross(sub(world[1],world[0]),sub(world[2],world[0])))
                light=.66+.34*abs(dot(normal,unit((-.3,-.4,1))))
                polygons.append((sum(p[2] for p in projected)/len(projected),
                                 [p[:2] for p in projected],tuple(int(c*light) for c in color)))
            for depth,points,color in sorted(polygons,reverse=True,key=lambda p:p[0]):
                pygame.draw.polygon(screen,color,points)
                pygame.draw.polygon(screen,(31,43,55),points,1)

            panel=pygame.Surface((374,278),pygame.SRCALPHA)
            panel.fill((15,24,36,232));screen.blit(panel,(20,20))
            screen.blit(title.render('CSV / MOTION REPLAY',True,(239,247,252)),(38,35))
            items=[('Pitch',f'{math.degrees(pitch):+8.2f} deg'),
                   ('Roll',f'{math.degrees(roll):+8.2f} deg'),
                   ('Yaw rate',f'{math.degrees(rate):+8.2f} deg/s'),
                   ('Forward',f'{u:+8.2f} m/s'),('Lateral',f'{v:+8.2f} m/s')]
            for i,(label,value) in enumerate(items):
                screen.blit(font.render(label,True,(159,182,201)),(38,82+i*33))
                screen.blit(font.render(value,True,(99,233,212)),(172,82+i*33))
            status='PAUSED' if paused else ('FINISHED' if t>=times[-1] and not loop else 'PLAYING')
            screen.blit(small.render(f'{status}  {t:6.2f} / {times[-1]:.2f} s  |  {speed:g}x',True,(205,222,235)),(38,265))
            footer=pygame.Surface((w,70),pygame.SRCALPHA);footer.fill((15,24,36,230))
            screen.blit(footer,(0,h-70))
            screen.blit(small.render('SPACE pause   R restart   LEFT/RIGHT seek   UP/DOWN orbit   +/- zoom   ESC close',True,(229,237,244)),(20,h-56))
            message = notice or 'Drop a CSV here | Five signals only | 50 Hz default | flat-road reconstruction'
            screen.blit(small.render(message[:145],True,(245,160,150) if notice else (156,181,198)),(20,h-30))
            pygame.display.flip()
            if snapshot and perf_counter()-started>=2:
                pygame.image.save(screen,str(snapshot));snapshot=None
    finally:
        pygame.quit()
