"""Synchronized ground-truth / learned-state CSV comparison in shared 3D space."""
import argparse
import bisect
import csv
import math
from pathlib import Path
from time import perf_counter
from replay_csv_3d import load_csv,reconstruct,at_time
from replay_pygame import car_mesh,add,sub,dot,cross,unit,rotate

GREEN=(76,225,172)
ORANGE=(255,169,83)


def load_commands(path):
    """Return recorded normalized controls, or None for state-only CSVs."""
    fields=('throttle','brake','steering')
    with path.open(newline='',encoding='utf-8-sig') as stream:
        reader=csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or []):return None
        values=[tuple(float(row[k]) for k in fields) for row in reader]
    for throttle,brake,steering in values:
        if not all(math.isfinite(x) for x in (throttle,brake,steering)):
            raise ValueError(f'Non-finite driver command: {path.name}')
        if not (-1e-8<=throttle<=1+1e-8 and -1e-8<=brake<=1+1e-8 and abs(steering)<=1+1e-8):
            raise ValueError(f'Driver command outside normalized range: {path.name}')
    return values


def draw_commands(surface,commands,font,small,title):
    """Show actual CSV inputs; wheel rotation is a schematic normalized scale."""
    import pygame
    card=pygame.Rect(18,surface.get_height()-200,414,188)
    panel=pygame.Surface(card.size,pygame.SRCALPHA)
    panel.fill((13,23,35,238));surface.blit(panel,card.topleft)
    surface.blit(title.render('DRIVER INPUTS',True,(237,244,249)),(card.x+16,card.y+10))
    if commands is None:
        surface.blit(small.render('Commands not included in this CSV',True,(185,205,220)),(card.x+16,card.y+49))
        return
    throttle,brake,steering=commands
    throttle=min(1.,max(0.,throttle));brake=min(1.,max(0.,brake))
    steering=min(1.,max(-1.,steering))
    surface.blit(small.render('Recorded commands / shared by both cars',True,(162,185,203)),(card.x+16,card.y+39))
    cx,cy=card.x+83,card.y+112;radius=42
    rim=(222,231,239);accent=(109,186,255)
    pygame.draw.line(surface,(116,139,159),(cx,cy-radius-9),(cx,cy-radius-3),2)
    pygame.draw.circle(surface,rim,(cx,cy),radius,4)
    # Positive steer means left: counterclockwise on the screen. This is not
    # a measured steering-wheel angle; +/-1 maps to an illustrative +/-180 deg.
    theta=-steering*math.pi
    for base in (-math.pi/2,math.pi/6,5*math.pi/6):
        angle=base+theta
        point=(round(cx+math.cos(angle)*(radius-4)),round(cy+math.sin(angle)*(radius-4)))
        pygame.draw.line(surface,rim,(cx,cy),point,4)
    marker=(round(cx+math.cos(theta-math.pi/2)*radius),round(cy+math.sin(theta-math.pi/2)*radius))
    pygame.draw.circle(surface,accent,marker,6)
    pygame.draw.circle(surface,(44,64,82),(cx,cy),11)
    pygame.draw.circle(surface,rim,(cx,cy),11,2)
    surface.blit(small.render('L',True,(162,185,203)),(cx-radius-15,cy-7))
    surface.blit(small.render('R',True,(162,185,203)),(cx+radius+7,cy-7))
    text=font.render(f'Steer {steering:+.3f}',True,accent)
    surface.blit(text,(cx-text.get_width()/2,card.y+159))
    for center,value,label,color in [(card.x+228,throttle,'THROTTLE',(91,170,255)),
                                     (card.x+338,brake,'BRAKE',(255,105,117))]:
        text=font.render(label,True,(210,225,237))
        surface.blit(text,(center-text.get_width()/2,card.y+60))
        bar=pygame.Rect(center-24,card.y+83,48,66)
        pygame.draw.rect(surface,(34,53,70),bar,border_radius=5)
        if value>0:
            height=max(1,round(bar.height*value))
            pygame.draw.rect(surface,color,(bar.x,bar.bottom-height,bar.width,height),border_radius=3)
        pygame.draw.rect(surface,(106,132,153),bar,1,border_radius=5)
        text=font.render(f'{value*100:5.1f}%',True,color)
        surface.blit(text,(center-text.get_width()/2,card.y+159))


def load_cases(directory):
    cases=[]
    for truth in sorted(directory.glob('*_ground_truth.csv')):
        pred=truth.with_name(truth.name.replace('_ground_truth.csv','_prediction.csv'))
        if not pred.exists():continue
        gt=load_csv(truth);pr=load_csv(pred)
        if len(gt)!=len(pr) or any(abs(a[0]-b[0])>1e-8 for a,b in zip(gt,pr)):
            raise ValueError(f'Time alignment mismatch: {truth.name}')
        commands=load_commands(truth);pred_commands=load_commands(pred)
        if commands is not None and len(commands)!=len(gt):
            raise ValueError(f'Command/state sample count mismatch: {truth.name}')
        if commands is not None and pred_commands is not None:
            if len(commands)!=len(pred_commands) or any(abs(a-b)>1e-6 for u,v in zip(commands,pred_commands) for a,b in zip(u,v)):
                raise ValueError(f'Ground-truth/prediction commands differ: {truth.name}')
        gposes,pposes=reconstruct(gt),reconstruct(pr)
        errors=[math.hypot(a[1]-b[1],a[2]-b[2]) for a,b in zip(gposes,pposes)]
        cases.append({'name':truth.name.replace('_ground_truth.csv',''),
                      'gt':gt,'pred':pr,'gposes':gposes,'pposes':pposes,
                      'times':[s[0] for s in gt],'errors':errors,
                      'commands':commands,
                      'fde':errors[-1],'ade':sum(errors)/len(errors)})
    if not cases:raise ValueError('No matching ground-truth/prediction CSV pairs found.')
    return sorted(cases,key=lambda c:c['fde'])


def draw_scene(surface,gt,pr,gposes,pposes,index,orbit,distance,ghost):
    import pygame
    w,h=surface.get_size();focal=min(w,h)*1.05
    gs,gp=gt;ps,pp=pr
    error=math.hypot(gp[0]-pp[0],gp[1]-pp[1])
    x,y=(gp[0]+pp[0])*.5,(gp[1]+pp[1])*.5
    distance=max(distance,error*1.25+8)
    angle=gp[2]+orbit
    eye=(x-distance*math.cos(angle),y-distance*math.sin(angle),distance*.42)
    direction=unit(sub((x,y,.6),eye));right=unit(cross(direction,(0,0,1)));up=cross(right,direction)

    def project(p):
        rel=sub(p,eye);depth=dot(rel,direction)
        if depth<.2:return None
        return w/2+focal*dot(rel,right)/depth,h/2-focal*dot(rel,up)/depth,depth

    def line(a,b,color,width=1):
        da,db=dot(sub(a,eye),direction),dot(sub(b,eye),direction)
        if da<.21 and db<.21:return
        if da<.21:
            f=(.21-da)/(db-da);a=add(a,tuple(f*q for q in sub(b,a)))
        elif db<.21:
            f=(.21-db)/(da-db);b=add(b,tuple(f*q for q in sub(a,b)))
        pa,pb=project(a),project(b)
        if pa and pb:pygame.draw.line(surface,color,pa[:2],pb[:2],width)

    surface.fill((169,198,219))
    horizon=int(h/2+focal*direction[2]/math.hypot(direction[0],direction[1]))
    pygame.draw.rect(surface,(63,79,85),(0,max(0,horizon),w,h))
    gx,gy=math.floor(x/5)*5,math.floor(y/5)*5
    for offset in range(-80,85,5):
        line((gx+offset,gy-80,0),(gx+offset,gy+80,0),(87,103,109))
        line((gx-80,gy+offset,0),(gx+80,gy+offset,0),(87,103,109))
    for poses,color in [(gposes,GREEN),(pposes,ORANGE)]:
        for a,b in zip(poses[:index+1],poses[1:index+1]):
            line((a[1],a[2],.03),(b[1],b[2],.03),color,3)
    polygons=[];wire=[]
    for states,pose,color,is_pred in [(gs,gp,GREEN,False),(ps,pp,ORANGE,True)]:
        roll,pitch=states[:2];cx,cy,yaw=pose
        for vertices,original in car_mesh():
            world=[add((cx,cy,.6),rotate(p,roll,pitch,yaw)) for p in vertices]
            projected=[project(p) for p in world]
            if any(p is None for p in projected):continue
            points=[p[:2] for p in projected]
            if ghost and is_pred:
                wire.append(points);continue
            tint=color if original in [(42,121,184),(45,132,195)] else original
            normal=unit(cross(sub(world[1],world[0]),sub(world[2],world[0])))
            light=.64+.36*abs(dot(normal,unit((-.3,-.4,1))))
            polygons.append((sum(p[2] for p in projected)/len(projected),points,
                             tuple(int(c*light) for c in tint)))
    for _,points,color in sorted(polygons,reverse=True,key=lambda p:p[0]):
        pygame.draw.polygon(surface,color,points);pygame.draw.polygon(surface,(31,43,55),points,1)
    for points in wire:pygame.draw.polygon(surface,ORANGE,points,1)


def main():
    import pygame
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--examples',type=Path,required=True)
    p.add_argument('--duration',type=float)
    p.add_argument('--snapshot',type=Path)
    p.add_argument('--start-case',type=int,default=-1,help='Zero-based case index; default is median case.')
    p.add_argument('--snapshot-time',type=float,default=5)
    p.add_argument('--autoplay',action='store_true',help='Advance automatically through the examples.')
    p.add_argument('--export-frames',type=Path,help='Export one case as deterministic PNG frames, without realtime waits.')
    p.add_argument('--export-fps',type=int,default=10)
    args=p.parse_args();cases=load_cases(args.examples)
    if args.export_fps<=0:p.error('--export-fps must be positive.')
    if args.export_frames:args.export_frames.mkdir(parents=True,exist_ok=False)
    pygame.display.init();pygame.font.init()
    screen=pygame.display.set_mode((1440,860),pygame.RESIZABLE)
    pygame.display.set_caption('Ground truth vs LSTM — synchronized 3D comparison')
    font=pygame.font.SysFont('Menlo',15);small=pygame.font.SysFont('Menlo',13)
    title=pygame.font.SysFont('Arial',23,bold=True);large=pygame.font.SysFont('Arial',31,bold=True)
    clock=pygame.time.Clock();case_index=len(cases)//2 if args.start_case<0 else args.start_case%len(cases)
    t=0.;paused=False;orbit=-.45;distance=11.;ghost=True;running=True;autoplay=args.autoplay
    started=perf_counter();snapshot=args.snapshot
    exported=0
    print(f'COMPARISON_OPEN: {len(cases)} held-out cases. Green: ground truth; orange: LSTM. N/P switch runs.',flush=True)
    try:
        while running:
            dt=1/args.export_fps if args.export_frames else min(clock.tick(60)/1000,.1)
            if args.duration is not None and perf_counter()-started>=args.duration:break
            case=cases[case_index]
            for event in pygame.event.get():
                if event.type==pygame.QUIT:running=False
                elif event.type==pygame.KEYDOWN:
                    key=event.key
                    if key==pygame.K_ESCAPE:running=False
                    elif key==pygame.K_SPACE:paused=not paused
                    elif key==pygame.K_r:t=0.
                    elif key==pygame.K_n:case_index=(case_index+1)%len(cases);t=0.
                    elif key==pygame.K_p:case_index=(case_index-1)%len(cases);t=0.
                    elif key==pygame.K_LEFT:t=max(0,t-1)
                    elif key==pygame.K_RIGHT:t=min(case['times'][-1],t+1)
                    elif key==pygame.K_UP:orbit+=.25
                    elif key==pygame.K_DOWN:orbit-=.25
                    elif key==pygame.K_t:ghost=not ghost
                    elif key==pygame.K_a:autoplay=not autoplay
                    elif key in (pygame.K_PLUS,pygame.K_EQUALS):distance=max(6,distance-1)
                    elif key==pygame.K_MINUS:distance=min(35,distance+1)
                elif event.type==pygame.MOUSEWHEEL:distance=min(35,max(6,distance-event.y))
            case=cases[case_index];end=case['times'][-1]
            if args.export_frames:
                if exported>math.ceil((end+1.2)*args.export_fps):break
                t=min(exported/args.export_fps,end)
            elif not paused:
                t+=dt
                if t>=end+1.5:
                    t=0.
                    if autoplay:
                        case_index=(case_index+1)%len(cases)
                        case=cases[case_index];end=case['times'][-1]
                        print(f'AUTO_COMPARISON {case_index+1}/{len(cases)}: {case["name"]}',flush=True)
            now=min(t,end)
            gt=at_time(case['gt'],case['gposes'],case['times'],now)
            pr=at_time(case['pred'],case['pposes'],case['times'],now)
            index=min(len(case['times'])-1,bisect.bisect_right(case['times'],now)-1)
            error=math.hypot(gt[1][0]-pr[1][0],gt[1][1]-pr[1][1])
            w,h=screen.get_size();side=420;view_w=max(400,w-side)
            scene=screen.subsurface((0,0,view_w,h-80))
            draw_scene(scene,gt,pr,case['gposes'],case['pposes'],index,orbit,distance,ghost)
            commands=case['commands'][index] if case['commands'] is not None else None
            draw_commands(scene,commands,font,small,title)
            header=pygame.Surface((view_w,90),pygame.SRCALPHA);header.fill((13,23,35,235));screen.blit(header,(0,0))
            screen.blit(title.render('GROUND TRUTH  /  LSTM',True,(237,244,249)),(20,14))
            screen.blit(font.render(f'{case_index+1}/{len(cases)}  {case["name"]}  |  {now:5.2f} / {end:.2f} s',True,(188,207,222)),(20,48))
            screen.blit(small.render('Green solid: integrated CSV   |   Orange ghost: integrated prediction',True,(210,225,233)),(20,70))
            pygame.draw.rect(screen,(17,28,40),(view_w,0,w-view_w,h-80))
            sx=view_w+20
            screen.blit(title.render('Position drift',True,(239,247,252)),(sx,18))
            screen.blit(large.render(f'{error:.3f} m',True,ORANGE if error>1 else GREEN),(sx,47))
            screen.blit(small.render(f'Whole run: ADE {case["ade"]:.2f} m  |  FDE {case["fde"]:.2f} m',True,(177,198,215)),(sx,87))
            screen.blit(font.render('State',True,(185,205,220)),(sx,122))
            screen.blit(font.render('GT',True,GREEN),(sx+172,122));screen.blit(font.render('LSTM',True,ORANGE),(sx+281,122))
            labels=['Roll (deg)','Pitch (deg)','Yaw rate deg/s','Forward (m/s)','Lateral (m/s)']
            for k,label in enumerate(labels):
                factor=180/math.pi if k<3 else 1
                y=151+k*28
                screen.blit(font.render(label,True,(185,205,220)),(sx,y))
                screen.blit(font.render(f'{gt[0][k]*factor:+8.3f}',True,GREEN),(sx+148,y))
                screen.blit(font.render(f'{pr[0][k]*factor:+8.3f}',True,ORANGE),(sx+262,y))
            # Shared top-down map makes small accumulated offsets easy to inspect.
            rect=pygame.Rect(sx,325,380,max(150,min(210,h-600)))
            pygame.draw.rect(screen,(24,40,54),rect,border_radius=7)
            poses=case['gposes']+case['pposes']
            xs=[p[1] for p in poses];ys=[p[2] for p in poses]
            xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
            scale=min((rect.width-28)/max(1,xmax-xmin),(rect.height-30)/max(1,ymax-ymin))
            cx,cy=(xmin+xmax)/2,(ymin+ymax)/2
            def map_point(x,y):return rect.centerx+(x-cx)*scale,rect.centery-(y-cy)*scale
            for path,color in [(case['gposes'],GREEN),(case['pposes'],ORANGE)]:
                points=[map_point(p[1],p[2]) for p in path]
                pygame.draw.lines(screen,tuple(int(c*.65) for c in color),False,points,1)
                if index>0:pygame.draw.lines(screen,color,False,points[:index+1],2)
                pygame.draw.circle(screen,color,map_point(path[index][1],path[index][2]),4)
            screen.blit(small.render('Shared XY map (same origin / heading)',True,(185,205,220)),(sx,302))
            gy=rect.bottom+40;gh=105;gw=380
            screen.blit(small.render('Position error over time',True,(185,205,220)),(sx,gy-23))
            pygame.draw.rect(screen,(24,40,54),(sx,gy,gw,gh),border_radius=5)
            ymax=max(.2,max(case['errors'])*1.1)
            points=[(sx+i/(len(case['errors'])-1)*gw,gy+gh-5-e/ymax*(gh-15)) for i,e in enumerate(case['errors'])]
            pygame.draw.lines(screen,ORANGE,False,points,2)
            cursor=sx+now/end*gw;pygame.draw.line(screen,(200,220,232),(cursor,gy),(cursor,gy+gh),1)
            screen.blit(small.render(f'0 to {ymax:.2f} m',True,(150,176,195)),(sx+8,gy+6))
            pygame.draw.rect(screen,(10,18,28),(0,h-80,w,80))
            status='PAUSED' if paused else ('AUTO' if autoplay else 'PLAYING')
            footer=('GREEN: CSV ground truth   ORANGE: recursive LSTM prediction' if args.export_frames
                    else f'{status}   SPACE pause   N/P next/previous   R restart   LEFT/RIGHT seek')
            detail=('Initial measured state + driver commands only | Both trajectories use the same five-state integration.' if args.export_frames
                    else 'A autoplay   UP/DOWN orbit   Wheel +/- zoom   T ghost/solid   ESC close | Same five-state integration.')
            screen.blit(font.render(footer,True,(232,241,247)),(20,h-65))
            screen.blit(small.render(detail,True,(159,184,203)),(20,h-33))
            pygame.display.flip()
            if args.export_frames:
                pygame.image.save(screen,str(args.export_frames/f'{exported:04d}.png'))
                exported+=1
            if snapshot and now>=args.snapshot_time:
                pygame.image.save(screen,str(snapshot));snapshot=None
    finally:pygame.quit()
    if args.export_frames:print(f'EXPORTED {exported} frames at {args.export_fps} fps: {args.export_frames}',flush=True)


if __name__=='__main__':main()
