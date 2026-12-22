import numpy as np
from scipy.spatial.transform import Rotation

def cover_stand_geometry(layout, variant, branch, selected):
    """Return initial compound solids and fixed fixtures; no simulator imports.

    ``selected`` is a/b or None. Pads are explicit preflight apparatus, never
    robot support claims. No constraints, release switches or pose schedules.
    Invalid names raise ValueError; input dictionaries are not modified.
    """
    if variant not in layout['variants'] or selected not in (None, 'a', 'b'):
        raise ValueError('Unknown cover variant or extraction')
    if branch not in ('no_support', 'support_attempt', 'wrong_support', 'common_support', 'obstruction'):
        raise ValueError('Unknown preflight fixture')
    if selected is None and branch != 'no_support':
        raise ValueError('A no-action baseline has no support fixture')
    cfg=layout['variants'][variant];t,w,h=layout['cover']['size_m']
    angle=np.deg2rad(cfg['lean_deg']);shelf=layout['stand']['shelf_height_m']
    half=cfg.get('bottom_half_separation_m', h*np.sin(angle)+t*np.cos(angle)/2+cfg.get('ridge_gap_m',0.)/2)
    fixed=[]
    def box(name,p,size,material='steel',role='stand'):
        fixed.append(dict(name=name,position_m=list(p),size_m=list(size),material=material,role=role))
    sx,sy=layout['stand']['size_xy_m']
    box('floor',[0,0,-.035],[7,7,.07],'floor','floor')
    box('base',[0,0,.055],[sx,sy,.055])
    box('shelf',[0,0,shelf-.015],[sx,sy,.03])
    for x in (-sx/2+.025,sx/2-.025):
        for y in (-sy/2+.025,sy/2-.025):
            box(f'leg_{len(fixed)}',[x,y,shelf/2],[.034,.034,shelf-.05])
    covers={}
    for name,sign in [('a',-1),('b',1)]:
        offset_y=cfg.get('center_y_offsets_m',{}).get(name,0.)
        rotation=Rotation.from_euler('y',-sign*cfg['lean_deg'],degrees=True)
        bottom=np.array([sign*half,offset_y,shelf+.002+t*np.sin(angle)/2])
        center=bottom+rotation.apply([0,0,h/2])
        parts=[]
        def part(label,p,size,material):
            parts.append(dict(name=label,position_m=list(p),size_m=list(size),material=material))
        if layout['cover'].get('construction')=='opaque_sheet':
            part('pane',[0,0,0],[t,w,h],'steel')
        else:
            fw=layout['cover']['frame_width_m']
            part('pane',[0,0,0],[t*.36,w-2*fw,h-2*fw],'acrylic')
            for y in (-w/2+fw/2,w/2-fw/2):part(f'side_{len(parts)}',[0,y,0],[t,fw,h],'steel')
            for z in (-h/2+fw/2,h/2-fw/2):part(f'end_{len(parts)}',[0,0,z],[t,w-2*fw,fw],'steel')
        handle=layout['cover'].get('pull_handle')
        if handle is None:
            part('front_grip',[0,-w/2-.025,.30*h],[t+.016,.045,.13],'dark')
        else:
            # Raised rectangular D pull at the accessible front frame edge.
            # The same three solids go to rendering, PhysX, planning and QC;
            # the space behind the bar is genuinely empty, not a hidden proxy.
            cross=handle['bar_width_m'];length=handle['length_m'];offset=handle['stand_off_m']
            if not (0<cross<length and offset>cross):
                raise ValueError('Pull handle needs positive finger clearance and free length')
            z=handle['height_fraction']*h;y=-w/2-offset
            part('front_grip',[0,y,z],[cross,cross,length],'steel')
            parts[-1]['grasp_profile']='wrapped_pull'
            for label,sign_z in (('lower',-1),('upper',1)):
                part('front_grip_mount_'+label,[0,-w/2-offset/2,z+sign_z*(length-cross)/2],
                     [cross,offset+cross,cross],'steel')
        covers[name]=dict(pose_wxyz=[*center,*np.roll(rotation.as_quat(),1)],size_m=[t,w,h],parts=parts)
        gh=cfg['guide_height_m'];gap=layout['stand']['slot_clearance_m']
        for side in (-1,1):
            # Shallow pockets have clearance for the authored initial lean.
            extent=t/(2*np.cos(angle))+gh*np.tan(angle)+gap
            suffix='negative' if side<0 else 'positive'
            box(f'{name}_side_{suffix}',[bottom[0]+side*(extent+.009),offset_y,shelf+gh/2],[.018,w+.05,gh],'dark')
            box(f'{name}_end_{suffix}',[bottom[0],offset_y+side*(w/2+.018),shelf+gh/2],[2*(extent+.018),.018,gh],'dark')
    if layout['stand'].get('outer_posts_height_m'):
        height=layout['stand']['outer_posts_height_m']
        for x in (-sx/2+.025,sx/2-.025):
            for y in (-sy/2+.025,sy/2-.025):
                post_height=layout['stand'].get('outer_front_posts_height_m',height) if y<0 else height
                box(f'rack_post_{len(fixed)}',[x,y,shelf+post_height/2],[.035,.035,post_height],'dark')
    probe=layout['probe'];pad_z=shelf+probe['height_above_shelf_m']
    if branch not in ('no_support','obstruction'):
        chosen=selected if branch=='wrong_support' else ('b' if selected=='a' else 'a')
        sign=-1 if chosen=='a' else 1
        # Inner panel surface at the upper edge of a pad; leave a real gap.
        pad_top=pad_z+probe['size_m'][2]/2
        inner=half-(pad_top-shelf)*np.tan(angle)-t/(2*np.cos(angle))
        if branch=='common_support':
            box('common_pad',[0,0,pad_z],[2*(inner-probe['gap_m']),probe['size_m'][1],probe['size_m'][2]],'pad','probe')
        else:
            pad_x=sign*(inner-probe['gap_m']-probe['size_m'][0]/2)
            box('single_pad',[pad_x,0,pad_z],probe['size_m'],'pad','probe')
    # Static bottle table belongs to context, outside the extraction corridor.
    if layout.get('task11_bottle_table',True):box('context_table',[-1.1,.35,.42],[.55,.6,.035])
    return dict(variant=variant,description=cfg['description'],covers=covers,fixed=fixed,
                guide_top_m=shelf+cfg['guide_height_m'],gaze_origin_m=layout['gaze_origin_m'])
